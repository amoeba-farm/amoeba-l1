//! The council (named in genesis, changed by three of its seats), boards,
//! items and components (the operator's), and sealed objects (anyone's).
use ameba_oracle_heads::channels::MixBasis;
use sha2::{Digest, Sha256};

use crate::oracle::records::{
    Board, Component, Currency, Item, Object, Params, Slot, CHANNELS, MAX_ITEMS, RING,
};
use crate::oracle::{keys, Error, Oracle, Res};
use crate::Id;

/// Kind 2: bytes committed by their SHA-256 (sentences, specs, terms,
/// evidence documents).
pub const SEALED: u8 = 2;

fn item_valid(item: &Item) -> bool {
    item.mix.iter().map(|m| u32::from(*m)).sum::<u32>() == 10_000
        && item.weight_bps <= 10_000
        && MixBasis::from_code(item.basis).is_some()
}

pub(crate) fn set_council(o: &mut Oracle<'_>, seats: &[Id]) -> Res<()> {
    if seats.len() != 5
        || seats
            .iter()
            .enumerate()
            .any(|(i, s)| *s == Id::default() || seats[..i].contains(s))
    {
        return Err(Error("the council is five distinct seats"));
    }
    let mut config = o.config()?;
    config.council = seats.to_vec();
    config.council_epoch = config.council_epoch.saturating_add(1);
    o.put(keys::config(), &config)
}

fn append_item(board: &mut Board, item: &Item) -> Res<()> {
    if board.items.len() >= MAX_ITEMS {
        return Err(Error("the board's items are full"));
    }
    let index = board.items.len() as u8;
    board.items.push(*item);
    for channel in 0..CHANNELS as u8 {
        board.components.push(Component {
            item: index,
            channel,
            ..Component::default()
        });
    }
    Ok(())
}

/// `product`'s board takes and pays `currency`. Its money's unit changes
/// what every amount on it means, so only a board nothing has bonded, funded
/// or paid yet.
pub(crate) fn set_board_currency(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    currency: Currency,
) -> Res<()> {
    let board = o.board(product)?;
    if board.head_count != 0
        || board.delegator_funded != 0
        || board.prize_funded != 0
        || board.reserve != 0
        || board.cash_held != 0
    {
        return Err(Error("the board's money has moved: its currency stays"));
    }
    o.put(keys::board_currency(product), &currency)
}

pub(crate) fn init_board(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    params: &Params,
    items: &[Item],
) -> Res<()> {
    if !params.valid()
        || *product == [0; 32]
        || items.is_empty()
        || items.len() > MAX_ITEMS
        || !items.iter().all(item_valid)
    {
        return Err(Error("invalid board"));
    }
    let key = keys::board(product);
    if o.list.record(&key).is_some() {
        return Err(Error("the board exists"));
    }
    let mut board = Board {
        product_id: *product,
        params: *params,
        params_version: 1,
        slots: vec![Slot::default(); RING],
        created_ts: o.now,
        ..Board::default()
    };
    for item in items {
        append_item(&mut board, item)?;
    }
    o.put(key, &board)?;
    let mut config = o.config()?;
    config.boards.push(*product);
    o.put(keys::config(), &config)
}

pub(crate) fn set_board_params(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    expected_version: u32,
    params: &Params,
) -> Res<()> {
    let mut board = o.board(product)?;
    if expected_version != board.params_version {
        return Err(Error("the board's parameters changed"));
    }
    if !params.valid() {
        return Err(Error("invalid parameters"));
    }
    if board.head_count > 0 && fixed_once_posted(params) != fixed_once_posted(&board.params) {
        return Err(Error(
            "a posted head fixes the board's liability and dispute terms",
        ));
    }
    crate::oracle::rules::capture_freeze_origins(&mut board, o.now);
    board.params = *params;
    board.params_version = board
        .params_version
        .checked_add(1)
        .ok_or(Error("overflow"))?;
    o.put(keys::board(product), &board)
}

/// The board's ruling deadline: how long after its window a claim or source
/// case may wait for its rulings (nonzero).
pub(crate) fn set_ruling_deadline(o: &mut Oracle<'_>, product: &[u8; 32], secs: u64) -> Res<()> {
    if secs == 0 {
        return Err(Error("a ruling deadline is some time"));
    }
    let mut board = o.board(product)?;
    if board.head_count > 0 {
        return Err(Error("a posted head fixes the ruling deadline"));
    }
    board.ruling_deadline_secs = secs;
    o.put(keys::board(product), &board)
}

/// An existing item's bucket never changes (its components' heads measure
/// it); weight 0 takes it out of the basket.
pub(crate) fn set_item(o: &mut Oracle<'_>, product: &[u8; 32], index: u8, item: &Item) -> Res<()> {
    if !item_valid(item) {
        return Err(Error("invalid item"));
    }
    let mut board = o.board(product)?;
    let index = usize::from(index);
    match index.cmp(&board.items.len()) {
        std::cmp::Ordering::Less => {
            if board.items[index].bucket_id != item.bucket_id {
                return Err(Error("an item keeps its bucket"));
            }
            board.items[index] = *item;
        }
        std::cmp::Ordering::Equal => append_item(&mut board, item)?,
        std::cmp::Ordering::Greater => return Err(Error("no such item")),
    }
    o.put(keys::board(product), &board)
}

pub(crate) fn set_component(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    index: u8,
    sentence: &[u8; 32],
) -> Res<()> {
    let mut board = o.board(product)?;
    let c = board
        .components
        .get_mut(usize::from(index))
        .ok_or(Error("no such component"))?;
    if *sentence == [0; 32] {
        return Err(Error("no sentence"));
    }
    o.sealed(SEALED, sentence)?;
    c.sentence = *sentence;
    o.put(keys::board(product), &board)
}

/// The commitment of `bytes` sealed as `kind`.
pub fn commitment(kind: u8, bytes: &[u8]) -> Res<[u8; 32]> {
    match kind {
        SEALED => Ok(Sha256::digest(bytes).into()),
        _ => Err(Error("objects seal as kind 2")),
    }
}

/// Seals `bytes`; the same bytes sealed again are already there.
pub(crate) fn seal(o: &mut Oracle<'_>, who: &Id, kind: u8, bytes: &[u8]) -> Res<()> {
    if bytes.is_empty() {
        return Err(Error("nothing to seal"));
    }
    let commitment = commitment(kind, bytes)?;
    let key = keys::object(&commitment);
    if let Some(existing) = o.get::<Object>(&key)? {
        return if existing.kind == kind {
            Ok(())
        } else {
            Err(Error("sealed as another kind"))
        };
    }
    o.put(
        key,
        &Object {
            kind,
            bytes: bytes.to_vec(),
            sealed_by: *who,
            sealed_ts: o.now,
        },
    )
}

/// Evidence a claim or challenge cites: none, or a sealed object of its kind.
pub(crate) fn evidence(o: &Oracle<'_>, e: &crate::oracle::records::Evidence) -> Res<()> {
    match e.kind {
        0 if e.commitment == [0; 32] => Ok(()),
        0 => Err(Error("evidence without a kind")),
        kind if e.commitment != [0; 32] => o
            .sealed(kind, &e.commitment)
            .map(|_| ())
            .map_err(|_| Error("the evidence isn't sealed")),
        _ => Err(Error("evidence without a commitment")),
    }
}

fn fixed_once_posted(p: &Params) -> [u64; 13] {
    [
        p.challenge_window_secs,
        p.challenge_extension_secs,
        p.challenge_bond,
        p.floor_activate,
        u64::from(p.min_delegators),
        u64::from(p.slash_rate_bps),
        u64::from(p.max_strikes),
        u64::from(p.proposer_slash_bps),
        p.cooldown_secs,
        p.base_fill_prize,
        p.fill_prize_slope_ppb,
        p.base_update_prize,
        p.update_prize_slope_ppb,
    ]
}
