//! Contracts: a period, its listing, and its settlement.
//!
//! 1. `ListContract` freezes the board into the contract: items, the quarter's
//!    mixes, sentences, the settlement target, the listing terms and the
//!    sources live then with their openings. The weights accumulate from the
//!    listing to the freeze, the start of the settlement window
//!    (seven calendar days before a quarter expiry, one day before a weekly expiry). It lists no later
//!    than its first sample instant ([`crate::oracle::samples::instants`]).
//! 2. Its members are fixed: the listed sources, and each one that goes live
//!    after the listing and before the freeze (`Slot::joined`), retired
//!    later or not.
//! 3. Strictly after the cutoff K (expiry plus the challenge window), once
//!    no claim a member's samples wait for is open, the contract settles in
//!    one step: per component, every member's level (the median of its
//!    samples) and its level as of the freeze, and its weight, its head's
//!    time-weighted delegation over the window; eligible if not retired by
//!    K; the weighted median of the eligible sources
//!    (`settle::settle_component`) or the degraded path; per item the
//!    fixed-mix reference over its channels; the index
//!    (`channels::settlement_change_ppm`), the value, and the period Settled
//!    with the digest of the settlement record.
use ameba_oracle_heads::channels::{
    self, Channel, ChannelReading, ItemSettlement, Mix, MixBasis, Reference, SettlementTarget,
};
use ameba_oracle_heads::settle::{self, ComponentSettlement, Degraded, SourceInput};
use ameba_oracle_heads::{time, Params};
use sha2::{Digest, Sha256};

use crate::oracle::agenda::{self, Task};
use crate::oracle::calls::ListedMix;
use crate::oracle::keys::Key;
use crate::oracle::records::{
    Board, Contract, ContractComponent, ContractItem, ContractStatus, Head, Listed, SourceRecord,
    COMPONENT_FREEZE_CHECKED, COMPONENT_FREEZE_PASSED, COMPONENT_FREEZE_RECORDED,
    COMPONENT_LAST_VALID, COMPONENT_LIVE, COMPONENT_SETTLED, DEGRADED_FREEZE_CHECK_FAILED,
    DEGRADED_NONE, DEGRADED_TOO_FEW_ORIGINS, DEGRADED_TOO_LITTLE_WEIGHT, REFERENCE_ASSUMED,
    REFERENCE_AVAILABLE, REFERENCE_COMPUTED, SLOT_ACCUMULATING, SLOT_EMPTY, SLOT_SETTLED,
    SOURCE_DUPLICATE, SOURCE_ELIGIBLE, SOURCE_FREEZE_LEVEL, SOURCE_JOINED, SOURCE_LEVEL,
    SOURCE_LISTED, SOURCE_RETIRED,
};
use crate::oracle::rules as r;
use crate::oracle::samples;
use crate::oracle::setup::SEALED;
use crate::oracle::{keys, Error, Oracle, Period, PeriodKind, PeriodStatus, Res};
use crate::Id;

/// A period's value decimals.
pub const VALUE_DECIMALS: u8 = 6;

fn bad() -> Error {
    Error("not in a state for this")
}

/// The period of `product` expiring at `expiry` (the old port found it at
/// the oracle program's Solana address; here it is the list's own key).
pub fn period_address(product: &[u8; 32], expiry: u64) -> Key {
    keys::period(product, expiry)
}

pub(crate) fn create_quarter_period(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    planned_listing_ts: u64,
    expiry_ts: u64,
) -> Res<()> {
    o.board(product)?;
    let now = o.now;
    let (year, quarter) = time::contract_quarter(expiry_ts);
    if !time::is_quarter_boundary(expiry_ts)
        || expiry_ts <= now
        || planned_listing_ts >= expiry_ts
        || planned_listing_ts > time::quarter_start(year, quarter).max(now)
    {
        return Err(Error("not a quarter's schedule"));
    }
    if o.list
        .latest_period(product)
        .is_some_and(|p| p.kind() == PeriodKind::Weekly)
    {
        return Err(Error("the board lists weekly"));
    }
    create_period(o, product, planned_listing_ts, expiry_ts)
}

pub(crate) fn create_weekly_period(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    planned_listing_ts: u64,
    expiry_ts: u64,
) -> Res<()> {
    o.board(product)?;
    let listing = o.now.max(planned_listing_ts);
    let expected = match o.list.latest_period(product) {
        None => crate::time::first_weekly_expiry(listing),
        Some(p) if p.kind() == PeriodKind::Weekly && p.status == PeriodStatus::Settled => {
            crate::time::next_weekly_expiry(p.expiry_ts)
        }
        _ => return Err(Error("the previous week must be settled")),
    };
    if !crate::time::is_weekly_expiry(expiry_ts) || expiry_ts != expected || expiry_ts <= listing {
        return Err(Error("not a weekly schedule"));
    }
    create_period(o, product, planned_listing_ts, expiry_ts)
}

fn create_period(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    planned_listing_ts: u64,
    expiry_ts: u64,
) -> Res<()> {
    let key = period_address(product, expiry_ts);
    if o.list.period_at(&key).is_some() {
        return Err(Error("the period exists"));
    }
    let period = Period::new_forming(*product, planned_listing_ts, expiry_ts, VALUE_DECIMALS);
    period.validate().map_err(|_| Error("invalid period"))?;
    o.list.put_period(key, &period)
}

/// The listing terms' field carrying the period's mix commitment:
/// `"mixCommitment":"<hex>"`.
fn mix_commitment_field(commitment: &[u8; 32]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = b"\"mixCommitment\":\"".to_vec();
    for b in commitment {
        out.push(HEX[usize::from(b >> 4)]);
        out.push(HEX[usize::from(b & 15)]);
    }
    out.push(b'"');
    out
}

/// The listing mix commitment: `sha256(domain ‖ product ‖ period start ‖
/// item count ‖ per item: bucket ‖ shares ‖ basis)` (commodity-spec's
/// `listing_mix_commitment`).
pub fn mix_commitment(
    product: &[u8; 32],
    period_start: u64,
    items: &[([u8; 32], ListedMix)],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"amoeba-oracle-listing-mix-v1\n");
    h.update(product);
    h.update(period_start.to_le_bytes());
    h.update([items.len() as u8]);
    for (bucket, m) in items {
        h.update(bucket);
        for share in m.mix {
            h.update(share.to_le_bytes());
        }
        h.update([m.basis]);
    }
    h.finalize().into()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn list_contract(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    expiry_ts: u64,
    base: u64,
    target: u8,
    terms: &[u8; 32],
    mixes: &[ListedMix],
) -> Res<()> {
    let period_key = period_address(product, expiry_ts);
    let mut board = o.board(product)?;
    let period = o
        .list
        .period_at(&period_key)
        .ok_or(Error("no such period"))?;
    if period.status != PeriodStatus::Forming
        || period.effective_listing_ts != 0
        || period.product_id != *product
    {
        return Err(Error("the period doesn't list"));
    }
    let terms_doc = o.sealed(SEALED, terms)?;
    let contract_key = keys::contract(&period_key);
    if o.list.record(&contract_key).is_some() {
        return Err(Error("the contract exists"));
    }
    let now = o.now;
    let listing_ts = now.max(period.planned_listing_ts);
    let p = board.params.rules();
    let kind = PeriodKind::of_expiry(expiry_ts);
    let freeze_ts = kind.window_start(expiry_ts);
    let freeze_window_ts = kind.window_start(freeze_ts);
    let target_rule = SettlementTarget::from_code(target).ok_or(Error("no such target"))?;
    // Listed no later than its first sample instant: each head's samples
    // start from its print at the listing.
    let first_sample = samples::instants(freeze_window_ts, freeze_ts, expiry_ts)[0];
    if base == 0 || listing_ts > first_sample || freeze_ts > expiry_ts {
        return Err(bad());
    }
    let weights: u64 = board.items.iter().map(|i| u64::from(i.weight_bps)).sum();
    if mixes.len() != board.items.len()
        || mixes
            .iter()
            .any(|m| m.mix.iter().map(|s| u32::from(*s)).sum::<u32>() != 10_000)
    {
        return Err(Error("one mix per item"));
    }
    let pairs = mixes
        .iter()
        .map(|m| Ok((m.mix, MixBasis::from_code(m.basis).ok_or_else(bad)?)))
        .collect::<Res<Vec<(Mix, MixBasis)>>>()?;
    if weights != ameba_oracle_heads::BPS
        || board.components.len() != board.items.len() * 3
        || board.components.iter().any(|c| c.sentence == [0; 32])
        || !channels::listing_allowed(target_rule, &pairs)
    {
        return Err(Error("the board can't list"));
    }
    let listed_mixes: Vec<([u8; 32], ListedMix)> = board
        .items
        .iter()
        .zip(mixes)
        .map(|(i, m)| (i.bucket_id, *m))
        .collect();
    let field = mix_commitment_field(&mix_commitment(
        product,
        kind.start(expiry_ts),
        &listed_mixes,
    ));
    if !terms_doc.bytes.windows(field.len()).any(|w| w == field) {
        return Err(match kind {
            PeriodKind::Quarter => Error("the terms don't carry the quarter's mix"),
            PeriodKind::Weekly => Error("the terms don't carry the week's mix"),
        });
    }
    let slot = board
        .slots
        .iter()
        .position(|s| matches!(s.status, SLOT_EMPTY | SLOT_SETTLED))
        .ok_or(Error("the board's contract slots are full"))?;
    let mut components = Vec::with_capacity(board.components.len());
    for (index, c) in board.components.iter().enumerate() {
        let channel = Channel::from_code(c.channel).ok_or_else(bad)?;
        let (mix, _) = pairs.get(usize::from(c.item)).ok_or_else(bad)?;
        let (listed_sources, listed_origins) = board.coverage(index as u8, listing_ts, None);
        if !channels::component_lists(
            usize::from(listed_origins),
            p.min_live_sources,
            channels::settles(target_rule, channel, mix),
        ) {
            return Err(Error("a settling component has too few origins"));
        }
        components.push(ContractComponent {
            item: c.item,
            channel: c.channel,
            sentence: c.sentence,
            listed_sources,
            listed_origins,
            ..ContractComponent::default()
        });
    }
    let contract = Contract {
        period: period_key,
        product_id: *product,
        slot: slot as u8,
        status: ContractStatus::Accumulating,
        target,
        params: board.params,
        params_version: board.params_version,
        base,
        listing_ts,
        freeze_ts,
        expiry_ts,
        terms: *terms,
        items: board
            .items
            .iter()
            .zip(mixes)
            .map(|(i, m)| ContractItem {
                bucket_id: i.bucket_id,
                weight_bps: i.weight_bps,
                mix: m.mix,
                basis: m.basis,
                ..ContractItem::default()
            })
            .collect(),
        components,
        listed: board
            .live
            .iter()
            // A price past its LTA reset is neither an opening nor membership.
            // Backing governs coverage, while every in-effect live source joins.
            .filter(|l| l.in_effect(listing_ts))
            .map(|l| Listed {
                head_id: l.head_id,
                component: l.component,
                duplicate: l.duplicate,
                opening: l.value,
            })
            .collect(),
        listed_by: *who,
        ..Contract::default()
    };
    let cutoff_ts = expiry_ts
        .checked_add(p.challenge_window_secs)
        .ok_or(Error("overflow"))?;
    board.contract_count = board
        .contract_count
        .checked_add(1)
        .ok_or(Error("overflow"))?;
    board.slots[slot] = crate::oracle::records::Slot {
        period: period_key,
        listing_ts,
        freeze_ts,
        expiry_ts,
        status: SLOT_ACCUMULATING,
        freeze_origins: None,
        freeze_window_ts,
        cutoff_ts,
        gen: board.contract_count,
        listed: contract
            .listed
            .iter()
            .map(|l| (l.head_id, l.component))
            .collect(),
        joined: Vec::new(),
    };
    let live = Period {
        status: PeriodStatus::Live,
        effective_listing_ts: listing_ts,
        ..period
    };
    live.validate().map_err(|_| bad())?;
    o.list.put_period(period_key, &live)?;
    o.put(contract_key, &contract)?;
    o.put(keys::board(product), &board)?;
    agenda::schedule(
        o,
        cutoff_ts.saturating_add(1),
        Task::Settle {
            product: *product,
            expiry_ts,
        },
    )
}

/// A source's levels at expiry and at the freeze (the medians of its
/// samples), and its weight. `head` is synced to now: its samples are on the
/// contract.
fn record_level(
    source: &mut SourceRecord,
    contract: &Contract,
    slot: &crate::oracle::records::Slot,
    window_secs: u64,
    head: &Head,
) -> Res<()> {
    // One rule for eligibility, waiting and printing: not retired by K.
    let eligible = head.retired_ts == 0 || head.retired_ts > slot.cutoff_ts;
    let live_at_freeze = head.live_ts != 0
        && head.live_ts <= contract.freeze_ts
        && (head.retired_ts == 0 || head.retired_ts > contract.freeze_ts);
    let s = &head.samples[usize::from(contract.slot)];
    if (eligible || live_at_freeze) && s.waiting > 0 {
        // A claim the contract may admit is still open: it finalizes first
        // (it always can past K), so the record is the same whenever it runs.
        return Err(Error(
            "a source still has claims open the contract may admit",
        ));
    }
    let (level, freeze_level) = samples::levels(
        s,
        &samples::instants(slot.freeze_window_ts, slot.freeze_ts, slot.expiry_ts),
    );
    source.flags &= !(SOURCE_LEVEL | SOURCE_FREEZE_LEVEL | SOURCE_RETIRED);
    if !eligible {
        source.flags |= SOURCE_RETIRED;
    }
    source.origin = s.origin;
    source.freeze_origin = s.freeze_origin;
    source.live_at = head.live_ts;
    source.level = level.unwrap_or(0);
    source.change_ppm = 0;
    if let Some(change) = level.and_then(|l| settle::change_ppm(source.opening, l)) {
        source.flags |= SOURCE_LEVEL;
        source.change_ppm = change;
    }
    source.freeze_level = freeze_level.unwrap_or(0);
    source.freeze_change_ppm = 0;
    if let Some(change) = freeze_level.and_then(|l| settle::change_ppm(source.opening, l)) {
        if live_at_freeze {
            source.flags |= SOURCE_FREEZE_LEVEL;
            source.freeze_change_ppm = change;
        }
    }
    source.integral = r::head_window_integral(
        head,
        usize::from(contract.slot),
        &contract.period,
        contract.listing_ts,
        contract.freeze_ts,
    )?;
    source.weight = time::average(source.integral, window_secs);
    Ok(())
}

fn source_inputs(sources: &[SourceRecord], at_freeze: bool) -> Vec<SourceInput> {
    sources
        .iter()
        .map(|s| {
            let (live, change, origin) = if at_freeze {
                let has = s.flags & SOURCE_FREEZE_LEVEL != 0;
                (has, has.then_some(s.freeze_change_ppm), s.freeze_origin)
            } else {
                (
                    s.flags & SOURCE_RETIRED == 0,
                    (s.flags & SOURCE_LEVEL != 0).then_some(s.change_ppm),
                    s.origin,
                )
            };
            SourceInput {
                live,
                change_ppm: change,
                weight: s.weight,
                origin,
                live_at: s.live_at,
                head_id: s.head_id,
            }
        })
        .collect()
}

/// The component's members in settling order: its listed sources, then
/// those that joined the window (their opening is their fill), retired or
/// not: the membership is fixed.
fn component_sources(board: &Board, contract: &Contract, component: u8) -> Vec<(u32, u8, u64)> {
    let listed = contract
        .listed
        .iter()
        .filter(|l| l.component == component)
        .map(|l| (l.head_id, SOURCE_LISTED, l.opening));
    let joined = board.slots[usize::from(contract.slot)]
        .joined
        .iter()
        .filter(|(_, c)| *c == component)
        .map(|(id, _)| (*id, SOURCE_JOINED, u64::MAX));
    listed.chain(joined).collect()
}

fn settle_component(
    o: &Oracle<'_>,
    board: &Board,
    contract: &mut Contract,
    c: usize,
    p: &Params,
) -> Res<()> {
    // The freeze check: the component's live origins as of the freeze.
    let slot = &board.slots[usize::from(contract.slot)];
    let origins = slot
        .freeze_origins
        .as_ref()
        .and_then(|v| v.get(c).copied())
        .unwrap_or_else(|| {
            board
                .coverage(
                    c as u8,
                    contract.freeze_ts,
                    Some(usize::from(contract.slot)),
                )
                .1
        });
    let comp = &mut contract.components[c];
    comp.freeze_origins = origins;
    comp.flags |= COMPONENT_FREEZE_CHECKED;
    if channels::origins_pass(usize::from(origins), p.min_live_sources) {
        comp.flags |= COMPONENT_FREEZE_PASSED;
    }
    let window_secs = contract
        .freeze_ts
        .checked_sub(contract.listing_ts)
        .ok_or_else(bad)?;
    let mut sources = Vec::new();
    for (head_id, flags, opening) in component_sources(board, contract, c as u8) {
        let mut head = o.head(&contract.product_id, head_id)?;
        if usize::from(head.component) != c {
            return Err(bad());
        }
        // Brought up to now (not stored): a head untouched since the listing
        // starts its samples on the contract, waiting for every claim it
        // revealed before.
        r::sync_head(board, &mut head, o.now)?;
        let mut s = SourceRecord {
            head_id,
            flags,
            live_at: head.live_ts,
            opening: if opening == u64::MAX {
                head.fill_value
            } else {
                opening
            },
            ..SourceRecord::default()
        };
        record_level(&mut s, contract, slot, window_secs, &head)?;
        sources.push(s);
    }
    let inputs = source_inputs(&sources, false);
    let (eligible, duplicate) = settle::eligibility(&inputs);
    for (i, s) in sources.iter_mut().enumerate() {
        s.flags &= !(SOURCE_ELIGIBLE | SOURCE_DUPLICATE);
        if eligible[i] {
            s.flags |= SOURCE_ELIGIBLE;
        }
        if duplicate[i] {
            s.flags |= SOURCE_DUPLICATE;
        }
    }
    let eligible_count = eligible.iter().filter(|&&e| e).count() as u16;
    let duplicate_count = duplicate.iter().filter(|&&d| d).count() as u16;
    let comp = &mut contract.components[c];
    let freeze_passed = comp.flags & COMPONENT_FREEZE_PASSED != 0;
    let mut flags = comp.flags | COMPONENT_SETTLED;
    match settle::settle_component(p, &inputs, 0, freeze_passed) {
        ComponentSettlement::Live {
            change_ppm,
            eligible_sources,
            duplicate_sources,
            weight,
        } => {
            flags |= COMPONENT_LIVE;
            comp.change_ppm = change_ppm;
            comp.eligible = eligible_sources;
            comp.duplicates = duplicate_sources;
            comp.weight = weight;
            comp.degraded = DEGRADED_NONE;
        }
        ComponentSettlement::LastValid { reason, .. } => {
            // The last valid value: the settlement as of the freeze, unless
            // the freeze check itself failed.
            let change = match reason {
                Degraded::FreezeCheckFailed => 0,
                _ => match settle::settle_component(p, &source_inputs(&sources, true), 0, true) {
                    ComponentSettlement::Live { change_ppm, .. } => change_ppm,
                    ComponentSettlement::LastValid { .. } => 0,
                },
            };
            flags |= COMPONENT_LAST_VALID | COMPONENT_FREEZE_RECORDED;
            comp.change_ppm = change;
            comp.freeze_change_ppm = change;
            comp.eligible = eligible_count;
            comp.duplicates = duplicate_count;
            comp.weight = 0;
            comp.degraded = match reason {
                Degraded::FreezeCheckFailed => DEGRADED_FREEZE_CHECK_FAILED,
                Degraded::TooFewOrigins => DEGRADED_TOO_FEW_ORIGINS,
                Degraded::TooLittleWeight => DEGRADED_TOO_LITTLE_WEIGHT,
            };
        }
    }
    comp.flags = flags;
    comp.sources = sources;
    Ok(())
}

/// Whether the contract on `expiry` can settle now: strictly after its
/// cutoff K, so everything at K is in.
pub(crate) fn due(contract: &Contract, now: u64) -> bool {
    contract.status != ContractStatus::Settled
        && now
            > contract
                .expiry_ts
                .saturating_add(contract.params.challenge_window_secs)
}

pub(crate) fn settle(o: &mut Oracle<'_>, product: &[u8; 32], expiry_ts: u64) -> Res<()> {
    let period_key = period_address(product, expiry_ts);
    let contract_key = keys::contract(&period_key);
    let mut contract: Contract = o.load(&contract_key, "no such contract")?;
    let mut board = o.board(product)?;
    let now = o.now;
    if !due(&contract, now) {
        return Err(Error("the contract can't settle yet"));
    }
    let period = o
        .list
        .period_at(&period_key)
        .ok_or(Error("no such period"))?;
    if period.status != PeriodStatus::Live {
        return Err(Error("the period isn't Live"));
    }
    let p = contract.params.rules();
    for c in 0..contract.components.len() {
        settle_component(o, &board, &mut contract, c, &p)?;
    }
    let target = SettlementTarget::from_code(contract.target).ok_or_else(bad)?;
    let mut settlements = Vec::with_capacity(contract.items.len());
    for i in 0..contract.items.len() {
        let readings: [ChannelReading; 3] = core::array::from_fn(|ch| {
            let comp = &contract.components[i * 3 + ch];
            ChannelReading {
                change_ppm: comp.change_ppm,
                degraded: comp.flags & COMPONENT_LIVE == 0,
            }
        });
        let item = &mut contract.items[i];
        let basis = MixBasis::from_code(item.basis).ok_or_else(bad)?;
        let reference = channels::reference(&item.mix, basis, &readings);
        item.reference_flags = REFERENCE_COMPUTED;
        item.reference_ppm = 0;
        item.reference_reason = 0;
        item.degraded_channels = reference.degraded_mask();
        match reference {
            Reference::Available {
                change_ppm,
                assumed,
                ..
            } => {
                item.reference_flags |= REFERENCE_AVAILABLE;
                if assumed {
                    item.reference_flags |= REFERENCE_ASSUMED;
                }
                item.reference_ppm = change_ppm;
            }
            Reference::Unavailable(reason) => item.reference_reason = reason.code(),
        }
        let s = ItemSettlement {
            basket_weight_bps: item.weight_bps,
            contract_change_ppm: contract.components[i * 3 + 1].change_ppm,
            reference,
        };
        contract.items[i].change_ppm = s.change_ppm(target).map_err(|_| bad())?;
        settlements.push(s);
    }
    let change = channels::settlement_change_ppm(target, &settlements).map_err(|_| bad())?;
    let value = settle::settlement_value(contract.base, change).ok_or(Error("overflow"))?;
    contract.index_change_ppm = change;
    contract.value = value;
    contract.digest = settlement_digest(&contract);
    contract.status = ContractStatus::Settled;
    contract.settled_ts = now;
    let settled = Period {
        status: PeriodStatus::Settled,
        settlement_value: value,
        settled_ts: now,
        settlement_digest: contract.digest,
        ..period
    };
    settled.validate().map_err(|_| bad())?;
    o.list.put_period(period_key, &settled)?;
    board.slots[usize::from(contract.slot)].status = SLOT_SETTLED;
    o.put(contract_key, &contract)?;
    o.put(keys::board(product), &board)
}

/// The settlement record's digest: everything the settlement computed, in a
/// fixed order (little-endian integers), so anyone holding the contract
/// recomputes it.
pub fn settlement_digest(c: &Contract) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"ameba-chain/oracle/settlement-v1");
    h.update(c.period.as_ref());
    h.update(c.product_id);
    h.update(c.expiry_ts.to_le_bytes());
    h.update(c.listing_ts.to_le_bytes());
    h.update(c.freeze_ts.to_le_bytes());
    h.update([c.target]);
    h.update(c.params_version.to_le_bytes());
    h.update(c.base.to_le_bytes());
    h.update(c.terms);
    h.update([c.items.len() as u8]);
    for i in &c.items {
        h.update(i.bucket_id);
        h.update(i.weight_bps.to_le_bytes());
        for share in i.mix {
            h.update(share.to_le_bytes());
        }
        h.update([i.basis]);
        h.update(i.change_ppm.to_le_bytes());
        h.update(i.reference_ppm.to_le_bytes());
        h.update([i.reference_flags, i.reference_reason, i.degraded_channels]);
    }
    h.update([c.components.len() as u8]);
    for k in &c.components {
        h.update([k.item, k.channel]);
        h.update(k.sentence);
        h.update(k.listed_sources.to_le_bytes());
        h.update(k.listed_origins.to_le_bytes());
        h.update(k.freeze_origins.to_le_bytes());
        h.update([k.flags, k.degraded]);
        h.update(k.duplicates.to_le_bytes());
        h.update(k.eligible.to_le_bytes());
        h.update(k.weight.to_le_bytes());
        h.update(k.change_ppm.to_le_bytes());
        h.update(k.freeze_change_ppm.to_le_bytes());
    }
    h.update(c.index_change_ppm.to_le_bytes());
    h.update(c.value.to_le_bytes());
    h.finalize().into()
}

/// The period's live value at this state: the contract's settlement
/// arithmetic run on its listed (non-duplicate) and joined Live heads' current values
/// instead of their window levels. Each component's change is the
/// delegation-weighted median of `change_ppm(opening, value)`; items and the
/// index then follow [`settle`] exactly.
///
/// A stand-in for "Heads' latest published value for the period" (owner,
/// Q6 of 16 November), which the model does not otherwise have
/// (`tensor/release/docs/oracle.md`). A
/// guard reference for maker slots, never a settlement value. `None` while
/// the contract is not accumulating or no component has a live head.
pub fn live_value(
    list: &crate::oracle::OracleList,
    product: &[u8; 32],
    expiry_ts: u64,
) -> Option<u64> {
    use crate::oracle::records::HeadStatus;
    let contract = list.contract(product, expiry_ts)?;
    if contract.status != ContractStatus::Accumulating {
        return None;
    }
    // Sources that joined the contract after its listing count as at settlement (`component_sources`): their
    // opening is their fill.
    let joined: Vec<(u32, u8)> = list
        .board(product)
        .and_then(|b| {
            b.slots
                .get(usize::from(contract.slot))
                .map(|s| s.joined.clone())
        })
        .unwrap_or_default();
    let mut any = false;
    let changes: Vec<Option<i64>> = (0..contract.components.len())
        .map(|ci| {
            let listed = contract
                .listed
                .iter()
                .filter(|l| usize::from(l.component) == ci && !l.duplicate)
                .map(|l| (l.head_id, Some(l.opening)));
            let late = joined
                .iter()
                .filter(|(_, c)| usize::from(*c) == ci)
                .map(|(id, _)| (*id, None));
            let mut pairs: Vec<(i64, u64)> = listed
                .chain(late)
                .filter_map(|(id, opening)| {
                    let head = list.head(product, id)?;
                    if head.status != HeadStatus::Live {
                        return None;
                    }
                    Some((
                        settle::change_ppm(opening.unwrap_or(head.fill_value), head.value)?,
                        head.delegation.max(1),
                    ))
                })
                .collect();
            let c = ameba_oracle_heads::median::weighted_median(&mut pairs);
            any |= c.is_some();
            c
        })
        .collect();
    if !any {
        return None;
    }
    let target = SettlementTarget::from_code(contract.target)?;
    let mut settlements = Vec::with_capacity(contract.items.len());
    for (i, item) in contract.items.iter().enumerate() {
        let readings: [ChannelReading; 3] = core::array::from_fn(|ch| ChannelReading {
            change_ppm: changes.get(i * 3 + ch).copied().flatten().unwrap_or(0),
            degraded: changes.get(i * 3 + ch).copied().flatten().is_none(),
        });
        let basis = MixBasis::from_code(item.basis)?;
        let reference = channels::reference(&item.mix, basis, &readings);
        settlements.push(ItemSettlement {
            basket_weight_bps: item.weight_bps,
            contract_change_ppm: changes.get(i * 3 + 1).copied().flatten().unwrap_or(0),
            reference,
        });
    }
    let change = channels::settlement_change_ppm(target, &settlements).ok()?;
    settle::settlement_value(contract.base, change)
}
