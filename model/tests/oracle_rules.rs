//! The shared transitions on the review fixes of 2026-10-30, as the oracle
//! program's own transition tests check them: exposure by case numbers and
//! contract generations, never timestamps; what the proposer's slash takes.
//!
//! Ported from the old port's `chain/oracle/tests/rules.rs` (removed from main on
//! 6 November 2026): only the types changed (no Solana key); every expected
//! value is the old port's, unchanged. The first value `sync_delegation`
//! returns was AMBA burned there and is slashed (held) here.
use ameba_oracle_heads::{liability, Params as Rules};
use tensor_model::oracle::records::{
    Board, Component, Delegation, Head, HeadStatus, Item, Params, Slot, RING, SLOT_ACCUMULATING,
    SLOT_SETTLED,
};
use tensor_model::oracle::rules::*;
use tensor_model::oracle::Key;
use tensor_model::Id;

const DAY: u64 = 86_400;

fn rules() -> Rules {
    Rules {
        floor_activate: 1,
        min_delegators: 1,
        ..Rules::spec_defaults()
    }
}

fn key(byte: u8) -> Id {
    Id([byte; 32])
}

fn board() -> Board {
    Board {
        params: Params::from_rules(&rules()),
        params_version: 1,
        items: vec![Item {
            weight_bps: 10_000,
            mix: [2_000, 5_000, 3_000],
            ..Item::default()
        }],
        components: (0..3)
            .map(|c| Component {
                channel: c,
                ..Component::default()
            })
            .collect(),
        slots: vec![Slot::default(); RING],
        ..Board::default()
    }
}

fn head(id: u32, component: u8, now: u64) -> Head {
    Head {
        head_id: id,
        component,
        channel: 1,
        proposer: key(2),
        posted_ts: now,
        expires_ts: now + 14 * DAY,
        accrual: tensor_model::oracle::records::Accrual {
            since_ts: now,
            integral: 0,
        },
        captures: fresh_captures(),
        samples: fresh_samples(),
        ..Head::default()
    }
}

fn delegation(owner: u8, now: u64) -> Delegation {
    Delegation {
        owner: key(owner),
        created_ts: now,
        accrual: tensor_model::oracle::records::Accrual {
            since_ts: now,
            integral: 0,
        },
        captures: fresh_captures(),
        ..Delegation::default()
    }
}

/// A delegation joins at `now` with `amount`.
fn join(b: &mut Board, h: &mut Head, d: &mut Delegation, amount: u64, now: u64) {
    sync_delegation(&rules(), b, h, d, now).unwrap();
    add_delegation(b, h, d, amount, now).unwrap();
}

fn go_live(b: &mut Board, h: &mut Head, origin: u8, now: u64) {
    h.status = HeadStatus::Active;
    h.value = 100_000_000;
    h.origin = [origin; 32];
    make_head_live(b, h, now).unwrap();
}

/// A source case opens on the head as `ChallengeSource` opens one: the next
/// case number, and the generations of the contracts unsettled now.
fn open(b: &Board, h: &mut Head, now: u64) -> u64 {
    h.case.number += 1;
    h.case.open_gens = core::array::from_fn(|i| {
        if b.weighs_in(h, i, b.slots[i].gen) {
            b.slots[i].gen
        } else {
            0
        }
    });
    open_case(h, now).unwrap()
}

fn list(b: &mut Board, slot: usize, period: u8, listing: u64, freeze: u64) {
    b.contract_count += 1;
    b.slots[slot] = Slot {
        period: Key([period; 32]),
        listing_ts: listing,
        freeze_ts: freeze,
        expiry_ts: freeze + 10 * DAY,
        status: SLOT_ACCUMULATING,
        gen: b.contract_count,
        listed: b.live.iter().map(|l| (l.head_id, l.component)).collect(),
        ..Slot::default()
    };
}

#[test]
fn strikes_slash_what_was_exposed_when_the_case_opened() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut active = delegation(10, 1_000);
    let mut left = delegation(11, 1_000);
    let mut late = delegation(12, 1_000);
    join(&mut b, &mut h, &mut active, 100, 1_000);
    join(&mut b, &mut h, &mut left, 100, 1_000);
    go_live(&mut b, &mut h, 7, 1_200);
    let opened = open(&b, &mut h, 1_400);
    // While the case is open, new delegation is fresh; the leaver's held
    // stake stays exposed.
    join(&mut b, &mut h, &mut late, 50, 1_450);
    assert_eq!((late.active, late.fresh), (0, 50));
    sync_delegation(&p, &mut b, &mut h, &mut left, 1_500).unwrap();
    undelegate(&p, &mut b, &mut h, &mut left, 100, 1_500).unwrap();
    assert!(!record_strike(&p, &mut b, &mut h, opened, 1_600).unwrap());
    close_case(&mut h).unwrap();
    let mut burned = 0;
    for d in [&mut active, &mut left, &mut late] {
        burned += sync_delegation(&p, &mut b, &mut h, d, 1_700).unwrap();
    }
    assert_eq!(active.active, 90);
    assert_eq!((left.held_principal, left.held), (90, 90));
    // The fresh tranche came after the opening: untouched, and merged now
    // nothing can strike it.
    assert_eq!((late.active, late.fresh), (50, 0));
    assert_eq!(burned, 20);
    assert_eq!(h.delegation, 140);
    assert_eq!(b.total_delegation, 140);
    assert_eq!(b.live_delegation, 140);
    // Applied once only.
    sync_delegation(&p, &mut b, &mut h, &mut active, 1_800).unwrap();
    assert_eq!(active.active, 90);
}

/// Case numbers order a case against the stake whatever the timestamps: a
/// delegation added in the same second a case opens, after it, is fresh and
/// never struck by it.
#[test]
fn the_same_second_is_ordered_by_case_number() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut first = delegation(10, 1_000);
    join(&mut b, &mut h, &mut first, 100, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    let opened = open(&b, &mut h, 1_000);
    let mut same = delegation(11, 1_000);
    join(&mut b, &mut h, &mut same, 100, 1_000);
    assert_eq!((same.fresh, same.fresh_since_case), (100, 1));
    record_strike(&p, &mut b, &mut h, opened, 1_000).unwrap();
    close_case(&mut h).unwrap();
    sync_delegation(&p, &mut b, &mut h, &mut first, 1_001).unwrap();
    sync_delegation(&p, &mut b, &mut h, &mut same, 1_001).unwrap();
    assert_eq!(first.active, 90);
    assert_eq!((same.active, same.fresh), (100, 0));
}

#[test]
fn escrow_holds_what_the_remaining_strikes_can_take_while_exposed() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    // The head's proposer (key 2) owns it: that makes it the proposer's.
    let mut proposer = delegation(2, 1_000);
    join(&mut b, &mut h, &mut d, 1_000, 1_000);
    join(&mut b, &mut h, &mut proposer, 1_000, 1_000);
    assert!(proposer.is_proposer && !d.is_proposer);
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_100, 1_000 + 30 * DAY);
    for x in [&mut d, &mut proposer] {
        sync_delegation(&p, &mut b, &mut h, x, 2_000).unwrap();
        undelegate(&p, &mut b, &mut h, x, 1_000, 2_000).unwrap();
    }
    let after = 2_000 + p.cooldown_secs;
    assert_eq!(releasable(&p, &b, &h, &d, after - 1), 0);
    // It weighed in the unsettled contract: 19% stays (two strikes left).
    for x in [&mut d, &mut proposer] {
        sync_delegation(&p, &mut b, &mut h, x, after).unwrap();
    }
    assert!(exposed(&b, &h, &d));
    assert_eq!(required_escrow(&p, &b, &h, &d), 190);
    assert_eq!(releasable(&p, &b, &h, &d, after), 810);
    // The proposer's escrow is all of it.
    assert_eq!(required_escrow(&p, &b, &h, &proposer), 1_000);
    assert_eq!(releasable(&p, &b, &h, &proposer, after), 0);
    release(&mut d, 810).unwrap();
    assert_eq!((d.held, d.held_principal), (190, 1_000));
    let opened = open(&b, &mut h, after);
    record_strike(&p, &mut b, &mut h, opened, after + 1).unwrap();
    close_case(&mut h).unwrap();
    // The case opened after the exit, while the escrow was kept for the
    // unsettled contract: the held stake answers for it as if delegated.
    sync_delegation(&p, &mut b, &mut h, &mut d, after + 2).unwrap();
    assert_eq!((d.held, d.held_principal), (90, 900));
    assert_eq!(required_escrow(&p, &b, &h, &d), 90);
    assert_eq!(releasable(&p, &b, &h, &d, after + 2), 0);
    // Once the contract settles, nothing is exposed and the rest comes back.
    b.slots[0].status = SLOT_SETTLED;
    assert!(!exposed(&b, &h, &d));
    assert_eq!(releasable(&p, &b, &h, &d, after + 3), 90);
    // A case opened after the settlement is not the escrow's.
    let opened = open(&b, &mut h, after + 4);
    assert!(!exposed(&b, &h, &d));
    record_strike(&p, &mut b, &mut h, opened, after + 5).unwrap();
    close_case(&mut h).unwrap();
    sync_delegation(&p, &mut b, &mut h, &mut d, after + 6).unwrap();
    assert_eq!(d.held, 90);
    release(&mut d, 90).unwrap();
    assert_eq!((d.held, d.held_principal), (0, 0));
    assert!(closable(&b, &h, &d));
}

/// Cooling never exposes stake to a case it was not exposed to: fresh stake
/// added during a case keeps its exemption once it leaves, and stake held
/// from before the case keeps it when more leaves during it.
#[test]
fn cooling_keeps_what_a_case_could_not_strike() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 100, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    // 40 leaves before any case: held, kept for no contract.
    undelegate(&p, &mut b, &mut h, &mut d, 40, 1_100).unwrap();
    let opened = open(&b, &mut h, 1_200);
    // 50 more arrives during the case (fresh), then 60 leaves, the fresh
    // part first.
    join(&mut b, &mut h, &mut d, 50, 1_300);
    assert_eq!((d.active, d.fresh), (60, 50));
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_400).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 60, 1_400).unwrap();
    // Exempt from case 1: the 40 held from before it and the 50 fresh.
    assert_eq!(d.held_answering(0, h.case.number, &h.case.open_gens), 10);
    assert_eq!((d.held_principal, d.held), (100, 100));
    record_strike(&p, &mut b, &mut h, opened, 1_500).unwrap();
    close_case(&mut h).unwrap();
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_600).unwrap();
    // The strike takes 10% of the 10 it could reach (the active part that
    // left during the case) and 10% of the 50 still active.
    assert_eq!(d.active, 45);
    assert_eq!((d.held_principal, d.held), (99, 99));
    // No case it is exempt from remains: held like the rest.
    assert_eq!(d.case_ref, 0);
}

/// The winners share what the proposer's slash actually took: principal
/// already released backs nothing.
#[test]
fn the_proposer_slash_takes_only_what_is_held() {
    let p = rules();
    let (mut b, mut h) = (board(), head(1, 1, 1_000));
    let mut proposer = delegation(2, 1_000);
    join(&mut b, &mut h, &mut proposer, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    undelegate(&p, &mut b, &mut h, &mut proposer, 1_000, 1_100).unwrap();
    // A case opened before this exit still reaches its principal.
    h.case.number = 1;
    h.unresolved_cases = 1;
    proposer.case_ref = 1;
    proposer.held_case_adjust[0] = 1_000;
    // Half released (as an earlier escrow could have freed it).
    release(&mut proposer, 500).unwrap();
    assert_eq!((proposer.held, proposer.held_principal), (500, 1_000));
    let take = liability::slash(proposer_principal(&proposer, &h), p.proposer_slash_bps);
    assert_eq!(take, 1_000);
    let taken = slash_proposer(&mut b, &mut h, &mut proposer, take, 2_000).unwrap();
    assert_eq!(taken, 500);
    assert_eq!(proposer.proposer_slashed, 500);
    assert_eq!((proposer.held, proposer.held_principal), (0, 0));
}

#[test]
fn the_proposer_pays_a_falling_source_case_once() {
    let p = rules();
    let mut b = board();
    let mut h = head(1, 1, 1_000);
    let mut proposer = delegation(2, 1_000);
    let mut other = delegation(11, 1_000);
    join(&mut b, &mut h, &mut proposer, 1_000, 1_000);
    join(&mut b, &mut h, &mut other, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    let opened = open(&b, &mut h, 1_500);
    sync_delegation(&p, &mut b, &mut h, &mut proposer, 2_000).unwrap();
    let take = liability::slash(proposer_principal(&proposer, &h), p.proposer_slash_bps);
    assert_eq!(
        slash_proposer(&mut b, &mut h, &mut proposer, take, 2_000).unwrap(),
        take
    );
    record_strike(&p, &mut b, &mut h, opened, 2_000).unwrap();
    proposer.applied_strikes = h.strikes.len() as u8;
    close_case(&mut h).unwrap();
    let burned = sync_delegation(&p, &mut b, &mut h, &mut other, 2_100).unwrap()
        + sync_delegation(&p, &mut b, &mut h, &mut proposer, 2_100).unwrap();
    assert_eq!(proposer.weight(), 0);
    assert_eq!(proposer.proposer_slashed, 1_000);
    assert_eq!(other.active, 900);
    // Only the ordinary slash burns; the proposer's AMBA goes to the winners.
    assert_eq!(burned, 100);
    assert_eq!(h.delegation, 900);
    assert_eq!(h.delegators, 1);
}

/// A source that goes live inside an accumulating contract's window is one of
/// its members; after the freeze it is not.
#[test]
fn a_source_live_in_the_window_joins_the_contract() {
    let (mut b, mut h) = (board(), head(4, 2, 1_000));
    list(&mut b, 0, 40, 1_000, 5_000);
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 100, 1_000);
    go_live(&mut b, &mut h, 7, 2_000);
    assert_eq!(b.slots[0].joined, vec![(4, 2)]);
    let mut late = head(5, 2, 1_000);
    let mut e = delegation(11, 1_000);
    join(&mut b, &mut late, &mut e, 100, 1_000);
    go_live(&mut b, &mut late, 8, 5_000);
    assert_eq!(
        b.slots[0].joined,
        vec![(4, 2)],
        "live at the freeze: not a member"
    );
}
