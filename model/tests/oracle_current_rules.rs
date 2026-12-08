//! The shared transitions on the review fixes of 2026-10-30, as the oracle
//! program's own transition tests check them: exposure by case numbers and
//! contract generations, never timestamps; what the proposer's slash takes.
//!
//! Ported from the old port's `chain/oracle/tests/current_rules.rs` (removed from main on
//! 6 November 2026): only the types changed (no Solana key); every expected
//! value is the old port's, unchanged. The first value `sync_delegation`
//! returns was AMBA burned there and is slashed (held) here.
use ameba_oracle_heads::Params as Rules;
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
fn each_withdrawal_keeps_only_its_own_contract_exposure_and_cooldown() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    // The first withdrawal never contributed to this contract.
    undelegate(&p, &mut b, &mut h, &mut d, 400, 1_100).unwrap();
    list(&mut b, 0, 40, 1_200, 1_000 + 30 * DAY);
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_300).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 600, 1_300).unwrap();
    assert_eq!(d.held_exposed[0], 400);
    assert_eq!(d.held_exposed[1], 600);
    assert_eq!(required_escrow(&p, &b, &h, &d), 114);
    // The later exit never resets the older withdrawal's cooldown.
    assert_eq!(releasable(&p, &b, &h, &d, 1_100 + p.cooldown_secs), 400);
    let opened = open(&b, &mut h, 1_400);
    record_strike(&p, &mut b, &mut h, opened, 1_500).unwrap();
    close_case(&mut h).unwrap();
    assert_eq!(
        sync_delegation(&p, &mut b, &mut h, &mut d, 1_600).unwrap(),
        60
    );
    assert_eq!(
        d.held_exposed[0], 400,
        "unrelated withdrawal cannot be slashed"
    );
    assert_eq!(d.held_exposed[1], 540);
}

#[test]
fn held_exposure_is_not_unioned_across_overlapping_contracts() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_100, 30 * DAY);
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_200).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 400, 1_200).unwrap();
    list(&mut b, 1, 41, 1_300, 30 * DAY);
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_400).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 600, 1_400).unwrap();
    assert_eq!((d.held_exposed[1], d.held_exposed[3]), (400, 600));
    b.slots[0].status = SLOT_SETTLED;
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_500).unwrap();
    assert_eq!((d.held_exposed[0], d.held_exposed[2]), (400, 600));
    assert_eq!(required_escrow(&p, &b, &h, &d), 114);
}

#[test]
fn proposer_topup_withdrawn_during_the_case_still_answers_it() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut proposer = delegation(2, 1_000);
    join(&mut b, &mut h, &mut proposer, 100, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    open(&b, &mut h, 1_100);
    join(&mut b, &mut h, &mut proposer, 200, 1_200);
    undelegate(&p, &mut b, &mut h, &mut proposer, 200, 1_200).unwrap();
    assert_eq!(proposer_principal(&proposer, &h), 300);
    assert_eq!(
        slash_proposer(&mut b, &mut h, &mut proposer, 300, 1_300).unwrap(),
        300
    );
    assert_eq!((proposer.weight(), proposer.held), (0, 0));
}

#[test]
fn a_lazy_proposer_never_loses_unrelated_held_stake() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut proposer = delegation(2, 1_000);
    join(&mut b, &mut h, &mut proposer, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    undelegate(&p, &mut b, &mut h, &mut proposer, 700, 1_100).unwrap();
    open(&b, &mut h, 1_200);
    assert_eq!(proposer_principal(&proposer, &h), 300);
    slash_proposer(&mut b, &mut h, &mut proposer, 300, 1_300).unwrap();
    assert_eq!(
        proposer.held, 700,
        "not exposed even without a sync/release"
    );
}

#[test]
fn leaving_membership_does_not_erase_an_already_open_cases_liability() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_100, 30 * DAY);
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_200).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 1_000, 1_200).unwrap();
    let opened = open(&b, &mut h, 1_300);
    b.slots[0].listed.clear();
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_400).unwrap();
    assert_eq!(d.held_answering(0, h.case.number, &h.case.open_gens), 1_000);
    record_strike(&p, &mut b, &mut h, opened, 1_500).unwrap();
    close_case(&mut h).unwrap();
    assert_eq!(
        sync_delegation(&p, &mut b, &mut h, &mut d, 1_600).unwrap(),
        100
    );
}

#[test]
fn a_case_after_the_head_left_its_contract_cannot_reach_old_escrow() {
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 1_000, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_100, 30 * DAY);
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_200).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 1_000, 1_200).unwrap();
    b.slots[0].listed.clear();
    let opened = open(&b, &mut h, 1_300);
    assert_eq!(h.case.open_gens, [0; RING]);
    record_strike(&p, &mut b, &mut h, opened, 1_400).unwrap();
    close_case(&mut h).unwrap();
    assert_eq!(
        sync_delegation(&p, &mut b, &mut h, &mut d, 1_500).unwrap(),
        0
    );
    assert_eq!(d.held, 1_000);
}

#[test]
fn pooled_stake_survives_delegator_count_saturation_and_stale_dust() {
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    b.params.floor_activate = 100;
    b.params.min_delegators = 1;
    h.delegators = u16::MAX;
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 100, 1_000);
    assert_eq!(h.delegators, u16::MAX);
    assert!(maybe_activate(&b.params.rules(), &b, &mut h, 1_000));
    h.delegators = 0; // a cached count from the pre-pooling rule is display-only
    d.dust = true;
    h.status = HeadStatus::Open;
    assert!(maybe_activate(&b.params.rules(), &b, &mut h, 1_000));
}

#[test]
fn two_delegators_each_need_their_share_of_backing() {
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    b.params.floor_activate = 100;
    b.params.min_delegators = 2;
    let mut big = delegation(10, 1_000);
    let mut dust = delegation(11, 1_000);
    join(&mut b, &mut h, &mut big, 100, 1_000);
    join(&mut b, &mut h, &mut dust, 1, 1_000);
    assert_eq!(h.delegators, 1);
    assert!(!maybe_activate(&b.params.rules(), &b, &mut h, 1_000));
    join(&mut b, &mut h, &mut dust, 49, 1_100);
    assert_eq!(h.delegators, 2);
    assert!(maybe_activate(&b.params.rules(), &b, &mut h, 1_100));
}

#[test]
fn native_cooldowns_keep_every_distinct_deadline() {
    let mut d = Delegation::default();
    for end in 1..=100 {
        add_cooling(&mut d, 1, end).unwrap();
    }
    assert_eq!(
        d.cooling.len(),
        100,
        "native records have no four-entry Solana limit"
    );
}

#[test]
fn eviction_preserves_listed_contracts_and_releases_only_unfrozen_joins() {
    use tensor_model::oracle::records::{Live, MAX_LIVE};
    let p = rules();
    let (mut b, mut h) = (board(), head(0, 1, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 100, 1_000);
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_100, 30 * DAY);
    list(&mut b, 1, 41, 1_100, 30 * DAY);
    b.slots[1].listed.clear();
    b.slots[1].joined.push((h.head_id, h.component));
    for id in 1..MAX_LIVE {
        b.live.push(Live {
            head_id: id as u32,
            component: 1,
            ..Live::default()
        });
    }
    b.components[1].live_sources = MAX_LIVE as u16;
    sync_delegation(&p, &mut b, &mut h, &mut d, 1_200).unwrap();
    undelegate(&p, &mut b, &mut h, &mut d, 100, 1_200).unwrap();
    assert!(expire_head(&mut b, &mut h, 1_200 + p.cooldown_secs - 1).is_err());
    expire_head(&mut b, &mut h, 1_200 + p.cooldown_secs).unwrap();
    assert_eq!(h.status, HeadStatus::Live);
    assert!(h.evicted_ts > 0);
    assert!(live_entry(&b, h.head_id).is_none());
    assert!(
        b.member(0, h.head_id),
        "listed source stays in its contract"
    );
    assert!(
        !b.member(1, h.head_id),
        "unfrozen join gives its membership back"
    );
    b.slots[0].status = SLOT_SETTLED;
    expire_head(&mut b, &mut h, 1_201 + p.cooldown_secs).unwrap();
    assert_eq!(h.status, HeadStatus::Retired);
}

#[test]
fn freeze_counts_only_backed_members_with_prices_in_effect() {
    use tensor_model::oracle::records::Live;
    let mut b = board();
    b.params.floor_activate = 100;
    b.live = (0..4)
        .map(|id| Live {
            head_id: id,
            component: 1,
            delegation: 100,
            delegators: 1,
            origin: [id as u8; 32],
            since_ts: 1_000,
            ..Live::default()
        })
        .collect();
    list(&mut b, 0, 40, 1_100, 2_000);
    b.slots[0].listed.retain(|&(id, _)| id != 1);
    b.live[2].delegation = 0;
    b.live[3].reset_ts = 2_000;
    capture_freeze_origins(&mut b, 2_000);
    assert_eq!(b.slots[0].freeze_origins.as_ref().unwrap()[1], 1);
}

#[test]
fn an_existing_source_excluded_at_listing_stays_out_after_renewal() {
    let (mut b, mut h) = (board(), head(0, 2, 1_000));
    let mut d = delegation(10, 1_000);
    join(&mut b, &mut h, &mut d, 100, 1_000);
    h.lta.next_reset_ts = 1_100;
    go_live(&mut b, &mut h, 7, 1_000);
    list(&mut b, 0, 40, 1_200, 30 * DAY);
    b.slots[0].listed.clear(); // the listing rejected its expired LTA price
    h.value = 120_000_000;
    h.lta.next_reset_ts = 40 * DAY;
    update_live_print(&mut b, &mut h, 1_300).unwrap();
    assert!(!b.member(0, h.head_id));
    assert_eq!(
        b.coverage(2, 1_300, None),
        (1, 1),
        "counts again at the next listing"
    );
    assert_eq!(b.coverage(2, 30 * DAY, Some(0)), (0, 0));
}
