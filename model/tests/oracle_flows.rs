//! Calls on the oracle list: the claim rules of the review fixes of
//! 2026-10-30 (ruling deadlines, a full live list, one update prize a day,
//! observations dated by their commit, LTA prices in effect) and the prize
//! roll-over.
//!
//! Ported from the old port's `chain/oracle/tests/flows.rs` (removed from
//! main on 6 November 2026). The old in-memory host is the oracle list; the
//! proposer's stake is a stand-in staking list in which it has pointed
//! 100,000 at every source (the old test staked 100,000 with the oracle).
//! Every expected value is the old port's, unchanged. Each call also checks
//! that the total cash never changes and every backing balances.
use std::collections::BTreeMap;

use tensor_model::oracle::calls::{File, Reveal, Target};
use tensor_model::oracle::records::{
    Board, ClaimKind, ClaimStatus, Epoch, Head, HeadStatus, Item, Live, Lta, Params, Ruling,
    MAX_LIVE,
};
use tensor_model::oracle::{keys, Call, Ctx, Key, OracleList};
use tensor_model::{Id, Res, Source, StakeView};

const DAY: u64 = 86_400;
const T0: u64 = 1_800_000_000;
const P: [u8; 32] = [9; 32];

/// A stand-in staking list: each account has pointed the same amount at
/// every source.
#[derive(Default)]
struct Pointed(BTreeMap<Id, u64>);

impl StakeView for Pointed {
    fn pointed(&self, owner: &Id, _: &Source) -> u64 {
        self.0.get(owner).copied().unwrap_or(0)
    }
}

fn key(b: u8) -> Id {
    Id([b; 32])
}

const OPERATOR: u8 = 1;
const PROPOSER: u8 = 2;
const FETCHER: u8 = 3;
const CHALLENGER: u8 = 4;
const FUNDER: u8 = 5;

struct Net {
    list: OracleList,
    stake: Pointed,
    cash: u64,
    now: u64,
    height: u64,
}

impl Net {
    fn try_as(&mut self, who: u8, call: Call) -> Res<()> {
        self.try_signed(who, &[], call)
    }

    fn try_signed(&mut self, who: u8, signers: &[u8], call: Call) -> Res<()> {
        let ctx = Ctx {
            now: self.now,
            height: self.height,
            signer: key(who),
            signers: std::iter::once(key(who))
                .chain(signers.iter().map(|b| key(*b)))
                .collect(),
        };
        let before = self.list.clone();
        let r = self.list.apply(&ctx, &call, &self.stake);
        if r.is_err() {
            assert_eq!(self.list, before, "a rejected call changes nothing");
        }
        self.check();
        r
    }

    fn check(&self) {
        assert_eq!(self.list.total_cash().unwrap(), self.cash);
        self.list.check_backing().unwrap();
    }

    fn ok(&mut self, who: u8, call: Call) {
        self.try_as(who, call).unwrap();
    }

    /// The next node, `secs` later, running what fell due.
    fn after(&mut self, secs: u64) {
        self.now += secs;
        self.height += 1;
        self.list.tick(self.now, self.height).unwrap();
        self.check();
    }

    fn get<T: borsh::BorshDeserialize>(&self, k: &Key) -> T {
        self.list.get(k).unwrap().expect("record")
    }

    fn put<T: borsh::BorshSerialize>(&mut self, k: Key, value: &T) {
        self.list.stage_record(k, borsh::to_vec(value).unwrap());
    }

    fn board(&self) -> Board {
        self.get(&keys::board(&P))
    }

    fn head(&self, id: u32) -> Head {
        self.get(&keys::head(&P, id))
    }

    fn cash(&self, who: u8) -> u64 {
        self.list.cash(&key(who))
    }

    fn seal(&mut self, bytes: &[u8]) -> [u8; 32] {
        self.ok(
            OPERATOR,
            Call::Seal {
                kind: 2,
                bytes: bytes.to_vec(),
            },
        );
        sha2::Digest::finalize(<sha2::Sha256 as sha2::Digest>::new_with_prefix(bytes)).into()
    }

    /// A head on `component`, posted and backed until Active.
    fn post(&mut self, component: u8) -> u32 {
        let id = self.board().head_count;
        let spec = self.seal(format!("spec {id}").as_bytes());
        self.ok(
            PROPOSER,
            Call::PostHead {
                product: P,
                expected_head: id,
                component,
                access_class: 0,
                amount: 1_000,
                spec,
                name: format!("head {id}"),
            },
        );
        assert_eq!(self.head(id).status, HeadStatus::Active);
        id
    }

    fn reveal(value: u64, source_ts: u64, lta: Lta) -> Reveal {
        Reveal {
            value,
            source_ts,
            origin: [value as u8; 32],
            lta,
            salt: [7; 32],
            evidence: Default::default(),
        }
    }

    /// A claim committed now and revealed in the next block.
    fn claim(&mut self, head: u32, kind: ClaimKind, r: &Reveal) -> Res<u32> {
        let seq = self.head(head).claim_seq;
        let hash = tensor_model::oracle::calls::commitment(&P, head, seq, &key(FETCHER), r);
        self.try_as(
            FETCHER,
            Call::Commit {
                product: P,
                head,
                expected_seq: seq,
                kind,
                commit_hash: hash,
                bond: 10,
            },
        )?;
        self.after(1);
        self.try_as(
            FETCHER,
            Call::Reveal {
                product: P,
                head,
                seq,
                reveal: r.clone(),
            },
        )?;
        Ok(seq)
    }

    fn claim_of(&self, head: u32, seq: u32) -> tensor_model::oracle::records::Claim {
        self.get(&keys::claim(&P, head, seq))
    }
}

fn params() -> Params {
    Params {
        min_delegators: 1,
        floor_post: 100,
        alpha_bps: 0,
        floor_activate: 100,
        beta_bps: 0,
        claim_bond: 10,
        challenge_bond: 10,
        challenge_window_secs: 100,
        challenge_extension_secs: 10,
        base_fill_prize: 5,
        base_update_prize: 2,
        prize_cut_bps: 1_000,
        ..Params::default()
    }
}

fn net() -> Net {
    // The council the old test set first is named in genesis.
    let seats: Vec<Id> = (50..55).map(key).collect();
    let cash = [PROPOSER, FETCHER, CHALLENGER, FUNDER].map(|who| (key(who), 1_000_000));
    let list = OracleList::genesis(key(OPERATOR), &seats, cash).unwrap();
    let mut n = Net {
        cash: list.total_cash().unwrap(),
        list,
        stake: Pointed::default(),
        now: T0,
        height: 1,
    };
    n.ok(
        OPERATOR,
        Call::InitBoard {
            product: P,
            params: params(),
            items: vec![Item {
                bucket_id: [1; 32],
                weight_bps: 10_000,
                mix: [5_000, 3_000, 2_000],
                basis: 1,
            }],
        },
    );
    for c in 0..3u8 {
        let sentence = n.seal(format!("sentence {c}").as_bytes());
        n.ok(
            OPERATOR,
            Call::SetComponent {
                product: P,
                index: c,
                sentence,
            },
        );
    }
    // Where the old test staked 100,000 with the oracle.
    n.stake.0.insert(key(PROPOSER), 100_000);
    n
}

fn file() -> File {
    File {
        bond: 10,
        reason: 0,
        alternative_value: 0,
        alternative_source_ts: 0,
        evidence: Default::default(),
        reason_hash: [1; 32],
    }
}

/// A challenge nobody rules: past the claim's ruling deadline it times out
/// (its bond back), the claim stands for its bonds alone, prints nothing and
/// earns no prize, and no ruling is taken any more. Late challenges extend
/// the window only up to the deadline.
#[test]
fn an_unruled_challenge_times_out_at_the_ruling_deadline() {
    let mut n = net();
    n.ok(
        OPERATOR,
        Call::SetRulingDeadline {
            product: P,
            secs: 50,
        },
    );
    let h = n.post(0);
    let seq = n
        .claim(h, ClaimKind::Fill, &Net::reveal(500, n.now, Lta::default()))
        .unwrap();
    let challenger = n.cash(CHALLENGER);
    n.after(95);
    n.ok(
        CHALLENGER,
        Call::ChallengeClaim {
            product: P,
            head: h,
            seq,
            file: file(),
        },
    );
    let c = n.claim_of(h, seq);
    // Window end 100 after the reveal; the deadline 50 after that.
    assert_eq!(c.ruling_deadline_ts, c.revealed_ts + 150);
    assert_eq!(c.window_end_ts, c.revealed_ts + 105, "extended");
    // At the window's end nothing resolves: a challenge waits for its ruling.
    n.after(10);
    assert_eq!(n.claim_of(h, seq).status, ClaimStatus::Revealed);
    // At the deadline: no ruling any more, and the agenda resolves it.
    n.now = c.ruling_deadline_ts - 1;
    let late_rule = |n: &mut Net| {
        n.try_signed(
            50,
            &[51, 52],
            Call::Rule {
                product: P,
                head: h,
                target: Target::Claim(seq),
                challenger: key(CHALLENGER),
                ruling: Ruling::Won,
                expected_epoch: 1,
            },
        )
    };
    n.after(1);
    assert!(late_rule(&mut n).is_err(), "no ruling from the deadline");
    let c = n.claim_of(h, seq);
    assert_eq!(c.status, ClaimStatus::Stood);
    assert_eq!(c.to_claimant, 10, "its own bond");
    assert_eq!((c.challenges[0].paid_usdc, c.prize_points), (10, 0));
    assert_eq!(n.cash(CHALLENGER), challenger);
    let head = n.head(h);
    assert_eq!(head.status, HeadStatus::Active, "never vetted: no print");
    assert_eq!((head.value, head.open_fill, head.open_claims), (0, None, 0));
    assert!(n.board().live.is_empty());
}

/// A fill on a full live list stands for its bonds, prints nothing, earns
/// nothing, and the head stays Active for a later fill.
#[test]
fn a_fill_on_a_full_live_list_stands_for_its_bond() {
    let mut n = net();
    let h = n.post(0);
    let mut b = n.board();
    b.live = (0..MAX_LIVE as u32)
        .map(|i| Live {
            head_id: 1_000 + i,
            component: 1,
            ..Live::default()
        })
        .collect();
    n.put(keys::board(&P), &b);
    let seq = n
        .claim(h, ClaimKind::Fill, &Net::reveal(500, n.now, Lta::default()))
        .unwrap();
    n.after(100);
    let c = n.claim_of(h, seq);
    assert_eq!(
        (c.status, c.to_claimant, c.prize_points),
        (ClaimStatus::Stood, 10, 0)
    );
    let head = n.head(h);
    assert_eq!(
        (head.status, head.value, head.open_fill),
        (HeadStatus::Active, 0, None)
    );
}

/// Updates: an observation dated after its commit is refused; one update
/// prize per head per UTC day of source time; the head's value is its latest
/// observation whatever order claims finalize in.
#[test]
fn updates_earn_once_a_day_and_the_latest_observation_stands() {
    let mut n = net();
    let h = n.post(0);
    n.claim(h, ClaimKind::Fill, &Net::reveal(500, n.now, Lta::default()))
        .unwrap();
    n.after(100);
    assert_eq!(n.head(h).status, HeadStatus::Live);
    // Dated after its commit: refused at the reveal.
    let ahead = n.now + 1;
    assert!(n
        .claim(
            h,
            ClaimKind::Update,
            &Net::reveal(510, ahead, Lta::default())
        )
        .is_err());
    n.after(DAY);
    let day = n.now;
    // Two observations of one day, the later one revealed first.
    let late = n
        .claim(
            h,
            ClaimKind::Update,
            &Net::reveal(520, day - 10, Lta::default()),
        )
        .unwrap();
    let early = n
        .claim(
            h,
            ClaimKind::Update,
            &Net::reveal(530, day - 20, Lta::default()),
        )
        .unwrap();
    n.after(200);
    let (a, b) = (n.claim_of(h, late), n.claim_of(h, early));
    assert_eq!(
        (a.status, b.status),
        (ClaimStatus::Stood, ClaimStatus::Stood)
    );
    assert_eq!(a.prize_points + b.prize_points, 2, "one prize that day");
    let head = n.head(h);
    assert_eq!((head.value, head.value_source_ts), (520, day - 10));
}

#[test]
fn a_fill_losing_its_backing_returns_the_bond_without_going_live() {
    let mut n = net();
    let h = n.post(0);
    let seq = n
        .claim(h, ClaimKind::Fill, &Net::reveal(500, n.now, Lta::default()))
        .unwrap();
    n.ok(
        PROPOSER,
        Call::Undelegate {
            product: P,
            head: h,
            amount: 1_000,
        },
    );
    n.after(100);
    let claim = n.claim_of(h, seq);
    assert_eq!(
        (claim.status, claim.to_claimant, claim.prize_points),
        (ClaimStatus::Stood, 10, 0)
    );
    assert_eq!(n.head(h).status, HeadStatus::Active);
    assert!(n.board().live.is_empty());
}

#[test]
fn posted_sources_fix_liability_and_dispute_terms() {
    type Change = fn(&mut Params);
    let changes: [Change; 13] = [
        |p| p.challenge_window_secs += 1,
        |p| p.challenge_extension_secs += 1,
        |p| p.challenge_bond += 1,
        |p| p.floor_activate += 1,
        |p| p.min_delegators += 1,
        |p| p.slash_rate_bps += 1,
        |p| p.max_strikes += 1,
        |p| p.proposer_slash_bps -= 1,
        |p| p.cooldown_secs += 1,
        |p| p.base_fill_prize += 1,
        |p| p.fill_prize_slope_ppb += 1,
        |p| p.base_update_prize += 1,
        |p| p.update_prize_slope_ppb += 1,
    ];
    for (index, change) in changes.iter().enumerate() {
        let mut n = net();
        let board = n.board();
        let mut params = board.params;
        change(&mut params);
        assert!(params.valid(), "case {index} must remain otherwise valid");
        n.ok(
            OPERATOR,
            Call::SetBoardParams {
                product: P,
                expected_version: board.params_version,
                params,
            },
        );
        // Restore the posting fixture before posting the first source.
        n.ok(
            OPERATOR,
            Call::SetBoardParams {
                product: P,
                expected_version: n.board().params_version,
                params: board.params,
            },
        );
        n.post(0);
        let version = n.board().params_version;
        assert!(
            n.try_as(
                OPERATOR,
                Call::SetBoardParams {
                    product: P,
                    expected_version: version,
                    params,
                }
            )
            .is_err(),
            "case {index} changed after posting"
        );
        assert_eq!(n.board().params_version, version);
    }
    let mut n = net();
    n.ok(
        OPERATOR,
        Call::SetRulingDeadline {
            product: P,
            secs: 1_000,
        },
    );
    n.post(0);
    assert!(n
        .try_as(
            OPERATOR,
            Call::SetRulingDeadline {
                product: P,
                secs: 2_000
            }
        )
        .is_err());
    assert_eq!(n.board().ruling_deadline_secs, 1_000);
}

#[test]
fn fill_replays_and_observations_before_posting_earn_no_update_prize() {
    let mut n = net();
    let h = n.post(0);
    let fill = Net::reveal(500, n.now, Lta::default());
    n.claim(h, ClaimKind::Fill, &fill).unwrap();
    n.after(100);
    let replay = n.claim(h, ClaimKind::Update, &fill).unwrap();
    n.after(100);
    assert_eq!(n.claim_of(h, replay).prize_points, 0);
    let old = n
        .claim(
            h,
            ClaimKind::Update,
            &Net::reveal(510, T0 - DAY, Lta::default()),
        )
        .unwrap();
    n.after(100);
    assert_eq!(n.claim_of(h, old).prize_points, 0);
    // A different observation on the posting/fill day can earn its one update prize.
    let fresh = n
        .claim(
            h,
            ClaimKind::Update,
            &Net::reveal(520, T0 + 1, Lta::default()),
        )
        .unwrap();
    n.after(100);
    assert_eq!(n.claim_of(h, fresh).prize_points, 2);
    assert_eq!(n.head(h).value, 520);
}

#[test]
fn a_listing_excludes_expired_prices_but_keeps_unbacked_in_effect_members() {
    use ameba_oracle_heads::time;
    use tensor_model::oracle::calls::ListedMix;
    use tensor_model::oracle::records::Contract;
    let mut n = net();
    let expiry_ts = time::quarter_start(2027, 2);
    n.ok(
        OPERATOR,
        Call::CreateQuarterPeriod {
            product: P,
            planned_listing_ts: T0,
            expiry_ts,
        },
    );
    let mut board = n.board();
    board.params.min_live_sources = 1;
    // Each component has a backed opening. The LTA component also has one
    // expired price and an in-effect source temporarily below its floor.
    board.live = (0..3)
        .map(|c| Live {
            head_id: c as u32,
            component: c,
            since_ts: T0 - 1,
            delegation: 1_000,
            delegators: 1,
            value: 500,
            origin: [c + 1; 32],
            ..Live::default()
        })
        .collect();
    board.live.push(Live {
        head_id: 3,
        component: 2,
        since_ts: T0 - 1,
        delegation: 1_000,
        delegators: 1,
        value: 700,
        origin: [4; 32],
        reset_ts: T0,
        ..Live::default()
    });
    board.live.push(Live {
        head_id: 4,
        component: 2,
        since_ts: T0 - 1,
        delegation: 1,
        delegators: 1,
        value: 600,
        origin: [5; 32],
        ..Live::default()
    });
    n.put(keys::board(&P), &board);
    let mixes = vec![ListedMix {
        mix: [5_000, 3_000, 2_000],
        basis: 1,
    }];
    // Build the public listing commitment, identical to the sealed council terms.
    use sha2::Digest;
    let mut hash = sha2::Sha256::new();
    hash.update(b"amoeba-oracle-listing-mix-v1\n");
    hash.update(P);
    hash.update(time::quarter_start(2027, 1).to_le_bytes());
    hash.update([1]);
    hash.update([1; 32]);
    for share in mixes[0].mix {
        hash.update(share.to_le_bytes());
    }
    hash.update([mixes[0].basis]);
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let terms = n.seal(format!("{{\"mixCommitment\":\"{hex}\"}}").as_bytes());
    n.ok(
        OPERATOR,
        Call::ListContract {
            product: P,
            expiry_ts,
            base: 1_000_000,
            target: 1,
            terms,
            mixes,
        },
    );
    let period = tensor_model::oracle::period_address(&P, expiry_ts);
    let contract: Contract = n.get(&keys::contract(&period));
    assert_eq!(
        contract
            .listed
            .iter()
            .map(|l| l.head_id)
            .collect::<Vec<_>>(),
        [0, 1, 2, 4]
    );
    assert_eq!(
        (
            contract.components[2].listed_sources,
            contract.components[2].listed_origins
        ),
        (2, 1)
    );
    assert!(n.board().member(usize::from(contract.slot), 4));
    assert!(!n.board().member(usize::from(contract.slot), 3));
}

/// An LTA price counts from its effective date: a claim of one not yet in
/// effect at its source time is refused; in effect, it reveals.
#[test]
fn an_lta_price_reveals_only_in_effect() {
    let mut n = net();
    let h = n.post(2);
    let at = n.now;
    let ahead = Lta {
        effective_from_ts: at + 30 * DAY,
        next_reset_ts: at + 120 * DAY,
        ..Lta::default()
    };
    assert!(n
        .claim(h, ClaimKind::Fill, &Net::reveal(500, at, ahead))
        .is_err());
    // (Its commit holds the head's fill until it refunds; another head.)
    let h = n.post(2);
    let now = Lta {
        effective_from_ts: at - DAY,
        ..ahead
    };
    let at = n.now;
    n.claim(h, ClaimKind::Fill, &Net::reveal(500, at, now))
        .unwrap();
}

/// An ended month's prize money no prize can claim rolls into the current
/// month's pool, once; every prize earned stays payable in full.
#[test]
fn unclaimable_prize_money_rolls_over_once() {
    let mut n = net();
    let h = n.post(0);
    n.ok(
        FUNDER,
        Call::Fund {
            product: P,
            amount: 1_000,
        },
    );
    let seq = n
        .claim(h, ClaimKind::Fill, &Net::reveal(500, n.now, Lta::default()))
        .unwrap();
    n.after(100);
    let c = n.claim_of(h, seq);
    assert_eq!(c.prize_points, 5);
    let month = c.epoch;
    let ended: Epoch = n.get(&keys::epoch(&P, month));
    assert_eq!((ended.prize_pool, ended.prize_points), (100, 5));
    let roll = |n: &mut Net| n.try_as(FUNDER, Call::RollOverPrizes { product: P, month });
    assert!(roll(&mut n).is_err(), "the month hasn't ended");
    n.now = ended.end_ts;
    n.after(1);
    roll(&mut n).unwrap();
    assert!(roll(&mut n).is_err(), "once");
    let ended: Epoch = n.get(&keys::epoch(&P, month));
    let next: Epoch = n.get(&keys::epoch(&P, month + 1));
    assert_eq!((ended.prize_pool, ended.rolled_out), (5, 95));
    assert_eq!((next.prize_pool, next.rolled_in), (95, 95));
    let fetcher = n.cash(FETCHER);
    n.ok(
        FETCHER,
        Call::ClaimPrize {
            product: P,
            head: h,
            seq,
        },
    );
    assert_eq!(n.cash(FETCHER), fetcher + 5, "paid in full");
}

#[test]
fn an_evicted_live_source_still_updates_its_frozen_contract_without_a_prize() {
    use ameba_oracle_heads::time;
    use sha2::Digest;
    use tensor_model::oracle::calls::ListedMix;
    use tensor_model::oracle::records::{Contract, WINDOW_SAMPLES};

    let mut n = net();
    let mut heads = Vec::new();
    for component in 0..3 {
        let h = n.post(component);
        let fill = Net::reveal(500, n.now, Lta::default());
        n.claim(h, ClaimKind::Fill, &fill).unwrap();
        n.after(100);
        assert_eq!(n.head(h).status, HeadStatus::Live);
        heads.push(h);
    }
    let h = heads[0];
    let expiry_ts = time::quarter_start(2027, 2);
    n.ok(
        OPERATOR,
        Call::CreateQuarterPeriod {
            product: P,
            planned_listing_ts: n.now,
            expiry_ts,
        },
    );
    let mixes = vec![ListedMix {
        mix: [5_000, 3_000, 2_000],
        basis: 1,
    }];
    let mut hash = sha2::Sha256::new();
    hash.update(b"amoeba-oracle-listing-mix-v1\n");
    hash.update(P);
    hash.update(time::quarter_start(2027, 1).to_le_bytes());
    hash.update([1]);
    hash.update([1; 32]);
    for share in mixes[0].mix {
        hash.update(share.to_le_bytes());
    }
    hash.update([mixes[0].basis]);
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let terms = n.seal(format!("{{\"mixCommitment\":\"{hex}\"}}").as_bytes());
    n.ok(
        OPERATOR,
        Call::ListContract {
            product: P,
            expiry_ts,
            base: 1_000_000,
            target: 1,
            terms,
            mixes,
        },
    );
    let period = tensor_model::oracle::period_address(&P, expiry_ts);
    let contract: Contract = n.get(&keys::contract(&period));
    let slot = usize::from(contract.slot);
    assert!(n.board().member(slot, h));

    // Only the unrelated live-list entries are synthetic. The tested source,
    // contract, withdrawal, eviction and update all use the public call path.
    let mut board = n.board();
    for id in 100..100 + MAX_LIVE - board.live.len() {
        board.live.push(Live {
            head_id: id as u32,
            component: 0,
            since_ts: n.now,
            delegation: 1_000,
            delegators: 1,
            value: 500,
            origin: [id as u8; 32],
            ..Live::default()
        });
        board.components[0].live_sources += 1;
        board.total_delegation += 1_000;
        board.live_delegation += 1_000;
    }
    n.put(keys::board(&P), &board);
    let cooldown = board.params.cooldown_secs;
    n.now = contract.freeze_ts - cooldown;
    n.ok(
        PROPOSER,
        Call::Undelegate {
            product: P,
            head: h,
            amount: 1_000,
        },
    );
    n.after(cooldown + 1);
    n.ok(
        FETCHER,
        Call::Expire {
            product: P,
            head: h,
        },
    );
    let evicted = n.head(h);
    assert_eq!(evicted.status, HeadStatus::Live);
    assert_eq!(evicted.evicted_ts, n.now);
    assert!(n.board().member(slot, h));
    assert!(!n.board().live.iter().any(|live| live.head_id == h));
    assert!(evicted.samples[slot].at.iter().all(|s| s.value == 500));

    let epoch_month = time::month_id(n.now);
    let before_epoch: Option<Epoch> = n.list.epoch(&P, epoch_month);
    let points_before = before_epoch.map_or(0, |e| e.prize_points);
    let prize_day_before = evicted.last_prize_day;
    let update = Net::reveal(750, n.now, Lta::default());
    let seq = n.claim(h, ClaimKind::Update, &update).unwrap();
    n.after(100);
    let claim = n.claim_of(h, seq);
    let updated = n.head(h);
    assert_eq!(claim.status, ClaimStatus::Stood);
    assert_eq!(claim.to_claimant, 10, "the fetcher's bond returns");
    assert_eq!(claim.prize_points, 0, "an evicted source earns no prize");
    assert_eq!(updated.last_prize_day, prize_day_before);
    assert_eq!(updated.status, HeadStatus::Live);
    assert_eq!(updated.value, 750);
    assert_eq!(updated.evicted_ts, evicted.evicted_ts);
    assert!(!n.board().live.iter().any(|live| live.head_id == h));
    assert!(n.board().member(slot, h));
    assert_eq!(updated.samples[slot].waiting, 0);
    assert!(updated.samples[slot].at[..WINDOW_SAMPLES]
        .iter()
        .all(|s| s.value == 500));
    assert!(updated.samples[slot].at[WINDOW_SAMPLES..]
        .iter()
        .all(|s| s.value == 750 && s.source_ts == update.source_ts));
    let after_epoch: Option<Epoch> = n.list.epoch(&P, epoch_month);
    assert_eq!(after_epoch.map_or(0, |e| e.prize_points), points_before);
}

/// The house's revenue (docs/oracle.md): what the chain moved into the oracle is the house's
/// cash, then funds the board exactly as a Fund of the same amount does (the prize cut, then the delegators); a board
/// that cannot take it leaves the cash with the house; nothing is refused.
#[test]
fn house_revenue_funds_the_board_as_a_fund_does() {
    const HOUSE: u8 = 9;
    let (mut n, mut f) = (net(), net());
    n.cash += 1_000; // moved in from the chain (its OP_HOUSE_REVENUE import)
    n.ok(
        HOUSE,
        Call::HouseRevenue {
            product: P,
            amount: 1_000,
        },
    );
    f.ok(
        FUNDER,
        Call::Fund {
            product: P,
            amount: 1_000,
        },
    );
    let (a, b) = (n.board(), f.board());
    // params(): prize_cut 10%: 100 to this month's prizes, 900 to the delegators (in reserve: nothing is live yet).
    assert_eq!(
        (a.prize_funded, a.delegator_funded, a.reserve),
        (100, 900, 900)
    );
    assert_eq!(
        (
            a.prize_funded,
            a.delegator_funded,
            a.reserve,
            a.reward_index
        ),
        (
            b.prize_funded,
            b.delegator_funded,
            b.reserve,
            b.reward_index
        )
    );
    assert_eq!(n.cash(HOUSE), 0, "all of it went to the board");
    assert_eq!(n.list.cash_moved(), (1_000, 0), "counted in, as a CashIn");
    // No board for that product: the cash stays the house's, still counted in.
    n.cash += 500;
    n.ok(
        HOUSE,
        Call::HouseRevenue {
            product: [8; 32],
            amount: 500,
        },
    );
    assert_eq!(n.cash(HOUSE), 500);
    assert_eq!(n.list.cash_moved(), (1_500, 0));
    assert!(n
        .try_as(
            HOUSE,
            Call::HouseRevenue {
                product: P,
                amount: 0
            }
        )
        .is_err());
}

/// On a USDC board as it is defined for a quarter (the 2027-Q1 RAMX board in USDC, Solana's Heads mold: prize cut 20%),
/// the house's revenue goes 20% to this month's prize pool and 80% to the delegators. (The 2027-Q1 boards themselves
/// are AMBA boards, where it stays the house's cash: `oracle_amba.rs`.)
#[test]
fn house_revenue_on_the_2027_q1_ramx_board_is_20_to_prizes_80_to_delegators() {
    use tensor_model::board::BoardDef;
    const HOUSE: u8 = 9;
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("boards/ramx.heads.2027-q1.json"),
    )
    .unwrap();
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["currency"] = "usdc".into();
    let def = BoardDef::parse(v.to_string().as_bytes()).unwrap();
    assert_eq!(def.params.prize_cut_bps, 2_000);
    let product = def.product_id();
    let seats: Vec<Id> = (50..55).map(key).collect();
    let list = OracleList::genesis(key(OPERATOR), &seats, []).unwrap();
    let mut n = Net {
        cash: 0,
        list,
        stake: Pointed::default(),
        now: T0,
        height: 1,
    };
    for call in def.setup() {
        n.ok(OPERATOR, call);
    }
    n.cash += 1_234_567;
    n.ok(
        HOUSE,
        Call::HouseRevenue {
            product,
            amount: 1_234_567,
        },
    );
    let b: Board = n.get(&keys::board(&product));
    // floor(1,234,567 x 20%) = 246,913 to the prizes, the rest 987,654 to the delegators (in reserve: none live yet).
    assert_eq!(
        (b.prize_funded, b.delegator_funded, b.reserve),
        (246_913, 987_654, 987_654)
    );
    assert_eq!(n.cash(HOUSE), 0);
}
