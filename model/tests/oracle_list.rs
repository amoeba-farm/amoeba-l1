//! What the oracle list changed from the old port, on the list alone with a
//! stand-in staking list: the council named in genesis and changed by three
//! of its seats, the operator, admission of pointed stake, held cash, Poke.
//! The rules themselves are the old port's tests (`oracle_*`); both lists
//! together are `lists.rs`.
use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use tensor_model::oracle::calls::{File, Reveal, Target};
use tensor_model::oracle::records::{ClaimKind, ClaimStatus, Item, Lta, Params, Ruling};
use tensor_model::oracle::{Call, Ctx, OracleList};
use tensor_model::{Error, Id, OracleView, Res, Source, StakeView};

const T0: u64 = 1_800_000_000;
const P: [u8; 32] = [9; 32];
const OP: u8 = 1;
const ALICE: u8 = 2;
const FETCHER: u8 = 3;
const CAROL: u8 = 4;
const EVE: u8 = 5;

fn id(n: u8) -> Id {
    Id([n; 32])
}

/// A stand-in staking list: what each owner pointed at each source.
#[derive(Default)]
struct Pointed(BTreeMap<(Id, Source), u64>);

impl StakeView for Pointed {
    fn pointed(&self, owner: &Id, source: &Source) -> u64 {
        self.0.get(&(*owner, *source)).copied().unwrap_or(0)
    }
}

struct Net {
    list: OracleList,
    stake: Pointed,
    cash: u64,
    now: u64,
    height: u64,
}

impl Net {
    fn new() -> Self {
        let seats: Vec<Id> = (50..55).map(id).collect();
        let cash = [ALICE, FETCHER, CAROL, EVE].map(|w| (id(w), 1_000));
        let list = OracleList::genesis(id(OP), &seats, cash).unwrap();
        Self {
            cash: list.total_cash().unwrap(),
            list,
            stake: Pointed::default(),
            now: T0,
            height: 1,
        }
    }

    fn signed(&mut self, signers: &[u8], call: Call) -> Res<()> {
        let ctx = Ctx {
            now: self.now,
            height: self.height,
            signer: id(signers[0]),
            signers: signers.iter().map(|w| id(*w)).collect(),
        };
        let before = self.list.clone();
        let r = self.list.apply(&ctx, &call, &self.stake);
        if r.is_err() {
            assert_eq!(self.list, before, "a rejected call changes nothing");
        }
        assert_eq!(self.list.total_cash().unwrap(), self.cash);
        self.list.check_backing().unwrap();
        r
    }

    fn ok(&mut self, signers: &[u8], call: Call) {
        self.signed(signers, call).unwrap();
    }

    fn after(&mut self, secs: u64) {
        self.now += secs;
        self.height += 1;
        self.list.tick(self.now, self.height).unwrap();
        assert_eq!(self.list.total_cash().unwrap(), self.cash);
    }

    fn seal(&mut self, text: String) -> [u8; 32] {
        let bytes = text.into_bytes();
        let hash = Sha256::digest(&bytes).into();
        self.ok(&[OP], Call::Seal { kind: 2, bytes });
        hash
    }

    fn board(&mut self) {
        self.ok(
            &[OP],
            Call::InitBoard {
                product: P,
                params: Params {
                    min_delegators: 1,
                    floor_post: 100,
                    alpha_bps: 0,
                    floor_activate: 100,
                    beta_bps: 0,
                    claim_bond: 10,
                    challenge_bond: 10,
                    challenge_window_secs: 100,
                    challenge_extension_secs: 10,
                    ..Params::default()
                },
                items: vec![Item {
                    bucket_id: [1; 32],
                    weight_bps: 10_000,
                    mix: [5_000, 3_000, 2_000],
                    basis: 1,
                }],
            },
        );
        for c in 0..3u8 {
            let sentence = self.seal(format!("sentence {c}"));
            self.ok(
                &[OP],
                Call::SetComponent {
                    product: P,
                    index: c,
                    sentence,
                },
            );
        }
    }

    /// Alice posts head 0 with 1,000, all of it pointed at it.
    fn head(&mut self) -> Source {
        let spec = self.seal("spec 0".into());
        let source = Source {
            product: P,
            head: 0,
            spec,
        };
        self.stake.0.insert((id(ALICE), source), 1_000);
        self.ok(
            &[ALICE],
            Call::PostHead {
                product: P,
                expected_head: 0,
                component: 0,
                access_class: 0,
                amount: 1_000,
                spec,
                name: "head 0".into(),
            },
        );
        source
    }
}

fn set_council(seats: std::ops::Range<u8>, expected_epoch: u64) -> Call {
    Call::SetCouncil {
        seats: seats.map(id).collect(),
        expected_epoch,
    }
}

/// Genesis names five distinct seats under epoch 1. A change of seats takes
/// three current seats under the current epoch, as a ruling does; the
/// operator has no say, and seats replaced have none either.
#[test]
fn the_council_is_named_in_genesis_and_changed_by_three_seats() {
    let four: Vec<Id> = (50..54).map(id).collect();
    assert!(OracleList::genesis(id(OP), &four, []).is_err());
    let twice: Vec<Id> = [50, 51, 52, 53, 53].map(id).to_vec();
    assert!(OracleList::genesis(id(OP), &twice, []).is_err());

    let mut n = Net::new();
    let config = n.list.config();
    assert_eq!((config.council_epoch, config.council.len()), (1, 5));
    let three_seats = Err(Error("a ruling takes three council seats"));
    assert_eq!(n.signed(&[OP], set_council(60..65, 1)), three_seats);
    assert_eq!(n.signed(&[50, 51], set_council(60..65, 1)), three_seats);
    assert_eq!(n.signed(&[50, 51, 60], set_council(60..65, 1)), three_seats);
    assert_eq!(n.signed(&[50, 51, 52], set_council(60..65, 2)), three_seats);
    // Three seats, but not a council.
    assert!(n.signed(&[50, 51, 52], set_council(60..64, 1)).is_err());
    n.ok(&[52, 50, 54], set_council(60..65, 1));
    let config = n.list.config();
    assert_eq!(config.council_epoch, 2);
    assert_eq!(config.council, (60..65).map(id).collect::<Vec<_>>());
    assert_eq!(n.signed(&[50, 51, 52], set_council(50..55, 2)), three_seats);
    n.ok(&[60, 61, 62], set_council(70..75, 2));
}

/// The calls the old port kept for the chain's admin are the genesis-named
/// operator's.
#[test]
fn setup_is_the_operators() {
    let mut n = Net::new();
    let init = Call::InitBoard {
        product: P,
        params: Params::default(),
        items: vec![Item {
            bucket_id: [1; 32],
            weight_bps: 10_000,
            mix: [5_000, 3_000, 2_000],
            basis: 1,
        }],
    };
    assert_eq!(
        n.signed(&[ALICE, OP], init.clone()),
        Err(Error("only the operator"))
    );
    n.ok(&[OP], init);
    for call in [
        Call::SetRulingDeadline {
            product: P,
            secs: 10,
        },
        Call::CreateQuarterPeriod {
            product: P,
            planned_listing_ts: T0,
            expiry_ts: 1_806_537_600,
        },
    ] {
        assert_eq!(
            n.signed(&[ALICE], call.clone()),
            Err(Error("only the operator"))
        );
        n.ok(&[OP], call);
    }
}

/// A post and a delegation admit at most what is pointed at the head's
/// source less what was admitted already; stake pointed under another
/// specification backs nothing.
#[test]
fn a_delegation_admits_only_pointed_stake() {
    let mut n = Net::new();
    n.board();
    let source = n.head();
    assert_eq!(n.list.backing(&id(ALICE), &source).admitted, 1_000);
    let delegate = |amount| Call::Delegate {
        product: P,
        head: 0,
        amount,
    };
    let short = Err(Error("not that much stake pointed at the head"));
    assert_eq!(n.signed(&[CAROL], delegate(1)), short);
    let other_spec = Source {
        spec: [3; 32],
        ..source
    };
    n.stake.0.insert((id(CAROL), other_spec), 500);
    assert_eq!(n.signed(&[CAROL], delegate(1)), short);
    n.stake.0.insert((id(CAROL), source), 300);
    assert_eq!(n.signed(&[CAROL], delegate(301)), short);
    n.ok(&[CAROL], delegate(200));
    n.ok(&[CAROL], delegate(100));
    assert_eq!(n.signed(&[CAROL], delegate(1)), short);
    assert_eq!(n.list.backing(&id(CAROL), &source).admitted, 300);
    assert_eq!(n.list.head(&P, 0).unwrap().delegation, 1_300);
}

/// A claim the council rules false: the winner takes its bond and the
/// claim's, the loser's bond is held, never paid to anyone, and the total
/// cash is what genesis set.
#[test]
fn a_fallen_claim_holds_the_losing_bond() {
    let mut n = Net::new();
    n.board();
    n.head();
    let r = Reveal {
        value: 500,
        source_ts: n.now,
        origin: [1; 32],
        lta: Lta::default(),
        salt: [7; 32],
        evidence: Default::default(),
    };
    let hash = tensor_model::oracle::calls::commitment(&P, 0, 0, &id(FETCHER), &r);
    n.ok(
        &[FETCHER],
        Call::Commit {
            product: P,
            head: 0,
            expected_seq: 0,
            kind: ClaimKind::Fill,
            commit_hash: hash,
            bond: 10,
        },
    );
    n.after(1);
    n.ok(
        &[FETCHER],
        Call::Reveal {
            product: P,
            head: 0,
            seq: 0,
            reveal: r,
        },
    );
    let file = File {
        bond: 10,
        reason: 0,
        alternative_value: 0,
        alternative_source_ts: 0,
        evidence: Default::default(),
        reason_hash: [1; 32],
    };
    let rule = |who: u8, ruling| Call::Rule {
        product: P,
        head: 0,
        target: Target::Claim(0),
        challenger: id(who),
        ruling,
        expected_epoch: 1,
    };
    for who in [CAROL, EVE] {
        n.ok(
            &[who],
            Call::ChallengeClaim {
                product: P,
                head: 0,
                seq: 0,
                file: file.clone(),
            },
        );
    }
    n.ok(&[50, 51, 52], rule(CAROL, Ruling::Won));
    n.ok(&[50, 51, 52], rule(EVE, Ruling::Lost));
    n.after(100);
    let claim = n.list.claim(&P, 0, 0).unwrap();
    assert_eq!(claim.status, ClaimStatus::Fell);
    // Carol: her 10 back and the claim's 10. Eve's 10 is held. The fetcher
    // lost its 10.
    assert_eq!(
        (n.list.cash(&id(CAROL)), n.list.cash(&id(EVE))),
        (1_010, 990)
    );
    assert_eq!(n.list.cash(&id(FETCHER)), 990);
    assert_eq!((n.list.cash_held(), claim.bonds_held), (10, 10));
    assert_eq!(n.list.board(&P).unwrap().cash_held, 10);
    assert_eq!(n.list.cash_custody(), 0);
}

/// Poke changes nothing at all.
#[test]
fn poke_does_nothing() {
    let mut n = Net::new();
    n.board();
    let before = n.list.clone();
    n.ok(&[EVE], Call::Poke);
    assert_eq!(n.list, before);
}
