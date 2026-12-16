//! An AMBA board (`records::Currency::Amba`): its bonds, funding, rewards and
//! prizes are AMBA the staking list sent the oracle, and nobody needs USDC.
//!
//! Both lists run for real ([`Lists`]): AMBA goes to the oracle by
//! `DepositOracle` on the staking list, the oracle admits it on the sender's
//! next call, and it comes back by `WithdrawAmba` on the oracle list and
//! `CollectOracle` on the staking list. After every node the AMBA is all
//! there: the staking list's total stays the genesis's, and what the staking
//! list counts as sent to the oracle and not credited back is exactly what
//! the oracle holds plus what is on its way either side.
use tensor_model::lists::Lists;
use tensor_model::oracle::calls::{File, Reveal, Target};
use tensor_model::oracle::records::{
    Board, Claim, ClaimKind, ClaimStatus, Currency, HeadStatus, Item, Lta, Params, Ruling,
};
use tensor_model::oracle::{Call, OracleList};
use tensor_model::stake::{Event, Lock, LockMode, StakeList, Target as StakeTarget};
use tensor_model::{Backing, Id, OracleView, Res, Source};

const DAY: u64 = 86_400;
const T0: u64 = 1_800_000_000;
const P: [u8; 32] = [9; 32];

const OPERATOR: u8 = 1;
const PROPOSER: u8 = 2;
const FETCHER: u8 = 3;
const CHALLENGER: u8 = 4;
const FUNDER: u8 = 5;
const HOUSE: u8 = 9;
const EVERYONE: [u8; 5] = [PROPOSER, FETCHER, CHALLENGER, FUNDER, HOUSE];

fn key(b: u8) -> Id {
    Id([b; 32])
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

struct World {
    l: Lists,
    now: u64,
    genesis_amba: u64,
    /// USDC the chain moved into the oracle (a house's revenue): nobody else has any.
    cash: u64,
}

impl World {
    fn new(lock: Option<Lock>) -> Self {
        let stake = StakeList::genesis([
            (key(PROPOSER), 10_000),
            (key(FETCHER), 1_000),
            (key(CHALLENGER), 1_000),
            (key(FUNDER), 10_000),
        ])
        .unwrap()
        .with_lock(lock);
        let genesis_amba = stake.total().unwrap();
        let seats: Vec<Id> = (50..55).map(key).collect();
        // No cash at all: nobody brings USDC.
        let oracle = OracleList::genesis(key(OPERATOR), &seats, []).unwrap();
        let mut w = Self {
            l: Lists::genesis(stake, oracle, T0),
            now: T0,
            genesis_amba,
            cash: 0,
        };
        w.ok(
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
        assert!(
            w.call(
                PROPOSER,
                Call::SetBoardCurrency {
                    product: P,
                    currency: Currency::Amba
                }
            )
            .is_err(),
            "only the operator"
        );
        w.ok(
            OPERATOR,
            Call::SetBoardCurrency {
                product: P,
                currency: Currency::Amba,
            },
        );
        assert_eq!(w.oracle().currency(&P), Currency::Amba);
        for c in 0..3u8 {
            let sentence = w.seal(format!("sentence {c}").as_bytes());
            w.ok(
                OPERATOR,
                Call::SetComponent {
                    product: P,
                    index: c,
                    sentence,
                },
            );
        }
        w
    }

    fn stake_list(&self) -> &StakeList {
        self.l.stake_now()
    }

    fn oracle(&self) -> &OracleList {
        self.l.oracle_now()
    }

    fn board(&self) -> Board {
        self.oracle().board(&P).unwrap()
    }

    fn claim_of(&self, head: u32, seq: u32) -> Claim {
        self.oracle().claim(&P, head, seq).unwrap()
    }

    /// `who`'s AMBA in the oracle's ledger (admitted).
    fn in_oracle(&self, who: u8) -> u64 {
        self.oracle().amba(&key(who))
    }

    fn check(&self) {
        let (s, o) = (self.stake_list(), self.oracle());
        assert_eq!(
            s.total().unwrap(),
            self.genesis_amba,
            "no AMBA made or lost"
        );
        let held = o.total_amba().unwrap();
        let (sent, credited) = s.oracle_moved().unwrap();
        let mut on_the_way = 0;
        for who in EVERYONE.map(key) {
            on_the_way += s.oracle_sent(&who) - o.amba_admitted(&who);
            on_the_way += o.amba_returned(&who) - s.oracle_returned(&who);
        }
        assert_eq!(sent - credited, held + on_the_way, "the bridge balances");
        // Oracle cash is the chain's USDC only, untouched by AMBA.
        assert_eq!(o.total_cash().unwrap(), self.cash);
        assert_eq!(o.cash_moved(), (self.cash, 0));
        o.check_backing().unwrap();
    }

    fn stake(&mut self, who: u8, event: Event) -> Res<()> {
        let at = self.l.oracle_pos();
        let r = self
            .l
            .stake_node(&[(key(who), event)], at)
            .unwrap()
            .remove(0);
        self.check();
        r
    }

    fn stake_ok(&mut self, who: u8, event: Event) {
        self.stake(who, event).unwrap();
    }

    fn signed(&mut self, who: u8, cosigners: &[u8], call: Call) -> Res<()> {
        let signers = std::iter::once(who)
            .chain(cosigners.iter().copied())
            .map(key)
            .collect();
        let at = self.l.stake_pos();
        let r = self
            .l
            .oracle_node(self.now, &[(signers, call)], at)
            .unwrap()
            .remove(0);
        self.check();
        r
    }

    fn call(&mut self, who: u8, call: Call) -> Res<()> {
        self.signed(who, &[], call)
    }

    fn ok(&mut self, who: u8, call: Call) {
        self.call(who, call).unwrap();
    }

    /// The next oracle node, `secs` later, running what fell due.
    fn after(&mut self, secs: u64) {
        self.now += secs;
        self.ok(OPERATOR, Call::Poke);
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

    /// A head on component 0, posted on the proposer's staked AMBA and backed until Active.
    fn post(&mut self) -> (u32, Source) {
        let id = self.board().head_count;
        let spec = self.seal(format!("spec {id}").as_bytes());
        let source = Source {
            product: P,
            head: id,
            spec,
        };
        self.stake_ok(PROPOSER, Event::Stake { amount: 1_000 });
        self.stake_ok(
            PROPOSER,
            Event::Point {
                target: StakeTarget::Source(source),
                amount: 1_000,
            },
        );
        self.ok(
            PROPOSER,
            Call::PostHead {
                product: P,
                expected_head: id,
                component: 0,
                access_class: 0,
                amount: 1_000,
                spec,
                name: format!("head {id}"),
            },
        );
        assert_eq!(
            self.oracle().head(&P, id).unwrap().status,
            HeadStatus::Active
        );
        (id, source)
    }

    fn reveal(value: u64, source_ts: u64) -> Reveal {
        Reveal {
            value,
            source_ts,
            origin: [value as u8; 32],
            lta: Lta::default(),
            salt: [7; 32],
            evidence: Default::default(),
        }
    }

    fn commit(&mut self, head: u32, kind: ClaimKind, r: &Reveal) -> Res<u32> {
        let seq = self.oracle().head(&P, head).unwrap().claim_seq;
        let hash = tensor_model::oracle::calls::commitment(&P, head, seq, &key(FETCHER), r);
        self.call(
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
        Ok(seq)
    }

    /// A claim committed now and revealed in the next node.
    fn claim(&mut self, head: u32, kind: ClaimKind, r: &Reveal) -> Res<u32> {
        let seq = self.commit(head, kind, r)?;
        self.after(1);
        self.call(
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

/// The whole life of an AMBA board, with no USDC anywhere but the house's revenue: post a head on staked AMBA, bond a
/// fill in AMBA and get it back, fund the board in AMBA, the delegator's rewards and the fetcher's prize in AMBA, a
/// challenge won in AMBA and the losing bond held, then every account's AMBA back to the staking list.
#[test]
fn an_amba_board_runs_on_amba_alone() {
    let mut w = World::new(None);
    let (h, source) = w.post();

    // A bond needs AMBA in the oracle: none was sent.
    let fill = World::reveal(500, w.now);
    assert!(w.commit(h, ClaimKind::Fill, &fill).is_err());
    // Sent from the fetcher's AMBA (not staked); admitted on its next call.
    assert!(w
        .stake(FETCHER, Event::DepositOracle { amount: 1_001 })
        .is_err());
    w.stake_ok(FETCHER, Event::DepositOracle { amount: 100 });
    assert_eq!(w.stake_list().amba(&key(FETCHER)), 900);
    assert_eq!(
        w.oracle().amba_available(&key(FETCHER), w.stake_list()),
        100
    );
    let seq = w.claim(h, ClaimKind::Fill, &fill).unwrap();
    assert_eq!(
        w.in_oracle(FETCHER),
        90,
        "the bond is in the oracle's hands"
    );
    assert_eq!(w.oracle().amba_custody(), 10);
    w.after(100);
    let c = w.claim_of(h, seq);
    assert_eq!(
        (c.status, c.to_claimant, c.prize_points),
        (ClaimStatus::Stood, 10, 5)
    );
    assert_eq!(w.in_oracle(FETCHER), 100, "its bond back, in AMBA");
    assert_eq!(w.oracle().head(&P, h).unwrap().status, HeadStatus::Live);

    // Funding in AMBA: 10% to this month's prizes, 90% to the live delegation.
    w.stake_ok(FUNDER, Event::DepositOracle { amount: 1_000 });
    w.ok(
        FUNDER,
        Call::Fund {
            product: P,
            amount: 1_000,
        },
    );
    let b = w.board();
    assert_eq!(
        (b.prize_funded, b.delegator_funded, b.reserve),
        (100, 900, 0)
    );
    assert_eq!(w.in_oracle(FUNDER), 0);
    // The money has moved: the board's currency stays.
    assert!(w
        .call(
            OPERATOR,
            Call::SetBoardCurrency {
                product: P,
                currency: Currency::Usdc
            }
        )
        .is_err());

    // The house's revenue is USDC from the chain: counted in as oracle cash, one to one with the chain, and it funds
    // no AMBA board.
    w.cash += 500;
    w.ok(
        HOUSE,
        Call::HouseRevenue {
            product: P,
            amount: 500,
        },
    );
    assert_eq!(w.oracle().cash(&key(HOUSE)), 500);
    assert_eq!(w.board().delegator_funded, 900, "no AMBA pool credited");

    // The proposer's delegation earns the delegators' share, in AMBA.
    w.ok(
        PROPOSER,
        Call::ClaimRewards {
            product: P,
            head: h,
        },
    );
    assert_eq!(w.in_oracle(PROPOSER), 900);
    assert_eq!(w.board().delegator_paid, 900);

    // An update a day later, challenged and ruled against: the challenger takes its bond back and the fetcher's.
    w.stake_ok(CHALLENGER, Event::DepositOracle { amount: 10 });
    w.after(DAY);
    let upd = w
        .claim(h, ClaimKind::Update, &World::reveal(900, w.now - 10))
        .unwrap();
    w.ok(
        CHALLENGER,
        Call::ChallengeClaim {
            product: P,
            head: h,
            seq: upd,
            file: file(),
        },
    );
    assert_eq!(w.in_oracle(CHALLENGER), 0);
    w.signed(
        50,
        &[51, 52],
        Call::Rule {
            product: P,
            head: h,
            target: Target::Claim(upd),
            challenger: key(CHALLENGER),
            ruling: Ruling::Won,
            expected_epoch: 1,
        },
    )
    .unwrap();
    w.after(200);
    let c = w.claim_of(h, upd);
    assert_eq!(c.status, ClaimStatus::Fell);
    let won = c.challenges[0].paid_usdc;
    assert_eq!(w.in_oracle(CHALLENGER), won);
    assert!(won > 10, "its bond and a share of the fetcher's");
    assert_eq!(won + c.bonds_held, 20);
    assert_eq!(w.oracle().amba_held(), c.bonds_held);
    assert_eq!(w.board().cash_held, c.bonds_held);
    assert_eq!(w.in_oracle(FETCHER), 90);

    // The month over, the fill's prize: its points, in AMBA (the rest of the pool rolls over to a later month).
    w.after(31 * DAY);
    w.ok(
        FETCHER,
        Call::ClaimPrize {
            product: P,
            head: h,
            seq,
        },
    );
    assert_eq!(w.in_oracle(FETCHER), 95);
    assert_eq!(
        w.oracle().amba_custody(),
        95,
        "the prize money nobody earned"
    );

    // Everything back: out of the oracle, then credited by anyone on the staking list.
    for who in [FETCHER, PROPOSER, CHALLENGER] {
        let have = w.in_oracle(who);
        assert!(w
            .call(who, Call::WithdrawAmba { amount: have + 1 })
            .is_err());
        w.ok(who, Call::WithdrawAmba { amount: have });
        // Anyone may collect it for the account.
        w.stake_ok(FUNDER, Event::CollectOracle { account: key(who) });
        assert!(
            w.stake(FUNDER, Event::CollectOracle { account: key(who) })
                .is_err(),
            "once"
        );
    }
    let s = w.stake_list();
    assert_eq!(s.amba(&key(FETCHER)), 900 + 95);
    assert_eq!(s.amba(&key(PROPOSER)), 9_000 + 900);
    assert_eq!(s.amba(&key(CHALLENGER)), 990 + won);
    assert_eq!(s.amba(&key(FUNDER)), 9_000);
    // Left in the oracle: the forfeited bond (held) and the prize money nobody earned yet.
    assert_eq!(
        w.oracle().total_amba().unwrap(),
        w.oracle().amba_held() + w.oracle().amba_custody()
    );
    let _ = source;
}

/// Locked AMBA never leaves for the oracle; a staking list never credits more than it sent the oracle in all.
#[test]
fn deposits_and_collections_are_guarded() {
    let lock = Lock {
        mode: LockMode::BondAndVote,
        accounts: vec![key(FUNDER)],
    };
    let mut w = World::new(Some(lock));
    assert!(w.stake(FUNDER, Event::DepositOracle { amount: 1 }).is_err());
    assert!(w
        .stake(FETCHER, Event::DepositOracle { amount: 0 })
        .is_err());

    // An oracle that claims to have paid back more than it was sent is refused.
    struct Lying(u64);
    impl OracleView for Lying {
        fn backing(&self, _: &Id, _: &Source) -> Backing {
            Backing::default()
        }
        fn awarded(&self, _: &Id) -> u64 {
            0
        }
        fn amba_returned(&self, _: &Id) -> u64 {
            self.0
        }
    }
    let mut s = StakeList::genesis([(key(FETCHER), 100), (key(CHALLENGER), 100)]).unwrap();
    s.apply(
        &key(FETCHER),
        &Event::DepositOracle { amount: 40 },
        &Lying(0),
    )
    .unwrap();
    assert!(s
        .apply(
            &key(FETCHER),
            &Event::CollectOracle {
                account: key(CHALLENGER)
            },
            &Lying(41)
        )
        .is_err());
    s.apply(
        &key(FETCHER),
        &Event::CollectOracle {
            account: key(CHALLENGER),
        },
        &Lying(40),
    )
    .unwrap();
    assert_eq!(
        s.amba(&key(CHALLENGER)),
        140,
        "a winner may collect what another sent"
    );
    assert_eq!(s.total().unwrap(), 200);
}

/// The 2027-Q1 boards are AMBA boards; the house's revenue on them stays its cash, one to one with the chain.
#[test]
fn the_2027_q1_boards_are_amba_boards() {
    use tensor_model::board::BoardDef;
    for p in ["ramx", "nandx", "batx"] {
        let def = BoardDef::read(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("boards/{p}.heads.2027-q1.json")),
        )
        .unwrap();
        assert_eq!(def.currency, Currency::Amba);
        let product = def.product_id();
        let seats: Vec<Id> = (50..55).map(key).collect();
        let oracle = OracleList::genesis(key(OPERATOR), &seats, []).unwrap();
        let stake = StakeList::genesis([]).unwrap();
        let mut l = Lists::genesis(stake, oracle, T0);
        let setup: Vec<(Vec<Id>, Call)> = def
            .setup()
            .into_iter()
            .map(|c| (vec![key(OPERATOR)], c))
            .collect();
        for r in l.oracle_node(T0, &setup, 0).unwrap() {
            r.unwrap();
        }
        assert_eq!(l.oracle_now().currency(&product), Currency::Amba);
        let r = l
            .oracle_node(
                T0,
                &[(
                    vec![key(HOUSE)],
                    Call::HouseRevenue {
                        product,
                        amount: 1_234_567,
                    },
                )],
                0,
            )
            .unwrap();
        r[0].unwrap();
        let o = l.oracle_now();
        assert_eq!(o.cash(&key(HOUSE)), 1_234_567);
        assert_eq!(o.cash_moved(), (1_234_567, 0));
        let b = o.board(&product).unwrap();
        assert_eq!((b.prize_funded, b.delegator_funded), (0, 0));
    }
}

/// Users ask for the new calls in JSON; a locked board's market still lets AMBA out.
#[test]
fn users_may_move_their_amba() {
    use tensor_model::user::{allowed, Body};
    use tensor_model::user_json::request_from_json;
    assert!(allowed(&Body::Stake(Event::DepositOracle { amount: 1 })));
    assert!(allowed(&Body::Stake(Event::CollectOracle {
        account: key(1)
    })));
    assert!(allowed(&Body::Oracle(Call::WithdrawAmba { amount: 1 })));
    assert!(!allowed(&Body::Oracle(Call::SetBoardCurrency {
        product: P,
        currency: Currency::Amba
    })));
    let chain = "00".repeat(32);
    for (j, body) in [
        (
            serde_json::json!({"chain": chain, "market": 3, "account": 7, "stake": {"DepositOracle": {"amount": "5"}}}),
            Body::Stake(Event::DepositOracle { amount: 5 }),
        ),
        (
            serde_json::json!({"chain": chain, "market": 3, "account": 7, "call": {"WithdrawAmba": {"amount": 5}}}),
            Body::Oracle(Call::WithdrawAmba { amount: 5 }),
        ),
    ] {
        assert_eq!(request_from_json(&j).unwrap().body, body);
    }
    let r = request_from_json(&serde_json::json!({
        "chain": chain, "market": 3, "account": 7,
        "stake": {"CollectOracle": {"account": {"account": 7}}}
    }))
    .unwrap();
    assert!(matches!(r.body, Body::Stake(Event::CollectOracle { .. })));
}
