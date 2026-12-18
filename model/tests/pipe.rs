//! The oracle beside the Core B term pipeline (`tensor/release/docs/oracle.md`):
//! submissions -> batches -> notes in the committed market stream -> accepted
//! at the quorum weight -> both lists applied -> the market closes and settles
//! through the sink's imports -> payouts checked on the processor.
//!
//! The card is replaced by two stand-ins: the leader that cuts committed ranges
//! (a list of requests, serialized as the pipeline's kept bodies and decoded
//! again at every validator) and `pipe::CardModel` (the sink's admission:
//! trades on the funded ledger, imports against the validator's own ring).
use std::collections::BTreeMap;

use tensor_model::collateral::{
    self, Market, Variant as LedgerVariant, MARKET_CLOSED, NOT_FOUND, NOT_OWNER,
};
use tensor_model::feed::{self, Config, MarketTerms, Scenario};
use tensor_model::order::{sha256, ticks_of_log, Digest32, Submission};
use tensor_model::pipe::{self, CardModel, NoteKey, Pipe, PipeGenesis, Variant};
use tensor_model::service::{Log, Row, Service};
use tensor_model::settle::{Terms, OP_CLOSE, OP_SETTLE};

const CHAIN: [u8; 32] = [0x42; 32];
/// Committee weights of the pipeline's fixture (quorum 7).
const WEIGHTS: [u64; 4] = [1, 2, 3, 4];
const TRADERS: u32 = 8;
/// Note accounts 8..12 (genesis roots with no collateral).
const NOTE_BASE: u32 = 8;
const ACCOUNTS: usize = 16;
/// Records per committed market range in the stand-in (the pipeline's are 8,192).
const WIDTH: usize = 24;

fn log(scenario: Scenario) -> Log {
    let roots = (0..4).map(feed::stand_in_root).collect();
    let mut cfg = Config::new(7, scenario, roots);
    cfg.terms = MarketTerms::Collateral;
    feed::test_log(&cfg).unwrap()
}

fn terms(log: &Log) -> Terms {
    let m = log.genesis.markets[0];
    Terms {
        product: m.product,
        expiry: m.expiry,
        value_decimals: 6,
        lo_value: m.lo_value,
        value_per_tick: m.value_per_tick,
        k: m.k,
    }
}

fn genesis(log: &Log, import_weight: u64) -> PipeGenesis {
    PipeGenesis {
        chain: CHAIN,
        market: log.genesis.markets[0].market,
        notes: (0..4)
            .map(|i| NoteKey {
                account: NOTE_BASE + i as u32,
                session: 1000 + i as u64,
                weight: WEIGHTS[i],
                public: note_key(i).verifying_key().to_bytes(),
            })
            .collect(),
        quorum: 7,
        import_weight,
        tolerance_ms: 5_000,
    }
}

/// A stand-in signature (the model checks none; the card verifies them).
/// Validator i's note session key (TEST: from a public seed).
fn note_key(i: usize) -> ed25519_dalek::SigningKey {
    ed25519_dalek::SigningKey::from_bytes(&sha256(
        format!("oracle-pipe test note key {i}").as_bytes(),
    ))
}

/// Signs as validator i's note session.
fn signer(i: usize) -> impl FnMut(&[u8]) -> [u8; 64] {
    use ed25519_dalek::Signer;
    let key = note_key(i);
    move |m: &[u8]| key.sign(m).to_bytes()
}

/// A wrong signature (64 bytes that are not one).
fn fake_sign(m: &[u8]) -> [u8; 64] {
    let d = sha256(m);
    let mut s = [0u8; 64];
    s[..32].copy_from_slice(&d);
    s[32..].copy_from_slice(&d);
    s
}

#[derive(Clone, Copy, Debug, Default)]
struct Faults {
    /// Batch bytes reach no other service until this round.
    withhold_until: usize,
    /// The submitter puts this much on every settle import's value.
    import_value_delta: u64,
}

struct Rig {
    log: Log,
    terms: Terms,
    pipes: Vec<Pipe>,
    cards: Vec<CardModel>,
    /// What each service holds of batch bytes (the host-to-host channel).
    net: Vec<BTreeMap<Digest32, Vec<u8>>>,
    /// Batches the leader formed, oldest first.
    formed: Vec<Digest32>,
    pending: Vec<Vec<u8>>,
    /// The committed range bodies, in order (what the pipeline archives).
    bodies: Vec<Vec<u8>>,
    position: u64,
    rounds: usize,
    faults: Faults,
    /// The leader answers no fetch of a withheld batch either.
    withholding: bool,
    seed: u64,
    trader_nonce: u64,
}

impl Rig {
    fn new(scenario: Scenario, import_weight: u64) -> Self {
        let log = log(scenario);
        let terms = terms(&log);
        let g = genesis(&log, import_weight);
        let pipes = (0..4)
            .map(|v| Pipe::new(g.clone(), v, &log.genesis).unwrap())
            .collect();
        let mut ledger = Market::new(terms, ACCOUNTS, 4096);
        for a in 0..TRADERS as usize {
            ledger.genesis(a, 50_000_000_000);
        }
        let cards = (0..4)
            .map(|_| CardModel::new(ledger.clone(), g.market))
            .collect();
        Self {
            log,
            terms,
            pipes,
            cards,
            net: vec![BTreeMap::new(); 4],
            formed: Vec::new(),
            pending: Vec::new(),
            bodies: Vec::new(),
            position: 0,
            rounds: 0,
            faults: Faults::default(),
            withholding: false,
            seed: 11,
            trader_nonce: 0,
        }
    }

    fn rand(&mut self) -> u64 {
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.seed >> 33
    }

    /// Market traffic: crossing limits between the traders, so positions exist.
    fn trades(&mut self, n: usize) {
        let market = self.pipes[0].g.market;
        for _ in 0..n {
            let account = (self.rand() % u64::from(TRADERS)) as u32;
            let side = (self.rand() % 2) as u8;
            let price = 300 + (self.rand() % 400) as u32;
            let qty = 1 + (self.rand() % 20) as u32;
            self.trader_nonce += 1;
            let body = pipe::trade_body(1, side, market, account, price, qty, self.trader_nonce, 0);
            let r = pipe::request(
                &CHAIN,
                pipe::KIND_TRADE,
                market,
                account,
                self.trader_nonce,
                1,
                &body,
                &[7; 64],
            );
            self.pending.push(r);
        }
    }

    /// The stand-in leader commits one range of `requests` (kept body bytes);
    /// every validator decodes it, its card executes it (ring as its service
    /// posted it), its service reads it and applies what is accepted.
    fn commit(&mut self, requests: Vec<Vec<u8>>) {
        if requests.is_empty() {
            return;
        }
        let body = pipe::kept_body(&requests);
        self.bodies.push(body.clone());
        let decoded = pipe::requests_of(&body).unwrap();
        let first = self.position;
        self.position += decoded.len() as u64;
        let keys = self.pipes[0].g.notes.clone();
        for v in 0..4 {
            self.cards[v].ring = self.pipes[v].ring.clone();
            for (i, r) in decoded.iter().enumerate() {
                let pos = first + i as u64 + 1;
                self.cards[v].execute(pos, r, &keys);
                self.pipes[v].committed(pos, r);
            }
            let net = &self.net;
            let withholding = self.withholding;
            let mut fetch = |d: &Digest32, holders: &[usize]| -> Option<Vec<u8>> {
                holders
                    .iter()
                    .filter(|&&h| !(withholding && h == 0))
                    .find_map(|&h| net[h].get(d).cloned())
            };
            self.pipes[v].apply_ready(&mut fetch);
        }
        for v in 0..4 {
            for d in self.pipes[v].orderer.store_digests() {
                if let Some(b) = self.pipes[v].orderer.store.get(&d) {
                    self.net[v].insert(d, b);
                }
            }
        }
    }

    fn deliver(&mut self, clock: u64, subs: &[Submission], tick: usize) {
        for (v, p) in self.pipes.iter_mut().enumerate() {
            let mut order: Vec<&Submission> = subs.iter().collect();
            order.rotate_left((tick + v) % subs.len().max(1));
            if v % 2 == 1 {
                order.reverse();
            }
            for x in order {
                p.orderer.submit(clock, x.clone());
            }
        }
    }

    /// One round at host clock `clock`: the leader forms the next batch when
    /// its previous one is accepted, the bytes travel (unless withheld), each
    /// service notes what it may, some market traffic, one committed range,
    /// then the imports due, each in a range of its own.
    fn round(&mut self, clock: u64) {
        let r = self.rounds;
        self.rounds += 1;
        let leader = 0;
        let waiting = self
            .formed
            .last()
            .is_some_and(|d| !self.pipes[leader].accepted.iter().any(|(_, a)| a == d));
        if !waiting {
            if let Some((_, bytes)) = self.pipes[leader].orderer.form() {
                let d = sha256(&bytes);
                self.formed.push(d);
                self.net[leader].insert(d, bytes);
            }
        }
        self.withholding = r < self.faults.withhold_until;
        if !self.withholding {
            for d in &self.formed {
                if let Some(b) = self.net[leader].get(d).cloned() {
                    for v in 1..4 {
                        self.pipes[v].orderer.receive(&b);
                        self.net[v].insert(*d, b.clone());
                    }
                }
            }
        }
        for v in 0..4 {
            for d in self.formed.clone() {
                if let Some(notes) = self.pipes[v].note(&d, clock, &mut signer(v)) {
                    self.pending.extend(notes);
                }
            }
        }
        self.trades(6);
        while !self.pending.is_empty() {
            let take = self.pending.len().min(WIDTH);
            let range: Vec<Vec<u8>> = self.pending.drain(..take).collect();
            self.commit(range);
        }
        for mut row in self.pipes[leader].imports_due() {
            if row.op == OP_SETTLE {
                row.value += self.faults.import_value_delta;
            }
            let req = pipe::import_request(&CHAIN, &row);
            self.commit(vec![req]); // an import ends its range: a range of its own
            if self.faults.import_value_delta != 0 && row.op == OP_SETTLE {
                break;
            }
        }
    }

    fn run(&mut self) {
        let ticks = ticks_of_log(&self.log);
        let mut clock = 0;
        for (i, (c, subs)) in ticks.iter().enumerate() {
            clock = *c;
            self.deliver(clock, subs, i);
            if i % 5 == 4 {
                self.round(clock);
            }
        }
        for _ in 0..400 {
            let done = self.pipes.iter().all(|p| p.orderer.pending() == 0)
                && self.pipes[0].imports.iter().any(|(_, r)| r.op == OP_SETTLE);
            if done {
                break;
            }
            self.round(clock);
        }
    }
}

trait StoreDigests {
    fn store_digests(&self) -> Vec<Digest32>;
}

impl StoreDigests for tensor_model::order::Orderer {
    fn store_digests(&self) -> Vec<Digest32> {
        self.certified.iter().map(|r| r.digest).collect()
    }
}

fn reference_rows(log: &Log) -> Vec<Row> {
    Service::run(log).unwrap().rows
}

/// The whole path, both scenarios: four services agree with the reference
/// service on every row; the close and the settle enter the stream as
/// imports and every card applies them; no card refuses anything; every note
/// is a market rejection; every card's payouts pass the processor's check.
#[test]
fn submissions_to_payouts_on_the_committed_stream() {
    for scenario in [Scenario::Oracle, Scenario::Fallback] {
        let mut rig = Rig::new(scenario, 10);
        rig.run();
        // The market stream goes on after the settlement: its trades are
        // MARKET_CLOSED rejections and change no row.
        let settled_at = rig.position;
        let last_clock = ticks_of_log(&rig.log).last().unwrap().0;
        rig.round(last_clock);
        rig.round(last_clock);
        assert!(rig.position > settled_at);
        let want = reference_rows(&rig.log);
        let f = rig.pipes[0].fingerprint();
        for p in &rig.pipes {
            assert_eq!(p.fingerprint(), f, "the services differ");
            assert_eq!(
                p.orderer.service.rows, want,
                "rows differ from the reference service"
            );
            assert!(p.skipped.is_empty());
        }
        let close = *want.iter().find(|r| r.op == OP_CLOSE).unwrap();
        let settle = *want.iter().find(|r| r.op == OP_SETTLE).unwrap();
        let imports: Vec<Row> = rig.pipes[0].imports.iter().map(|(_, r)| *r).collect();
        assert_eq!(
            imports,
            vec![close, settle],
            "one close then one settle, as derived"
        );
        assert!(rig
            .pipes
            .iter()
            .all(|p| p.agrees(&close) && p.agrees(&settle)));
        assert!(
            rig.pipes[0].accepted.len() >= 3,
            "several batches: {}",
            rig.pipes[0].accepted.len()
        );
        for (v, c) in rig.cards.iter().enumerate() {
            assert!(c.refused.is_empty(), "card {v} refused {:?}", c.refused);
            assert!(!c.note_reasons.is_empty());
            assert!(
                c.note_reasons
                    .iter()
                    .all(|&r| r == NOT_FOUND || r == NOT_OWNER || r == MARKET_CLOSED),
                "a note did something on card {v}: {:?}",
                c.note_reasons
            );
            assert_eq!(c.before_import.len(), 2);
            let (row, before) = &c.before_import[1];
            assert_eq!(row.op, OP_SETTLE);
            assert!(
                before.iter().any(|a| a.net_lots != 0),
                "positions exist at the close"
            );
            pipe::check_settlement(before, &c.market.accounts, &rig.terms, row.value).unwrap();
            assert!(matches!(c.market.phase, collateral::Phase::Final(_)));
            assert_eq!(c.market.accounts, rig.cards[0].market.accounts);
        }
        // The committed stream, as the pipeline archives it, read back cold by a
        // fresh service: the same acceptance and the same rows.
        let stream = pipe::stream(&rig.bodies).unwrap();
        let mut cold = Pipe::new(rig.pipes[0].g.clone(), 2, &rig.log.genesis).unwrap();
        for (pos, r) in &stream {
            cold.committed(*pos, r);
        }
        let net = rig.net.clone();
        let mut fetch =
            |d: &Digest32, holders: &[usize]| holders.iter().find_map(|&h| net[h].get(d).cloned());
        cold.apply_ready(&mut fetch);
        assert_eq!(cold.fingerprint(), f);
        assert_eq!(cold.orderer.service.rows, want);
        eprintln!(
            "{scenario:?}: {} ranges, {} positions, {} batches accepted, close (oracle position {}) at stream position {}, settle (oracle position {}) at {} (value {}, source {})",
            rig.bodies.len(),
            rig.position,
            rig.pipes[0].accepted.len(),
            close.n,
            rig.pipes[0].imports[0].0,
            settle.n,
            rig.pipes[0].imports[1].0,
            settle.value,
            settle.source
        );
    }
}

/// Availability: bytes withheld by the leader. Nothing is accepted without the
/// quorum's notes (each note says "I hold it"), the market stream goes on, and
/// once the bytes travel the result is the reference's.
#[test]
fn withheld_bytes_are_never_accepted_and_the_market_goes_on() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    rig.faults.withhold_until = 30;
    let ticks = ticks_of_log(&rig.log);
    let mut clock = 0;
    for (i, (c, subs)) in ticks.iter().enumerate().take(150) {
        clock = *c;
        rig.deliver(clock, subs, i);
        if i % 5 == 4 {
            rig.round(clock);
        }
    }
    assert!(rig.rounds >= 30);
    // During the withholding only the leader (weight 1) noted: nothing accepted.
    assert!(
        rig.pipes[0].accepted.is_empty(),
        "accepted without the quorum holding the bytes"
    );
    assert!(
        rig.position >= 30 * 6,
        "the market stream went on: {}",
        rig.position
    );
    for (i, (c, subs)) in ticks.iter().enumerate().skip(150) {
        clock = *c;
        rig.deliver(clock, subs, i);
        if i % 5 == 4 {
            rig.round(clock);
        }
    }
    for _ in 0..400 {
        if rig.pipes.iter().all(|p| p.orderer.pending() == 0)
            && rig.pipes[0].imports.iter().any(|(_, r)| r.op == OP_SETTLE)
        {
            break;
        }
        rig.round(clock);
    }
    let want = reference_rows(&rig.log);
    for p in &rig.pipes {
        assert_eq!(p.orderer.service.rows, want);
    }
    assert!(rig.cards.iter().all(|c| c.refused.is_empty()));
}

/// A batch stamped beyond an honest service's clock plus the tolerance is not
/// noted by it (the leader-stamped time cannot close a market early).
#[test]
fn a_batch_stamped_in_the_future_is_not_noted() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    let ticks = ticks_of_log(&rig.log);
    let (clock, subs) = ticks
        .iter()
        .find(|(_, s)| matches!(s[0], Submission::Oracle { .. }))
        .unwrap();
    rig.deliver(*clock, subs, 0);
    let (_, bytes) = rig.pipes[0].orderer.form().unwrap();
    let d = sha256(&bytes);
    rig.pipes[1].orderer.receive(&bytes);
    let early = clock - 10_000; // the honest service's clock: 10 s behind the stamp
    assert!(rig.pipes[1].note(&d, early, &mut signer(1)).is_none());
    assert!(rig.pipes[1]
        .note(&d, clock - 1_000, &mut signer(1))
        .is_some());
    let mut lax = rig.pipes[2].clone();
    lax.variant = Variant::IgnoreTime;
    lax.orderer.receive(&bytes);
    assert!(
        lax.note(&d, early, &mut signer(2)).is_some(),
        "the broken variant notes it"
    );
}

/// Broken variant 1: a service that applies accepted batches out of order
/// (a reordered submission). Its lists diverge, it cannot post the close and
/// settle rows, and its card refuses the committed imports. Run with the
/// import weight at the quorum so the imports still go in.
#[test]
fn broken_reordered_batches_are_caught() {
    let mut rig = Rig::new(Scenario::Oracle, 7);
    rig.pipes[2].variant = Variant::ReorderAccepted;
    rig.run();
    let honest = rig.pipes[0].fingerprint();
    assert_ne!(
        rig.pipes[2].fingerprint(),
        honest,
        "not caught by the fingerprint"
    );
    assert!(!rig.pipes[2].skipped.is_empty());
    assert!(
        rig.cards[2]
            .refused
            .iter()
            .any(|(_, why)| why.contains("import")),
        "card 2 applied an import it never checked"
    );
    for v in [0, 1, 3] {
        assert!(rig.cards[v].refused.is_empty());
    }
}

/// Broken variant 2: the submitter puts a wrong settled value in the settle
/// import. Every card's ring holds the value its own service derived, so every
/// card refuses it (in the pipeline: a refusal, error 95 at the leader).
#[test]
fn broken_wrong_settled_value_is_caught() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    rig.faults.import_value_delta = 1;
    rig.run();
    for (v, c) in rig.cards.iter().enumerate() {
        assert!(
            c.refused
                .iter()
                .any(|(_, why)| why.contains("another ring row")),
            "card {v} applied a wrong settled value"
        );
        assert!(!matches!(c.market.phase, collateral::Phase::Final(_)));
    }
    let (_, wrong) = *rig.pipes[0]
        .imports
        .iter()
        .find(|(_, r)| r.op == OP_SETTLE)
        .unwrap();
    assert!(!rig.pipes[0].agrees(&wrong));
}

/// Broken variant 3: a card whose payout pass does not conserve cash (the
/// ledger's `SettleOverpays`: a loser keeps its whole collateral). The
/// processor's check of that validator's settlement fails; the others pass.
#[test]
fn broken_payout_that_does_not_conserve_cash_is_caught() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    rig.cards[1].market.variant = LedgerVariant::SettleOverpays;
    rig.run();
    for (v, c) in rig.cards.iter().enumerate() {
        let (row, before) = &c.before_import[1];
        let r = pipe::check_settlement(before, &c.market.accounts, &rig.terms, row.value);
        if v == 1 {
            assert!(r.is_err(), "the overpaying card passed");
        } else {
            r.unwrap();
        }
    }
}

/// Broken variant 4: a service that accepts a batch at its first note. With
/// the bytes withheld it accepts what the quorum never held: its acceptance
/// order differs from the honest services' and it waits on bytes nobody gives.
#[test]
fn broken_acceptance_below_quorum_is_caught() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    rig.pipes[3].variant = Variant::AcceptOnFirstNote;
    rig.faults.withhold_until = 30;
    rig.run();
    assert_ne!(
        rig.pipes[3].fingerprint(),
        rig.pipes[0].fingerprint(),
        "not caught"
    );
    assert_ne!(rig.pipes[3].accepted[0].0, rig.pipes[0].accepted[0].0);
}

/// The pipeline's formats: the kept body equals `core_b_funded_body.kept_body`
/// byte for byte (golden made with the pinned driver's Python), and the import
/// request has `settle::import_request`'s layout.
#[test]
fn formats_match_the_pipeline() {
    let golden = "0200000002000000180000001f0000000000000001000000030000000102030a00000000010203040506070809";
    let body = pipe::kept_body(&[vec![1, 2, 3], (0..10).collect()]);
    let hex: String = body.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, golden);
    assert_eq!(
        pipe::requests_of(&body).unwrap(),
        vec![vec![1, 2, 3], (0..10).collect::<Vec<u8>>()]
    );
    let mut cut = body.clone();
    cut[8] = 0x19; // an offset off by one
    assert!(pipe::requests_of(&cut).is_err());

    let row = Row {
        market: 7,
        op: OP_SETTLE,
        source: 1,
        n: 191,
        value: 954_349,
        account: 0,
        ..Default::default()
    };
    let r = pipe::import_request(&CHAIN, &row);
    assert_eq!(r.len(), pipe::IMPORT_BYTES);
    assert_eq!(&r[..21], b"amoeba/tensor/auth/v1");
    assert_eq!(u32::from_le_bytes(r[64..68].try_into().unwrap()), 7); // kind IMPORT
    assert_eq!(u32::from_le_bytes(r[96..100].try_into().unwrap()), 64);
    assert_eq!(r[104 + 1], OP_SETTLE);
    assert_eq!(r[104 + 2], 1);
    assert_eq!(u64::from_le_bytes(r[136..144].try_into().unwrap()), 191);
    assert_eq!(u64::from_le_bytes(r[144..152].try_into().unwrap()), 954_349);
    assert_eq!(&r[168..170], &[0, 0]);
    assert_eq!(pipe::import_row(&r), Some(row));
    let close = Row {
        market: 7,
        op: OP_CLOSE,
        source: 0,
        n: 5,
        value: 0,
        account: 0,
        ..Default::default()
    };
    assert_eq!(
        pipe::import_row(&pipe::import_request(&CHAIN, &close)),
        Some(close)
    );

    let key = NoteKey {
        account: 9,
        session: 3,
        weight: 2,
        public: note_key(1).verifying_key().to_bytes(),
    };
    let d: Digest32 = sha256(b"a batch");
    let notes = pipe::notes(&CHAIN, 7, &key, 40, &d, &mut signer(1));
    assert!(notes.iter().all(|n| pipe::note_signed(&key, n)));
    assert!(!pipe::note_signed(
        &key,
        &pipe::notes(&CHAIN, 7, &key, 40, &d, &mut fake_sign)[0]
    ));
    assert!(!pipe::note_signed(
        &key,
        &pipe::notes(&CHAIN, 7, &key, 40, &d, &mut signer(2))[0]
    ));
    assert_eq!(notes.len(), 4);
    let mut back = [0u8; 32];
    for (i, n) in notes.iter().enumerate() {
        assert_eq!(n.len(), pipe::TRADE_BYTES);
        let h = pipe::parse(n).unwrap();
        assert_eq!(
            (h.kind, h.account, h.session, h.nonce),
            (3, 9, 3, 40 + i as u64)
        );
        let (piece, bytes) = pipe::note_piece(&h).unwrap();
        assert_eq!(piece, i);
        back[8 * i..8 * i + 8].copy_from_slice(&bytes);
    }
    assert_eq!(back, d);
}

/// The scanner binary reads the committed bodies from files, as a run's
/// archive holds them, and finds the same accepted batches and imports.
#[test]
fn the_scanner_reads_an_archive() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    rig.run();
    let dir = std::env::temp_dir().join(format!("oracle-pipe-scan-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("log"), rig.log.to_bytes()).unwrap();
    // Where the built scanner is: Cargo names it at run time or at compile time depending on
    // its version and on whether a separate build directory is in use (scripts/shared-cargo.sh),
    // and `cargo clippy --all-targets` names it at neither; so try each place it can be.
    let name = "tensor-oracle-pipe-scan";
    let mut places: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("CARGO_BIN_EXE_tensor-oracle-pipe-scan") {
        places.push(p.into());
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_tensor-oracle-pipe-scan") {
        places.push(p.into());
    }
    if let Some(t) = std::env::var_os("CARGO_TARGET_DIR") {
        places.push(std::path::PathBuf::from(t).join("debug").join(name));
    }
    if let Some(d) = std::env::current_exe()
        .unwrap()
        .parent()
        .and_then(|d| d.parent())
    {
        places.push(d.join(name));
    }
    let scanner = places
        .iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("the scanner binary is in none of {places:?}"));
    let mut cmd = std::process::Command::new(scanner);
    let chain: String = CHAIN.iter().map(|b| format!("{b:02x}")).collect();
    cmd.args([
        "--log",
        dir.join("log").to_str().unwrap(),
        "--chain",
        &chain,
    ]);
    cmd.args([
        "--market",
        &rig.pipes[0].g.market.to_string(),
        "--quorum",
        "7",
    ]);
    for k in &rig.pipes[0].g.notes {
        let public: String = k.public.iter().map(|b| format!("{b:02x}")).collect();
        cmd.args([
            "--note",
            &format!("{}:{}:{}:{public}", k.account, k.session, k.weight),
        ]);
    }
    for (i, b) in rig.bodies.iter().enumerate() {
        let f = dir.join(format!("body-{i:04}"));
        std::fs::write(&f, b).unwrap();
        cmd.arg(f);
    }
    let out = String::from_utf8(cmd.output().unwrap().stdout).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let last = out.lines().last().unwrap();
    let want = format!(
        "{{\"bodies\":{},\"positions\":{},\"accepted\":{},\"imports\":2}}",
        rig.bodies.len(),
        rig.position,
        rig.pipes[0].accepted.len()
    );
    assert_eq!(last, want);
    let first: String = rig.pipes[0].accepted[0]
        .1
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert!(out.lines().next().unwrap().contains(&first));
}

/// What the card did with the tail of the one-card corpus (docs section 9.3, measured on both
/// images): the model now answers the same. After the close: limits, cancels, a note and a
/// deposit are MARKET_CLOSED (14), a withdraw is taken; after the settle the same. With no ring
/// row, the import is refused (no position, nothing changed) and the market stays open.
#[test]
fn the_card_model_answers_the_tail_as_the_card_did() {
    let terms = Terms {
        product: [0; 32],
        expiry: 0,
        value_decimals: 6,
        lo_value: 700_000,
        value_per_tick: 1_000,
        k: 2_000,
    };
    let mut ledger = Market::new(terms, ACCOUNTS, 4096);
    for a in 0..8 {
        ledger.genesis(a, 10_000_000_000_000);
    }
    let key = NoteKey {
        account: 9,
        session: 0,
        weight: 1,
        public: note_key(0).verifying_key().to_bytes(),
    };
    let close = Row {
        market: 7,
        op: OP_CLOSE,
        source: 0,
        n: 190,
        value: 0,
        account: 0,
        ..Default::default()
    };
    let settle = Row {
        market: 7,
        op: OP_SETTLE,
        source: 0,
        n: 191,
        value: 954_349,
        account: 0,
        ..Default::default()
    };
    let limit = |a: u32, side: u8, price: u32, qty: u32| {
        pipe::request(
            &CHAIN,
            pipe::KIND_TRADE,
            7,
            a,
            1,
            0,
            &pipe::trade_body(1, side, 7, a, price, qty, 1, 0),
            &[0; 64],
        )
    };
    let cash = |a: u32, op: u8, amount: u64| {
        let mut b = [0u8; 64];
        b[1] = op;
        b[4..8].copy_from_slice(&7u32.to_le_bytes());
        b[8..12].copy_from_slice(&a.to_le_bytes());
        b[40..48].copy_from_slice(&amount.to_le_bytes());
        pipe::request(&CHAIN, pipe::KIND_CASH, 7, a, 1, 0, &b, &[0; 2])
    };
    let note = pipe::notes(&CHAIN, 7, &key, 0, &[5; 32], &mut signer(0)).remove(0);
    let trading = [
        limit(0, 0, 500, 3),
        limit(4, 1, 500, 3),
        note.clone(),
        cash(2, 9, 1000),
        cash(3, 8, 1000),
    ];

    // The ring holds both rows.
    let mut card = CardModel::new(ledger.clone(), 7);
    card.ring = vec![close, settle];
    card.execute(1, &pipe::import_request(&CHAIN, &close), &[key]);
    for (i, r) in trading.iter().enumerate() {
        card.execute(2 + i as u64, r, &[key]);
    }
    let reasons: Vec<u8> = card.outcomes.iter().map(|o| o.2).collect();
    assert_eq!(
        reasons,
        vec![
            MARKET_CLOSED,
            MARKET_CLOSED,
            MARKET_CLOSED,
            0,
            MARKET_CLOSED
        ]
    );
    card.execute(7, &pipe::import_request(&CHAIN, &settle), &[key]);
    card.execute(8, &limit(1, 0, 400, 2), &[key]);
    card.execute(9, &cash(7, 9, 1000), &[key]);
    let reasons: Vec<u8> = card.outcomes[5..].iter().map(|o| o.2).collect();
    assert_eq!(reasons, vec![MARKET_CLOSED, 0]);
    assert!(card.refused.is_empty() && matches!(card.market.phase, collateral::Phase::Final(_)));
    assert_eq!(card.market.executed, 9);

    // No ring row: the import is refused, takes no position, changes nothing; the market stays open.
    let mut card = CardModel::new(ledger, 7);
    let before = card.market.clone();
    card.execute(1, &pipe::import_request(&CHAIN, &close), &[key]);
    assert_eq!(card.refused.len(), 1);
    assert_eq!(card.market, before);
    card.execute(1, &trading[0], &[key]);
    card.execute(2, &trading[1], &[key]);
    assert_eq!(
        card.outcomes.iter().map(|o| o.2).collect::<Vec<_>>(),
        vec![0, 0]
    );
    assert_eq!(card.market.executed, 2);
    assert_eq!(card.market.phase, collateral::Phase::Open);
}

/// Broken variant 5: notes with the right accounts, sessions and digests but a forged signature (the
/// processor reads the archive: it must not count a note only because the card would have refused it).
/// A service that checks signatures counts none of them: nothing is accepted, the forgeries are counted.
#[test]
fn broken_forged_notes_are_not_counted() {
    let mut rig = Rig::new(Scenario::Oracle, 10);
    let d: Digest32 = sha256(b"a batch nobody holds");
    let keys = rig.pipes[0].g.notes.clone();
    let mut forged = Vec::new();
    for (v, k) in keys.iter().enumerate() {
        forged.extend(pipe::notes(
            &CHAIN,
            rig.pipes[0].g.market,
            k,
            500 + v as u64,
            &d,
            &mut fake_sign,
        ));
    }
    rig.commit(forged.clone());
    for p in &rig.pipes {
        assert!(p.accepted.is_empty(), "forged notes accepted");
        assert_eq!(p.forged, 16);
        assert_eq!(p.note_weight(&d), 0);
    }
    // The same notes signed by the right keys: accepted.
    let mut good = Vec::new();
    for (v, k) in keys.iter().enumerate() {
        good.extend(pipe::notes(
            &CHAIN,
            rig.pipes[0].g.market,
            k,
            600 + v as u64,
            &d,
            &mut signer(v),
        ));
    }
    rig.commit(good);
    assert!(rig
        .pipes
        .iter()
        .all(|p| p.accepted.len() == 1 && p.note_weight(&d) == 10));
}
