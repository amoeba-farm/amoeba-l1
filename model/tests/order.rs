//! The ordering of the lists' events (`tensor/release/docs/oracle.md`
//! section 4): four services, events submitted to different services in
//! different orders, the stream's leader batches them, a stand-in for the
//! card certifies a row once three of four equal-weight validators posted it
//! (the derived committee: weights 1,000,000 each, quorum three), and each
//! service applies the certified batches in sequence.
use tensor_model::feed::{self, Config, Scenario};
use tensor_model::order::{
    sha256, ticks_of_log, Applied, Batch, ListRow, Node, Orderer, Store, Submission,
};
use tensor_model::service::{Log, Service};
use tensor_model::settle::OP_SETTLE;

fn log(scenario: Scenario) -> Log {
    let roots = (0..4).map(feed::stand_in_root).collect();
    feed::test_log(&Config::new(7, scenario, roots)).unwrap()
}

fn four(log: &Log) -> Vec<Orderer> {
    (0..4)
        .map(|_| Orderer::new(&log.genesis, Store::memory()).unwrap())
        .collect()
}

/// The rig's network: who is denied bytes (until a round), who withholds
/// its own batches, and a quorum of three.
#[derive(Default)]
struct Net {
    denied: Option<(usize, usize)>, // (validator, until round)
    withholding_leader_round: Option<usize>,
    rounds: usize,
    certified: usize,
    uncertified_rounds: usize,
    withheld: Option<ListRow>,
}

impl Net {
    /// One round of the list stream: the leader of this view forms a batch,
    /// announces it, the others fetch and post; three posts of one digest
    /// certify it, and every service applies it (fetching missing bytes from
    /// a holder unless denied).
    fn round(&mut self, s: &mut [Orderer]) {
        let r = self.rounds;
        self.rounds += 1;
        let leader = r % 4;
        let denied = |v: usize| self.denied.is_some_and(|(d, until)| d == v && r < until);
        // A leader behind the stream cannot form (it has not applied seq - 1).
        let top = s.iter().map(|o| o.seq).max().unwrap();
        if s[leader].seq != top {
            self.uncertified_rounds += 1;
            return;
        }
        let Some((row, bytes)) = s[leader].form() else {
            return;
        };
        let mut posts = vec![leader];
        if self.withholding_leader_round != Some(r) {
            for v in (0..4).filter(|&v| v != leader) {
                if !denied(v) {
                    s[v].receive(&bytes);
                }
                if s[v].row_for(row.seq, &row.digest, true).is_some() {
                    posts.push(v);
                }
            }
        }
        if self.withholding_leader_round == Some(r) {
            self.withheld = Some(row);
        }
        if posts.len() < 3 {
            // No quorum: not certified; the view changes.
            self.uncertified_rounds += 1;
            return;
        }
        self.certified += 1;
        for v in 0..4 {
            self.apply(s, v, &row, &denied);
        }
    }

    fn apply(&self, s: &mut [Orderer], v: usize, row: &ListRow, denied: &dyn Fn(usize) -> bool) {
        if s[v].seq + 1 != row.seq {
            return; // behind: catches up later, in sequence
        }
        match s[v].certified(row).unwrap() {
            Applied::Rows(_) => {}
            Applied::Missing(d) => {
                if denied(v) {
                    return;
                }
                let holder = (0..4).find(|&h| h != v && s[h].store.holds(&d)).unwrap();
                let bytes = s[holder].store.get(&d).unwrap();
                s[v].receive(&bytes);
                assert!(matches!(s[v].certified(row).unwrap(), Applied::Rows(_)));
            }
        }
    }

    /// A service behind catches up: every certified row after its own, in
    /// sequence, fetching the bytes from any holder.
    fn catch_up(&self, s: &mut [Orderer]) {
        let rows = s.iter().max_by_key(|o| o.seq).unwrap().certified.clone();
        for v in 0..4 {
            let from = s[v].seq;
            for row in rows.iter().filter(|r| r.seq > from) {
                self.apply(s, v, row, &|_| false);
            }
        }
    }
}

/// The events go to every service, each in another order (the submitter
/// reaches a different validator first), at the same host clock.
fn deliver(s: &mut [Orderer], clock: u64, subs: &[Submission], tick: usize) {
    for (v, o) in s.iter_mut().enumerate() {
        let mut order: Vec<&Submission> = subs.iter().collect();
        order.rotate_left((tick + v) % subs.len().max(1));
        if v % 2 == 1 {
            order.reverse();
        }
        for x in order {
            o.submit(clock, x.clone());
        }
    }
}

fn run(log: &Log, mut net: Net, per_round: usize) -> (Vec<Orderer>, Net) {
    let mut s = four(log);
    let ticks = ticks_of_log(log);
    for (i, (clock, subs)) in ticks.iter().enumerate() {
        deliver(&mut s, *clock, subs, i);
        if i % per_round == per_round - 1 {
            net.round(&mut s);
        }
    }
    for _ in 0..400 {
        if s.iter().all(|o| o.pending() == 0) {
            break;
        }
        net.round(&mut s);
    }
    net.catch_up(&mut s);
    (s, net)
}

fn agree(s: &[Orderer]) {
    let f = s[0].fingerprint();
    assert!(
        s.iter().all(|o| o.fingerprint() == f),
        "the four services' lists differ"
    );
    assert!(s
        .iter()
        .all(|o| o.service.row_bytes() == s[0].service.row_bytes()));
}

/// Batching keeps the log's nodes, so the services end exactly where the
/// test sequencer's log ends: the same rows, the same settle value.
#[test]
fn four_services_agree_and_match_the_log() {
    for scenario in [Scenario::Oracle, Scenario::Fallback] {
        let log = log(scenario);
        let (s, net) = run(&log, Net::default(), 7);
        agree(&s);
        let reference = Service::run(&log).unwrap();
        assert_eq!(s[0].service.rows, reference.rows);
        assert_eq!(s[0].pending(), 0);
        assert!(net.certified >= 2, "more than one batch");
        let settle = s[0]
            .service
            .rows
            .iter()
            .find(|r| r.op == OP_SETTLE)
            .unwrap();
        match scenario {
            Scenario::Oracle => {
                assert_eq!((settle.n, settle.value, settle.source), (191, 954_349, 0))
            }
            Scenario::Fallback => {
                assert_eq!((settle.n, settle.value, settle.source), (193, 1_012_345, 1))
            }
            Scenario::Live => unreachable!("not run here: tests/intake.rs"),
        }
    }
}

/// A small byte bound: many batches, a node never split, the same result.
#[test]
fn a_small_batch_bound_gives_the_same_lists() {
    let log = log(Scenario::Oracle);
    let mut s = four(&log);
    for o in s.iter_mut() {
        o.max_batch_bytes = 2_000;
    }
    let mut net = Net::default();
    for (i, (clock, subs)) in ticks_of_log(&log).iter().enumerate() {
        deliver(&mut s, *clock, subs, i);
        net.round(&mut s);
    }
    for _ in 0..1000 {
        if s.iter().all(|o| o.pending() == 0) {
            break;
        }
        net.round(&mut s);
    }
    agree(&s);
    assert!(s
        .iter()
        .all(|o| o.certified.iter().all(|r| r.bytes <= 2_000)));
    assert_eq!(s[0].service.rows, Service::run(&log).unwrap().rows);
}

/// Validator 3's service is denied the bytes for a while: it posts nothing
/// (its card would hold), cannot apply past the first batch it lacks, and
/// catches up once it fetches them.
#[test]
fn a_denied_service_holds_then_catches_up() {
    let log = log(Scenario::Oracle);
    let net = Net {
        denied: Some((3, 12)),
        ..Net::default()
    };
    let mut s = four(&log);
    let ticks = ticks_of_log(&log);
    let mut net = net;
    let mut behind = false;
    for (i, (clock, subs)) in ticks.iter().enumerate() {
        deliver(&mut s, *clock, subs, i);
        if i % 7 == 6 {
            net.round(&mut s);
            if net.rounds <= 12 && s[3].seq < s[0].seq {
                behind = true;
                assert!(s[3].posted.keys().all(|&k| k <= s[3].seq + 1));
            }
        }
    }
    assert!(behind, "validator 3 fell behind while denied");
    for _ in 0..400 {
        if s.iter().all(|o| o.pending() == 0) {
            break;
        }
        net.round(&mut s);
    }
    net.catch_up(&mut s);
    agree(&s);
    assert_eq!(s[3].service.rows, Service::run(&log).unwrap().rows);
}

/// A leader that never shares its batch gets one post (its own): no
/// certificate. The next leader's batch for the same sequence goes through;
/// the withholding validator then posts that one (its newer row replaces
/// its own) and applies it. The withheld batch's events apply once.
#[test]
fn a_withholding_leader_gets_no_votes() {
    let log = log(Scenario::Oracle);
    let net = Net {
        withholding_leader_round: Some(3),
        ..Net::default()
    };
    let (s, net) = run(&log, net, 7);
    assert!(net.uncertified_rounds >= 1);
    agree(&s);
    assert_eq!(s[0].service.rows, Service::run(&log).unwrap().rows);
    // The withholding leader (validator 3) posted its own batch for a
    // sequence; the certified batch there is another, and its newest post
    // for that sequence is the certified one.
    let w = net.withheld.expect("a withheld batch");
    let c = s[3].certified[(w.seq - 1) as usize];
    assert_ne!(c.digest, w.digest);
    assert_eq!(s[3].posted[&w.seq], c.digest);
    assert!(s
        .iter()
        .all(|o| !o.certified.iter().any(|r| r.digest == w.digest)));
}

/// Bytes that do not hash to the digest are not taken: no post, not applied.
#[test]
fn wrong_bytes_are_not_taken() {
    let log = log(Scenario::Oracle);
    let mut s = four(&log);
    let ticks = ticks_of_log(&log);
    deliver(&mut s, ticks[0].0, &ticks[0].1, 0);
    let (row, bytes) = s[0].form().unwrap();
    let mut other = Batch::from_bytes(&bytes).unwrap();
    other.nodes.pop();
    other.nodes.push(Node::Stake { events: vec![] });
    s[1].store.put_unchecked(&row.digest, &other.to_bytes());
    assert_eq!(s[1].row_for(row.seq, &row.digest, true), None);
    assert_eq!(s[1].certified(&row).unwrap(), Applied::Missing(row.digest));
    assert_eq!(s[1].seq, 0);
    s[1].receive(&bytes);
    assert!(s[1].row_for(row.seq, &row.digest, true).is_some());
    assert!(matches!(s[1].certified(&row).unwrap(), Applied::Rows(_)));
}

/// A service posts no row for bytes it does not hold, nor for a batch not
/// announced by the leader, nor for one on another previous batch.
#[test]
fn no_row_without_the_bytes() {
    let log = log(Scenario::Oracle);
    let mut s = four(&log);
    let ticks = ticks_of_log(&log);
    deliver(&mut s, ticks[0].0, &ticks[0].1, 0);
    let (row, bytes) = s[0].form().unwrap();
    assert_eq!(s[1].row_for(row.seq, &row.digest, true), None);
    assert!(s[1].posted.is_empty());
    s[1].receive(&bytes);
    assert_eq!(s[1].row_for(row.seq, &row.digest, false), None);
    assert_eq!(s[1].row_for(row.seq + 1, &row.digest, true), None);
    assert_eq!(s[1].row_for(row.seq, &row.digest, true), Some(row));
    // Another previous batch: a batch 1 whose prev is not zero.
    let mut b = Batch::from_bytes(&bytes).unwrap();
    b.prev = [1; 32];
    let d = s[2].receive(&b.to_bytes());
    assert_eq!(s[2].row_for(1, &d, true), None);
}

/// Certified rows apply in sequence only, on the previous batch only.
#[test]
fn out_of_sequence_and_another_prev_are_refused() {
    let log = log(Scenario::Oracle);
    let mut s = four(&log);
    let ticks = ticks_of_log(&log);
    deliver(&mut s, ticks[0].0, &ticks[0].1, 0);
    let (row, bytes) = s[0].form().unwrap();
    let b2 = Batch {
        seq: 2,
        prev: row.digest,
        nodes: Batch::from_bytes(&bytes).unwrap().nodes,
    }
    .to_bytes();
    let d2 = s[1].receive(&b2);
    let row2 = ListRow {
        seq: 2,
        bytes: b2.len() as u32,
        digest: d2,
        prev: row.digest,
    };
    assert!(s[1].certified(&row2).is_err(), "batch 2 before batch 1");
    assert_eq!(s[1].seq, 0);
    s[1].receive(&bytes);
    // A sequence that is not the next one, on the right previous batch.
    let mut skip = row;
    skip.seq = 5;
    assert!(
        s[1].certified(&skip).is_err(),
        "sequence 5 on an empty stream"
    );
    assert_eq!(s[1].seq, 0);
    let mut bad = row;
    bad.prev = [9; 32];
    assert!(s[1].certified(&bad).is_err(), "another prev");
    assert!(matches!(s[1].certified(&row).unwrap(), Applied::Rows(_)));
    assert!(s[1].certified(&row).is_err(), "batch 1 twice");
    // Once applied, the certified row may be posted again (a card behind its
    // service), and no other digest for that sequence.
    assert_eq!(s[1].row_for(1, &row.digest, true), Some(row));
    assert_eq!(s[1].row_for(1, &d2, true), None);
}

/// An event in two batches applies once: batch 2 repeats batch 1's events
/// and adds the next tick's; the lists equal batch 2 without the repeats.
#[test]
fn an_event_applies_once() {
    let log = log(Scenario::Oracle);
    let ticks = ticks_of_log(&log);
    let node = |subs: &Vec<Submission>| Node::Stake {
        events: subs.clone(),
    };
    let mut a = Orderer::new(&log.genesis, Store::memory()).unwrap();
    let mut b = Orderer::new(&log.genesis, Store::memory()).unwrap();
    for (o, repeat) in [(&mut a, true), (&mut b, false)] {
        let b1 = Batch {
            seq: 1,
            prev: [0; 32],
            nodes: vec![node(&ticks[0].1)],
        }
        .to_bytes();
        let r1 = ListRow::of(&b1, 1, [0; 32]);
        o.receive(&b1);
        o.certified(&r1).unwrap();
        let mut nodes = vec![node(&ticks[1].1)];
        if repeat {
            nodes.insert(0, node(&ticks[0].1));
            nodes.push(node(&ticks[1].1)); // and within the batch
        }
        let b2 = Batch {
            seq: 2,
            prev: r1.digest,
            nodes,
        }
        .to_bytes();
        let r2 = ListRow::of(&b2, 2, r1.digest);
        o.receive(&b2);
        assert!(matches!(o.certified(&r2).unwrap(), Applied::Rows(_)));
    }
    assert_eq!(a.service.lists.stake_pos(), b.service.lists.stake_pos());
    assert_eq!(
        format!("{:?}", a.service.lists.stake_now()),
        format!("{:?}", b.service.lists.stake_now())
    );
}

/// Certified bytes that do not decode count as an empty batch, the same in
/// every service.
#[test]
fn undecodable_certified_bytes_are_an_empty_batch() {
    let log = log(Scenario::Oracle);
    let mut s = four(&log);
    let junk = b"not a batch".to_vec();
    let row = ListRow::of(&junk, 1, [0; 32]);
    for o in s.iter_mut() {
        o.receive(&junk);
        assert_eq!(
            o.row_for(1, &row.digest, true),
            None,
            "no honest post for it"
        );
        assert_eq!(o.certified(&row).unwrap(), Applied::Rows(vec![]));
    }
    agree(&s);
    assert_eq!(s[0].last, sha256(&junk));
}

/// Restart: the durable store replays to the same lists; a lost batch file
/// stops the replay there until its bytes are fetched again.
#[test]
fn recovery_replays_the_store() {
    let log = log(Scenario::Oracle);
    let dir = std::env::temp_dir().join(format!("tensor-order-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = four(&log);
    s[2] = Orderer::new(&log.genesis, Store::open(&dir).unwrap()).unwrap();
    let mut net = Net::default();
    for (i, (clock, subs)) in ticks_of_log(&log).iter().enumerate() {
        deliver(&mut s, *clock, subs, i);
        if i % 7 == 6 {
            net.round(&mut s);
        }
    }
    let want = s[2].fingerprint();
    assert!(s[2].seq >= 5);
    let (r, pending) = Orderer::recover(&log.genesis, Store::open(&dir).unwrap()).unwrap();
    assert!(pending.is_empty());
    assert_eq!(r.fingerprint(), want);
    // Lose batch 3's file.
    let lost = s[2].certified[2];
    let lost_bytes = s[0].store.get(&lost.digest).unwrap();
    std::fs::remove_file(
        dir.join("batches")
            .join(tensor_model::order::hex(&lost.digest)),
    )
    .unwrap();
    let (mut r, pending) = Orderer::recover(&log.genesis, Store::open(&dir).unwrap()).unwrap();
    assert_eq!(r.seq, 2, "cannot apply past the missing batch");
    assert_eq!(pending[0], lost);
    r.receive(&lost_bytes);
    for row in &pending {
        assert!(matches!(r.apply_recovered(row).unwrap(), Applied::Rows(_)));
    }
    assert_eq!(r.fingerprint(), want);
    let _ = std::fs::remove_dir_all(&dir);
}

// Section 9.9: recovery from the validator's own journal, independent of the
// ring's 16 rows.

/// Many batches (a 2,000-byte bound), as `a_small_batch_bound_gives_the_same_lists`.
fn long_run(log: &Log) -> Vec<Orderer> {
    let mut s = four(log);
    for o in s.iter_mut() {
        o.max_batch_bytes = 2_000;
    }
    let mut net = Net::default();
    for (i, (clock, subs)) in ticks_of_log(log).iter().enumerate() {
        deliver(&mut s, *clock, subs, i);
        net.round(&mut s);
    }
    for _ in 0..1000 {
        if s.iter().all(|o| o.pending() == 0) {
            break;
        }
        net.round(&mut s);
    }
    net.catch_up(&mut s);
    agree(&s);
    s
}

fn none(_: &tensor_model::order::Digest32) -> Vec<Vec<u8>> {
    Vec::new()
}

/// A restart after N >> 16 batches: every service rebuilt from its journal
/// rows and its store gives the same lists; one on disk with its
/// `certified.log` deleted first gets it back equal to the journal.
#[test]
fn a_restart_after_many_batches_recovers_from_the_journal() {
    let log = log(Scenario::Oracle);
    let s = long_run(&log);
    let n = s[0].certified.len();
    assert!(n >= 40, "{n} batches: not many more than the ring's 16");
    eprintln!("journal rows: {n}");
    for o in &s {
        let (r, pending) =
            Orderer::recover_from_journal(&log.genesis, o.store.clone(), &o.certified, &mut none)
                .unwrap();
        assert!(pending.is_empty());
        assert_eq!(r.fingerprint(), o.fingerprint());
        assert_eq!(r.service.rows, Service::run(&log).unwrap().rows);
    }
    let dir = std::env::temp_dir().join(format!("tensor-order-journal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut disk = Store::open(&dir).unwrap();
    for row in &s[1].certified {
        disk.put(&s[1].store.clone().get(&row.digest).unwrap())
            .unwrap();
    }
    let _ = std::fs::remove_file(dir.join("certified.log"));
    let (r, pending) = Orderer::recover_from_journal(
        &log.genesis,
        Store::open(&dir).unwrap(),
        &s[1].certified,
        &mut none,
    )
    .unwrap();
    assert!(pending.is_empty());
    assert_eq!(r.fingerprint(), s[1].fingerprint());
    assert_eq!(
        std::fs::read(dir.join("certified.log")).unwrap(),
        tensor_model::order::rows_to_records(&s[1].certified)
    );
    let (again, _) = Orderer::recover(&log.genesis, Store::open(&dir).unwrap()).unwrap();
    assert_eq!(again.fingerprint(), s[1].fingerprint());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A journal with a row missing, reordered, duplicated or altered is refused
/// whole: nothing is applied. Every case is tried; the failures are listed.
#[test]
fn an_altered_journal_is_refused() {
    let log = log(Scenario::Oracle);
    let s = long_run(&log);
    let j = s[0].certified.clone();
    let k = 7usize; // index of row 8
    let mut cases: Vec<(&str, Vec<ListRow>)> = Vec::new();
    let mut c = j.clone();
    c.remove(k);
    cases.push(("missing", c));
    let mut c = j.clone();
    c.swap(k, k + 1);
    cases.push(("reordered", c));
    let mut c = j.clone();
    c.insert(k, j[k]);
    cases.push(("duplicated", c));
    let mut c = j.clone();
    c.last_mut().unwrap().seq += 5;
    cases.push(("the last row's sequence", c));
    let mut c = j.clone();
    c[k].prev = [0xAB; 32];
    cases.push(("prev", c));
    let mut c = j.clone();
    c[k].digest[0] ^= 1;
    cases.push(("digest", c));
    let mut c = j.clone();
    c[k].bytes += 1;
    cases.push(("byte count", c));
    let mut admitted = Vec::new();
    for (name, journal) in cases {
        if Orderer::recover_from_journal(&log.genesis, s[0].store.clone(), &journal, &mut none)
            .is_ok()
        {
            admitted.push(name);
        }
    }
    assert!(
        admitted.is_empty(),
        "altered journals admitted: {admitted:?}"
    );
    // The intact journal is taken (the control).
    assert!(Orderer::recover_from_journal(&log.genesis, s[0].store.clone(), &j, &mut none).is_ok());
}

/// A batch body missing from the store is fetched by digest: a holder that
/// sends other bytes is passed over, an honest one is taken. With no honest
/// holder recovery stops before that row and returns the rest.
#[test]
fn a_missing_batch_body_is_fetched_and_checked() {
    let log = log(Scenario::Oracle);
    let s = long_run(&log);
    let j = s[2].certified.clone();
    let lost = j[20];
    let mut store = s[2].store.clone();
    store.forget(&lost.digest);
    let honest = s[0].store.clone().get(&lost.digest).unwrap();
    let mut other = Batch::from_bytes(&honest).unwrap();
    other.nodes.pop();
    let other = other.to_bytes();
    let mut asked = 0;
    let (r, pending) = Orderer::recover_from_journal(&log.genesis, store.clone(), &j, &mut |d| {
        asked += 1;
        assert_eq!(*d, lost.digest);
        vec![other.clone(), honest.clone()]
    })
    .unwrap();
    assert_eq!(asked, 1);
    assert!(pending.is_empty());
    assert_eq!(r.fingerprint(), s[2].fingerprint());
    let (r, pending) =
        Orderer::recover_from_journal(&log.genesis, store, &j, &mut |_| vec![other.clone()])
            .unwrap();
    assert_eq!(r.seq, lost.seq - 1, "cannot apply past the missing batch");
    assert_eq!(pending, j[20..].to_vec());
}
