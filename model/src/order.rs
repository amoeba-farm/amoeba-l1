//! The ordering of the lists' events (`tensor/release/docs/oracle.md`
//! section 4: option 3). The card's consensus orders list
//! batches as opaque digests on a stream of their own (`LIST_STREAM`); the batch
//! bytes travel host to host; each validator's service posts the digest row to
//! its ring only once it holds bytes that hash to it, and applies certified
//! batches in sequence.
//!
//! What this module holds: events ([`Submission`]), batches and their digests,
//! the row the card orders ([`ListRow`]), the durable batch store ([`Store`]),
//! and [`Orderer`]: one validator's service with its pool, the leader's
//! formation, the posting rule and the in-sequence application.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use borsh::{BorshDeserialize, BorshSerialize};
use sha2::{Digest, Sha256};

use crate::oracle::Call;
use crate::service::{Entry, Genesis, Log, Row, Service};
use crate::stake::Event;
use crate::{Error, Id, Res};

/// The list stream's reserved market id ("LIST"), section 8.1.
pub const LIST_STREAM: u32 = 0x4C49_5354;
/// The list row's op (the import ops are 3, 4 and 5).
pub const OP_LIST: u8 = 6;
/// PARAMETER, test value: the largest batch in bytes (section 8.2).
pub const LIST_BATCH_BYTES: u32 = 16_384;
/// The import kind (settle/chain.cuh IMPORT_KIND) and the list request's
/// length: auth header 104, body 96, a zero signature length.
pub const IMPORT_KIND: u32 = 7;
pub const LIST_BYTES: usize = 104 + 96 + 2;

pub type Digest32 = [u8; 32];

pub fn sha256(bytes: &[u8]) -> Digest32 {
    Sha256::digest(bytes).into()
}

/// One list event as an account submits it. `stamp` is the submitter's own
/// ordering key (it also makes a deliberate repeat a different event); the
/// signers are taken as given (signatures are not checked in the model).
// The staking event carries a Falcon root (Register): the variant is large by
// nature, and its borsh bytes are the wire form, so it is not boxed.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Submission {
    Stake {
        stamp: u64,
        signer: Id,
        event: Event,
    },
    Oracle {
        stamp: u64,
        signers: Vec<Id>,
        call: Call,
    },
}

impl Submission {
    /// The event's id: SHA-256 of a domain and its bytes. Applied once, ever.
    pub fn id(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"amoeba/tensor/list-event/v1");
        h.update(borsh::to_vec(self).expect("an event serializes"));
        h.finalize().into()
    }

    fn stamp(&self) -> u64 {
        match self {
            Submission::Stake { stamp, .. } | Submission::Oracle { stamp, .. } => *stamp,
        }
    }

    fn is_stake(&self) -> bool {
        matches!(self, Submission::Stake { .. })
    }
}

/// One node of a batch: staking events, or oracle calls at the leader's time.
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Node {
    Stake { events: Vec<Submission> },
    Oracle { time: u64, calls: Vec<Submission> },
}

/// A batch: its sequence, the previous batch's digest (zero before batch 1)
/// and its nodes. Its digest is SHA-256 of these bytes (borsh).
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Batch {
    pub seq: u64,
    pub prev: Digest32,
    pub nodes: Vec<Node>,
}

impl Batch {
    pub fn to_bytes(&self) -> Vec<u8> {
        borsh::to_vec(self).expect("a batch serializes")
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::try_from_slice(bytes).ok()
    }
}

/// The row the card orders: sequence, byte count, digest, prev.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListRow {
    pub seq: u64,
    pub bytes: u32,
    pub digest: Digest32,
    pub prev: Digest32,
}

impl ListRow {
    pub fn of(batch_bytes: &[u8], seq: u64, prev: Digest32) -> Self {
        Self {
            seq,
            bytes: batch_bytes.len() as u32,
            digest: sha256(batch_bytes),
            prev,
        }
    }

    /// The 64-byte ring row (section 8.1): market LIST_STREAM, op 6, source 0,
    /// n = seq, value = byte count, reserved[0..32] = the digest, the rest zero.
    pub fn ring_bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&LIST_STREAM.to_le_bytes());
        b[4] = OP_LIST;
        b[8..16].copy_from_slice(&self.seq.to_le_bytes());
        b[16..24].copy_from_slice(&u64::from(self.bytes).to_le_bytes());
        b[24..56].copy_from_slice(&self.digest);
        b
    }

    /// The 96-byte body of the list request: the 64-byte transaction vector
    /// (version 0, the chain's vector version as in every import; op 6, side
    /// 0, flags 0, market LIST_STREAM; the digest's first 24 bytes in bytes
    /// 8..32, where account, price, qty, pad and nonce sit; target = seq; reserved[0] = the digest's last 8 bytes;
    /// reserved[1] = byte count; reserved[2] zero), then prev.
    pub fn body(&self) -> [u8; 96] {
        let mut b = [0u8; 96];
        b[0] = 0;
        b[1] = OP_LIST;
        b[4..8].copy_from_slice(&LIST_STREAM.to_le_bytes());
        b[8..32].copy_from_slice(&self.digest[..24]);
        b[32..40].copy_from_slice(&self.seq.to_le_bytes());
        b[40..48].copy_from_slice(&self.digest[24..]);
        b[48..56].copy_from_slice(&u64::from(self.bytes).to_le_bytes());
        b[64..96].copy_from_slice(&self.prev);
        b
    }

    /// 80 bytes for `certified.log`: seq, byte count (u64), digest, prev.
    fn record(&self) -> [u8; 80] {
        let mut b = [0u8; 80];
        b[0..8].copy_from_slice(&self.seq.to_le_bytes());
        b[8..16].copy_from_slice(&u64::from(self.bytes).to_le_bytes());
        b[16..48].copy_from_slice(&self.digest);
        b[48..80].copy_from_slice(&self.prev);
        b
    }

    fn from_record(b: &[u8]) -> Self {
        let mut digest = [0u8; 32];
        let mut prev = [0u8; 32];
        digest.copy_from_slice(&b[16..48]);
        prev.copy_from_slice(&b[48..80]);
        Self {
            seq: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            bytes: u64::from_le_bytes(b[8..16].try_into().unwrap()) as u32,
            digest,
            prev,
        }
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The durable batch store (section 8.4): `batches/<digest hex>`, written to a
/// temporary file and renamed, and `certified.log`, 80 bytes a certified row.
/// Without a directory it keeps the batches in memory (tests).
#[derive(Clone, Debug, Default)]
pub struct Store {
    dir: Option<PathBuf>,
    memory: BTreeMap<Digest32, Vec<u8>>,
}

impl Store {
    pub fn memory() -> Self {
        Self::default()
    }

    pub fn open(dir: &Path) -> Res<Self> {
        std::fs::create_dir_all(dir.join("batches")).map_err(|_| Error("cannot make the store"))?;
        Ok(Self {
            dir: Some(dir.to_path_buf()),
            memory: BTreeMap::new(),
        })
    }

    /// Keeps bytes under their own digest (content-addressed: nothing can be
    /// stored under another digest).
    pub fn put(&mut self, bytes: &[u8]) -> Res<Digest32> {
        let d = sha256(bytes);
        match &self.dir {
            None => {
                self.memory.insert(d, bytes.to_vec());
            }
            Some(dir) => {
                let path = dir.join("batches").join(hex(&d));
                if !path.exists() {
                    let tmp = dir.join("batches").join(format!("{}.tmp", hex(&d)));
                    std::fs::write(&tmp, bytes).map_err(|_| Error("cannot write a batch"))?;
                    std::fs::rename(&tmp, &path).map_err(|_| Error("cannot keep a batch"))?;
                }
            }
        }
        Ok(d)
    }

    /// The bytes held for a digest, hashed again on the way out: bytes that
    /// do not hash to it are not returned (and are dropped).
    pub fn get(&mut self, d: &Digest32) -> Option<Vec<u8>> {
        let bytes = match &self.dir {
            None => self.memory.get(d).cloned(),
            Some(dir) => std::fs::read(dir.join("batches").join(hex(d))).ok(),
        }?;
        if sha256(&bytes) != *d {
            self.forget(d);
            return None;
        }
        Some(bytes)
    }

    pub fn holds(&mut self, d: &Digest32) -> bool {
        self.get(d).is_some()
    }

    pub fn forget(&mut self, d: &Digest32) {
        match &self.dir {
            None => {
                self.memory.remove(d);
            }
            Some(dir) => {
                let _ = std::fs::remove_file(dir.join("batches").join(hex(d)));
            }
        }
    }

    /// TEST ONLY: writes bytes under a digest that is not theirs (a store
    /// corrupted on disk, or a holder that substitutes).
    pub fn put_unchecked(&mut self, d: &Digest32, bytes: &[u8]) {
        match &self.dir {
            None => {
                self.memory.insert(*d, bytes.to_vec());
            }
            Some(dir) => {
                let _ = std::fs::write(dir.join("batches").join(hex(d)), bytes);
            }
        }
    }

    fn append_certified(&self, row: &ListRow) -> Res<()> {
        if let Some(dir) = &self.dir {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("certified.log"))
                .map_err(|_| Error("cannot open certified.log"))?;
            f.write_all(&row.record())
                .and_then(|_| f.sync_data())
                .map_err(|_| Error("cannot append to certified.log"))?;
        }
        Ok(())
    }

    fn certified(&self) -> Vec<ListRow> {
        let Some(dir) = &self.dir else {
            return Vec::new();
        };
        let b = std::fs::read(dir.join("certified.log")).unwrap_or_default();
        b.chunks_exact(80).map(ListRow::from_record).collect()
    }

    /// `certified.log` written again from `rows` (temporary file, renamed): after
    /// a recovery from the journal it holds exactly the rows applied.
    fn rewrite_certified(&self, rows: &[ListRow]) -> Res<()> {
        if let Some(dir) = &self.dir {
            let tmp = dir.join("certified.log.tmp");
            let bytes: Vec<u8> = rows.iter().flat_map(|r| r.record()).collect();
            std::fs::write(&tmp, bytes).map_err(|_| Error("cannot write certified.log"))?;
            std::fs::rename(&tmp, dir.join("certified.log"))
                .map_err(|_| Error("cannot keep certified.log"))?;
        }
        Ok(())
    }
}

/// Journal rows as 80-byte records (the `certified.log` layout), for a
/// service told its validator's journal rows by file (the rig).
pub fn rows_from_records(bytes: &[u8]) -> Res<Vec<ListRow>> {
    if !bytes.len().is_multiple_of(80) {
        return Err(Error("journal rows: not a whole number of 80-byte records"));
    }
    Ok(bytes.chunks_exact(80).map(ListRow::from_record).collect())
}

pub fn rows_to_records(rows: &[ListRow]) -> Vec<u8> {
    rows.iter().flat_map(|r| r.record()).collect()
}

/// The chain rule of a journal's list rows (section 9.9), the same as live:
/// row k has sequence k and, as prev, the digest of row k − 1 (zero before
/// row 1). A row missing, altered, reordered or duplicated breaks it.
pub fn check_journal(journal: &[ListRow]) -> Res<()> {
    let mut last = [0u8; 32];
    for (i, r) in journal.iter().enumerate() {
        if r.seq != i as u64 + 1 {
            return Err(Error("journal: a list row out of sequence"));
        }
        if r.prev != last {
            return Err(Error("journal: a list row on another previous batch"));
        }
        if r.bytes == 0 || r.bytes > LIST_BATCH_BYTES {
            return Err(Error("journal: a list row's byte count out of bounds"));
        }
        last = r.digest;
    }
    Ok(())
}

/// What applying a certified row did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Applied {
    /// Applied: the market rows it produced.
    Rows(Vec<Row>),
    /// The bytes are not held: fetch them by digest from any holder first.
    Missing(Digest32),
}

/// One validator's service under option 3.
#[derive(Clone)]
pub struct Orderer {
    pub service: Service,
    /// The last certified batch applied, and its digest (zero before batch 1).
    pub seq: u64,
    pub last: Digest32,
    /// Every event id applied, in any batch.
    seen: BTreeSet<Digest32>,
    /// Events held and not yet applied, with the receipt clock (ms).
    pool: Vec<(u64, Submission)>,
    pub store: Store,
    /// The newest row this service posted for each sequence (its ring).
    pub posted: BTreeMap<u64, Digest32>,
    pub max_batch_bytes: u32,
    /// Every row the card certified, in order (the journal's copy).
    pub certified: Vec<ListRow>,
    /// Users' calls applied (`crate::user`): the call note's position -> None (applied) or the lists' refusal. The
    /// newest USER_RESULTS only: a record for the users, not state (no fingerprint covers it).
    pub user_results: BTreeMap<u64, Option<String>>,
}

/// How many users' call results an orderer keeps.
pub const USER_RESULTS: usize = 4096;

impl Orderer {
    pub fn new(genesis: &Genesis, store: Store) -> Res<Self> {
        Ok(Self {
            service: Service::new(genesis)?,
            seq: 0,
            last: [0; 32],
            seen: BTreeSet::new(),
            pool: Vec::new(),
            store,
            posted: BTreeMap::new(),
            max_batch_bytes: LIST_BATCH_BYTES,
            certified: Vec::new(),
            user_results: BTreeMap::new(),
        })
    }

    /// Restart from a durable store: replays `certified.log` against the
    /// stored batches, hashing each again. Stops at the first batch whose
    /// bytes are not held (it must be fetched before going on): returns the
    /// rows not yet applied.
    pub fn recover(genesis: &Genesis, store: Store) -> Res<(Self, Vec<ListRow>)> {
        let rows = store.certified();
        let mut o = Self::new(genesis, store)?;
        let mut pending = Vec::new();
        for r in rows {
            if !pending.is_empty() {
                pending.push(r);
                continue;
            }
            match o.apply_certified_inner(&r, false)? {
                Applied::Rows(_) => {}
                Applied::Missing(_) => pending.push(r),
            }
        }
        Ok((o, pending))
    }

    /// Restart from the validator's own journal (section 9.9): `journal` is the
    /// list rows its card certified and journalled, in order. They are checked
    /// whole first, by the live rules ([`check_journal`]); then each row's batch
    /// is taken by digest from the store (hashed again) or, if missing, from the
    /// holders `fetch` offers (each hashed: other bytes are dropped and the
    /// next holder is tried); its length must be the row's byte count. Rows are
    /// applied as live. Nothing depends on the ring or on `certified.log`, which
    /// is written again from the rows applied. A row whose bytes no holder has
    /// stops recovery there: the rows from it on are returned (fetched later).
    pub fn recover_from_journal(
        genesis: &Genesis,
        store: Store,
        journal: &[ListRow],
        fetch: &mut dyn FnMut(&Digest32) -> Vec<Vec<u8>>,
    ) -> Res<(Self, Vec<ListRow>)> {
        check_journal(journal)?;
        let mut o = Self::new(genesis, store)?;
        let mut pending = Vec::new();
        for r in journal {
            if !pending.is_empty() {
                pending.push(*r);
                continue;
            }
            let bytes = match o.store.get(&r.digest) {
                Some(b) => Some(b),
                None => fetch(&r.digest).into_iter().find(|b| sha256(b) == r.digest),
            };
            let Some(bytes) = bytes else {
                pending.push(*r);
                continue;
            };
            if bytes.len() != r.bytes as usize {
                return Err(Error("journal: a list row's byte count is not its batch's"));
            }
            o.store.put(&bytes)?;
            match o.apply_certified_inner(r, false)? {
                Applied::Rows(_) => {}
                Applied::Missing(_) => return Err(Error("journal: a stored batch vanished")),
            }
        }
        o.store.rewrite_certified(&o.certified)?;
        Ok((o, pending))
    }

    /// An event received from an account (or another service), at this
    /// host's clock (ms). Already applied or already held: ignored.
    pub fn submit(&mut self, clock_ms: u64, s: Submission) {
        let id = s.id();
        if self.seen.contains(&id) || self.pool.iter().any(|(_, p)| p.id() == id) {
            return;
        }
        self.pool.push((clock_ms, s));
    }

    pub fn pending(&self) -> usize {
        self.pool.len()
    }

    /// Whether the event with this id was applied (in any batch, refused or not).
    pub fn applied(&self, id: &Digest32) -> bool {
        self.seen.contains(id)
    }

    /// The leader's formation of batch `seq + 1` (section 8.2): the pending
    /// events, ordered by (receipt clock, stamp, id), a node at each change of
    /// kind or receipt clock, each oracle node at its receipt clock (seconds).
    /// Whole nodes while the bytes stay within the bound (a first node too
    /// large alone is cut at an event). Stores the bytes and posts the row.
    /// None when nothing is pending or nothing fits.
    pub fn form(&mut self) -> Option<(ListRow, Vec<u8>)> {
        let mut pool: Vec<(u64, u64, Digest32, Submission)> = self
            .pool
            .iter()
            .filter(|(_, s)| !self.seen.contains(&s.id()))
            .map(|(c, s)| (*c, s.stamp(), s.id(), s.clone()))
            .collect();
        pool.sort_by_key(|a| (a.0, a.1, a.2));
        let mut nodes: Vec<Node> = Vec::new();
        let mut last_key: Option<(u64, bool)> = None;
        for (clock, _, _, s) in pool {
            let key = (clock, s.is_stake());
            if last_key != Some(key) {
                nodes.push(if s.is_stake() {
                    Node::Stake { events: vec![] }
                } else {
                    Node::Oracle {
                        time: clock / 1000,
                        calls: vec![],
                    }
                });
                last_key = Some(key);
            }
            match nodes.last_mut().expect("a node") {
                Node::Stake { events } => events.push(s),
                Node::Oracle { calls, .. } => calls.push(s),
            }
        }
        let mut batch = Batch {
            seq: self.seq + 1,
            prev: self.last,
            nodes: Vec::new(),
        };
        let fits = |b: &Batch| b.to_bytes().len() <= self.max_batch_bytes as usize;
        for node in nodes {
            batch.nodes.push(node);
            if fits(&batch) {
                continue;
            }
            let node = batch.nodes.pop().expect("the node just pushed");
            if batch.nodes.is_empty() {
                // One node larger than the bound alone: as many of its events as fit.
                let mut part = match &node {
                    Node::Stake { .. } => Node::Stake { events: vec![] },
                    Node::Oracle { time, .. } => Node::Oracle {
                        time: *time,
                        calls: vec![],
                    },
                };
                let all = match node {
                    Node::Stake { events } => events,
                    Node::Oracle { calls, .. } => calls,
                };
                for s in all {
                    match &mut part {
                        Node::Stake { events } => events.push(s),
                        Node::Oracle { calls, .. } => calls.push(s),
                    }
                    batch.nodes = vec![part.clone()];
                    if !fits(&batch) {
                        match &mut part {
                            Node::Stake { events } => events.pop(),
                            Node::Oracle { calls, .. } => calls.pop(),
                        };
                        break;
                    }
                }
                let empty = match &part {
                    Node::Stake { events } => events.is_empty(),
                    Node::Oracle { calls, .. } => calls.is_empty(),
                };
                batch.nodes = if empty { vec![] } else { vec![part] };
            }
            break;
        }
        if batch.nodes.is_empty() {
            return None;
        }
        let bytes = batch.to_bytes();
        self.store.put(&bytes).ok()?;
        let row = ListRow::of(&bytes, batch.seq, batch.prev);
        self.posted.insert(row.seq, row.digest);
        Some((row, bytes))
    }

    /// Bytes received from the channel (any holder). Content-addressed: kept
    /// under their own digest only.
    pub fn receive(&mut self, bytes: &[u8]) -> Digest32 {
        self.store.put(bytes).expect("the store writes")
    }

    /// The posting rule (section 8.2): the row for (seq, digest), announced by
    /// the stream's current leader (`announced`) or certified, is posted only
    /// when this service holds bytes hashing to the digest that decode as
    /// batch `seq` on top of what it applied, within the bound, and it has
    /// applied `seq - 1`. Returns the row to post into its ring.
    pub fn row_for(&mut self, seq: u64, digest: &Digest32, announced: bool) -> Option<ListRow> {
        if !announced {
            return None;
        }
        if seq >= 1 && seq <= self.seq {
            // Already certified and applied here: the certified row only (a
            // card behind its own service catches up on it).
            let c = *self.certified.get(seq as usize - 1)?;
            if c.digest != *digest {
                return None;
            }
            self.posted.insert(seq, c.digest);
            return Some(c);
        }
        if seq != self.seq + 1 {
            return None;
        }
        let bytes = self.store.get(digest)?;
        if bytes.len() > self.max_batch_bytes as usize {
            return None;
        }
        let b = Batch::from_bytes(&bytes)?;
        if b.seq != seq || b.prev != self.last {
            return None;
        }
        let row = ListRow::of(&bytes, seq, self.last);
        self.posted.insert(seq, row.digest);
        Some(row)
    }

    /// A row the card certified (read from its validator's journal; in the
    /// rig, from the runner). Applied in sequence only; refused out of
    /// sequence or with another prev. Missing bytes: nothing applied.
    pub fn certified(&mut self, row: &ListRow) -> Res<Applied> {
        self.apply_certified_inner(row, true)
    }

    /// A row from `certified.log` that recovery could not apply (its bytes
    /// were missing): applied without appending it to the log again.
    pub fn apply_recovered(&mut self, row: &ListRow) -> Res<Applied> {
        self.apply_certified_inner(row, false)
    }

    fn apply_certified_inner(&mut self, row: &ListRow, journal: bool) -> Res<Applied> {
        if row.seq != self.seq + 1 {
            return Err(Error("a certified row out of sequence"));
        }
        if row.prev != self.last {
            return Err(Error("a certified row on another previous batch"));
        }
        let Some(bytes) = self.store.get(&row.digest) else {
            return Ok(Applied::Missing(row.digest));
        };
        if journal {
            self.store.append_certified(row)?;
        }
        let rows = self.apply_bytes(&bytes);
        self.seq = row.seq;
        self.last = row.digest;
        self.posted.insert(row.seq, row.digest);
        self.certified.push(*row);
        let seen = &self.seen;
        self.pool.retain(|(_, s)| !seen.contains(&s.id()));
        Ok(Applied::Rows(rows))
    }

    /// Section 8.3: bytes that do not decode count as an empty batch; each
    /// node without the events already applied; a node the lists refuse is
    /// skipped. The same everywhere, because every service holds these bytes.
    fn apply_bytes(&mut self, bytes: &[u8]) -> Vec<Row> {
        let Some(batch) = Batch::from_bytes(bytes) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // Per event of the node being applied, in order: its call note's position if it is a user's call.
        let mut user_stamps: Vec<Option<u64>> = Vec::new();
        let user = |stamp: u64| {
            (stamp & crate::user::USER_STAMP != 0).then_some(stamp & !crate::user::USER_STAMP)
        };
        for node in batch.nodes {
            user_stamps.clear();
            let (entry, ids) = match node {
                Node::Stake { events } => {
                    let mut ids = Vec::new();
                    let mut ev = Vec::new();
                    for s in events {
                        let id = s.id();
                        if self.seen.contains(&id) || ids.contains(&id) {
                            continue;
                        }
                        if let Submission::Stake {
                            signer,
                            event,
                            stamp,
                        } = s
                        {
                            ids.push(id);
                            ev.push((signer, event));
                            user_stamps.push(user(stamp));
                        }
                    }
                    (Entry::Stake { events: ev }, ids)
                }
                Node::Oracle { time, calls } => {
                    let mut ids = Vec::new();
                    let mut cs = Vec::new();
                    for s in calls {
                        let id = s.id();
                        if self.seen.contains(&id) || ids.contains(&id) {
                            continue;
                        }
                        if let Submission::Oracle {
                            signers,
                            call,
                            stamp,
                        } = s
                        {
                            ids.push(id);
                            cs.push((signers, call));
                            user_stamps.push(user(stamp));
                        }
                    }
                    (Entry::Oracle { time, calls: cs }, ids)
                }
            };
            if ids.is_empty() {
                continue;
            }
            let index = self.service.applied_entries();
            let stamps = std::mem::take(&mut user_stamps);
            if let Ok(rows) = self.service.apply(&entry) {
                self.seen.extend(ids);
                out.extend(rows);
                for (i, stamp) in stamps.into_iter().enumerate() {
                    let Some(position) = stamp else { continue };
                    let refusal = self
                        .service
                        .refused
                        .iter()
                        .rev()
                        .take_while(|(e, _, _)| *e == index)
                        .find(|(_, c, _)| *c == i)
                        .map(|(_, _, e)| e.0.to_string());
                    self.user_results.insert(position, refusal);
                    while self.user_results.len() > USER_RESULTS {
                        self.user_results.pop_first();
                    }
                }
            }
        }
        out
    }

    /// A fingerprint of both lists and every row emitted, to compare services.
    pub fn fingerprint(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"amoeba/tensor/list-fingerprint/v1");
        h.update((self.service.lists.stake_pos() as u64).to_le_bytes());
        h.update((self.service.lists.oracle_pos() as u64).to_le_bytes());
        h.update(self.service.lists.oracle_time().to_le_bytes());
        // Defined bytes, not Debug text.
        h.update(self.service.lists.stake_now().fingerprint_bytes());
        h.update(format!("{:?}", self.service.lists.oracle_now()).as_bytes());
        h.update(self.service.row_bytes());
        h.update(self.seq.to_le_bytes());
        h.update(self.last);
        for id in &self.seen {
            h.update(id);
        }
        h.finalize().into()
    }
}

/// TEST ONLY (the rig): the events of the test sequencer's log, as accounts
/// submit them, in ticks. Each tick is one of the log's nodes, at a host clock
/// (ms) that keeps the log's grouping under formation: an oracle node at its
/// time × 1000 (+ j for the j-th node in that second), a staking node 1 ms
/// after the tick before it. Stamps are the events' order in the log.
pub fn ticks_of_log(log: &Log) -> Vec<(u64, Vec<Submission>)> {
    let mut out = Vec::new();
    let mut clock = log.genesis.time * 1000;
    let mut stamp = 0u64;
    for e in &log.entries {
        match e {
            Entry::Stake { events } => {
                clock += 1;
                let subs = events
                    .iter()
                    .map(|(signer, event)| {
                        stamp += 1;
                        Submission::Stake {
                            stamp,
                            signer: *signer,
                            event: *event,
                        }
                    })
                    .collect();
                out.push((clock, subs));
            }
            Entry::Oracle { time, calls } => {
                clock = (time * 1000).max(clock + 1);
                assert_eq!(clock / 1000, *time, "more than 999 ticks in one second");
                let subs = calls
                    .iter()
                    .map(|(signers, call)| {
                        stamp += 1;
                        Submission::Oracle {
                            stamp,
                            signers: signers.clone(),
                            call: call.clone(),
                        }
                    })
                    .collect();
                out.push((clock, subs));
            }
        }
    }
    out
}
