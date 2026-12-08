//! A market's state root with chunked price levels: format B, label v3
//! (`tensor/release/docs/state-commitments.md`).
//!
//! A level's FIFO is cut by queue rank into chunks of [`CHUNK`] records. Each
//! chunk has a digest. An RFC 6962-shaped tree over the digests gives the
//! level's queue root, and the 16-price level leaf carries (count, queue root)
//! per price. The account leaves, the state trees' node hash and the 64-leaf
//! trees are format 2's, unchanged. Stated independently of the GPU code and
//! of `tests/chunked_levels_model.py`. `tests/levels.rs` checks the three
//! against each other through `vectors/chunked-levels-v3.txt` and the card's
//! own roots (`tests/vectors/chunked-levels-v3-card.txt`).

use sha2::{Digest, Sha256};

pub const GROUP: u32 = 16;
pub const TICKS: u32 = 1024;
pub const ORDERS: u32 = 4096;
pub const ACCOUNTS: u32 = 1024;
/// Records a chunk.
pub const CHUNK: usize = 32;

/// One resting order as committed: (position, account, remaining).
pub type Record = (u64, u32, u32);
pub type Hash = [u8; 32];

fn domain(name: &str) -> [u8; 32] {
    let mut d = [0u8; 32];
    assert!(name.len() < 32);
    d[..name.len()].copy_from_slice(name.as_bytes());
    d
}

fn sha(parts: &[&[u8]]) -> Hash {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// `SHA-256("level-chunk/v3" || side || price || index || n || n records)`.
pub fn chunk_digest(side: u32, price: u32, index: u32, records: &[Record]) -> Hash {
    assert!(!records.is_empty() && records.len() <= CHUNK);
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/level-chunk/v3"));
    for v in [side, price, index, records.len() as u32] {
        h.update(v.to_le_bytes());
    }
    for &(position, account, remaining) in records {
        h.update(position.to_le_bytes());
        h.update(account.to_le_bytes());
        h.update(remaining.to_le_bytes());
    }
    h.finalize().into()
}

pub fn queue_node(left: &Hash, right: &Hash) -> Hash {
    sha(&[&domain("amoeba/tensor/queue-node/v3"), left, right])
}

/// RFC 6962's shape over the chunk digests (split at the largest power of two
/// below the count); one digest is its own root.
pub fn queue_tree(digests: &[Hash]) -> Hash {
    assert!(!digests.is_empty());
    if digests.len() == 1 {
        return digests[0];
    }
    let split = 1usize << (usize::BITS - 1 - (digests.len() - 1).leading_zeros());
    queue_node(
        &queue_tree(&digests[..split]),
        &queue_tree(&digests[split..]),
    )
}

/// A level's value: 32 zero bytes when it is empty.
pub fn queue_root(side: u32, price: u32, orders: &[Record]) -> Hash {
    if orders.is_empty() {
        return [0u8; 32];
    }
    let digests: Vec<Hash> = orders
        .chunks(CHUNK)
        .enumerate()
        .map(|(c, recs)| chunk_digest(side, price, c as u32, recs))
        .collect();
    queue_tree(&digests)
}

/// The book: `book(side, price)` is the level's FIFO, head first.
pub trait Book {
    fn level(&self, side: u32, price: u32) -> &[Record];
}

pub fn levels_leaf(side: u32, group: u32, book: &dyn Book) -> Hash {
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/levels-leaf/v3"));
    h.update(side.to_le_bytes());
    h.update(group.to_le_bytes());
    for price in group * GROUP..(group + 1) * GROUP {
        let orders = book.level(side, price);
        h.update((orders.len() as u32).to_le_bytes());
        h.update(queue_root(side, price, orders));
    }
    h.finalize().into()
}

/// Format 2's account leaf (unchanged). `balance(a)` = (net_lots, cash_ticks).
pub fn accounts_leaf(group: u32, balance: &dyn Fn(u32) -> (i64, i64)) -> Hash {
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/accounts-leaf/v2"));
    h.update(group.to_le_bytes());
    for a in group * GROUP..(group + 1) * GROUP {
        let (lots, cash) = balance(a);
        h.update(lots.to_le_bytes());
        h.update(cash.to_le_bytes());
    }
    h.finalize().into()
}

/// Format 2's state-tree node and RFC 6962 tree (unchanged).
pub fn state_node(left: &Hash, right: &Hash) -> Hash {
    sha(&[&domain("amoeba/tensor/merkle-node/v2"), left, right])
}
pub fn state_tree(leaves: &[Hash]) -> Hash {
    if leaves.is_empty() {
        return sha(&[&domain("amoeba/tensor/merkle-empty/v2")]);
    }
    if leaves.len() == 1 {
        return leaves[0];
    }
    let split = 1usize << (usize::BITS - 1 - (leaves.len() - 1).leading_zeros());
    state_node(&state_tree(&leaves[..split]), &state_tree(&leaves[split..]))
}

/// The market's header fields.
pub struct Header {
    pub market: u32,
    pub executed: u64,
    pub digest: Hash,
    pub live: u32,
}

pub fn market_root(head: &Header, balance: &dyn Fn(u32) -> (i64, i64), book: &dyn Book) -> Hash {
    let accounts: Vec<Hash> = (0..ACCOUNTS / GROUP)
        .map(|g| accounts_leaf(g, balance))
        .collect();
    let bids: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(0, g, book))
        .collect();
    let asks: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(1, g, book))
        .collect();
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/market-state/v3"));
    h.update(head.market.to_le_bytes());
    h.update(head.executed.to_le_bytes());
    h.update(head.digest);
    for v in [TICKS, ORDERS, ACCOUNTS, GROUP, head.live] {
        h.update(v.to_le_bytes());
    }
    h.update(state_tree(&accounts));
    h.update(state_tree(&bids));
    h.update(state_tree(&asks));
    h.finalize().into()
}

/// The audit path of chunk `index` among `digests`, leaf first.
pub fn queue_path(index: usize, digests: &[Hash]) -> Vec<Hash> {
    if digests.len() == 1 {
        return Vec::new();
    }
    let split = 1usize << (usize::BITS - 1 - (digests.len() - 1).leading_zeros());
    if index < split {
        let mut p = queue_path(index, &digests[..split]);
        p.push(queue_tree(&digests[split..]));
        p
    } else {
        let mut p = queue_path(index - split, &digests[split..]);
        p.push(queue_tree(&digests[..split]));
        p
    }
}

/// The queue root from one chunk's digest and its path.
pub fn queue_from_path(digest: Hash, index: usize, count: usize, path: &[Hash]) -> Option<Hash> {
    if count == 1 {
        return path.is_empty().then_some(digest);
    }
    let (last, rest) = path.split_last()?;
    let split = 1usize << (usize::BITS - 1 - (count - 1).leading_zeros());
    if index < split {
        Some(queue_node(
            &queue_from_path(digest, index, split, rest)?,
            last,
        ))
    } else {
        Some(queue_node(
            last,
            &queue_from_path(digest, index - split, count - split, rest)?,
        ))
    }
}

/// Proves that `records` is chunk `chunk` of a level with `count` orders whose
/// queue root is `root`: the order at rank r is record r % 32 of chunk r / 32.
pub fn verify_chunk(
    side: u32,
    price: u32,
    chunk: u32,
    count: u32,
    records: &[Record],
    path: &[Hash],
    root: &Hash,
) -> bool {
    let chunks = (count as usize).div_ceil(CHUNK);
    let want = (count as usize)
        .saturating_sub(CHUNK * chunk as usize)
        .min(CHUNK);
    if (chunk as usize) >= chunks || records.len() != want {
        return false;
    }
    let d = chunk_digest(side, price, chunk, records);
    queue_from_path(d, chunk as usize, chunks, path).as_ref() == Some(root)
}

/// A book held as a map, for the vectors and tests.
#[derive(Default, Clone)]
pub struct MapBook(pub std::collections::BTreeMap<(u32, u32), Vec<Record>>);
impl Book for MapBook {
    fn level(&self, side: u32, price: u32) -> &[Record] {
        self.0
            .get(&(side, price))
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }
}

/// The hand-specified examples (same as `tests/chunked_levels_model.py`'s).
pub fn book_of(depths: &[((u32, u32), u32)]) -> MapBook {
    let mut book = MapBook::default();
    let mut pos = 1u64;
    for &((side, price), count) in depths {
        let v = (0..count as u64)
            .map(|i| (pos + i, 1 + ((pos + i) % 7) as u32, 10 + i as u32))
            .collect();
        book.0.insert((side, price), v);
        pos += count as u64;
    }
    book
}

/// `NAME hex` rows, sorted by name: `vectors/chunked-levels-v3.txt`.
pub fn vectors() -> Vec<(String, Hash)> {
    let stream = sha(&[b"stream"]);
    let mut out = vec![
        (
            "CHUNK_ONE".to_string(),
            chunk_digest(1, 513, 0, &[(1, 1, 3)]),
        ),
        ("QUEUE_EMPTY".to_string(), queue_root(1, 513, &[])),
    ];
    for n in [1u32, 31, 32, 33, 64, 65, 2000, 4096] {
        let b = book_of(&[((1, 513), n)]);
        out.push((format!("QUEUE_{n}"), queue_root(1, 513, b.level(1, 513))));
    }
    let none = |_: u32| (0i64, 0i64);
    let head = |market, executed| Header {
        market,
        executed,
        digest: stream,
        live: 0,
    };
    let empty = MapBook::default();
    out.push((
        "MARKET_GENESIS".into(),
        market_root(&head(0, 0), &none, &empty),
    ));
    let mut two = MapBook::default();
    two.0.insert((1, 100), vec![(1, 1, 3), (2, 2, 4)]);
    out.push((
        "MARKET_TWO_ASKS".into(),
        market_root(
            &Header {
                live: 2,
                ..head(0, 2)
            },
            &none,
            &two,
        ),
    ));
    let deep = book_of(&[
        ((1, 513), 2000),
        ((0, 512), 65),
        ((1, 520), 32),
        ((0, 3), 1),
    ]);
    let bal = |a: u32| match a {
        1 => (-3, 300),
        2 => (3, -300),
        _ => (0, 0),
    };
    out.push((
        "MARKET_DEEP".into(),
        market_root(
            &Header {
                live: 2098,
                ..head(3, 2100)
            },
            &bal,
            &deep,
        ),
    ));
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Format B's market root with chunked levels (label b2): format B's fields
/// (b1: format 2's without the digest) over the v3 level leaves.
pub fn market_root_b2(
    market: u32,
    executed: u64,
    live: u32,
    balance: &dyn Fn(u32) -> (i64, i64),
    book: &dyn Book,
) -> Hash {
    let accounts: Vec<Hash> = (0..ACCOUNTS / GROUP)
        .map(|g| accounts_leaf(g, balance))
        .collect();
    let bids: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(0, g, book))
        .collect();
    let asks: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(1, g, book))
        .collect();
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/market-state/b2"));
    h.update(market.to_le_bytes());
    h.update(executed.to_le_bytes());
    for v in [TICKS, ORDERS, ACCOUNTS, GROUP, live] {
        h.update(v.to_le_bytes());
    }
    h.update(state_tree(&accounts));
    h.update(state_tree(&bids));
    h.update(state_tree(&asks));
    h.finalize().into()
}

/// Format B's state root over a b2 market root (label b2).
pub fn state_root_b2(genesis: &Hash, market: &Hash, authority: &Hash) -> Hash {
    sha(&[
        &domain("amoeba/tensor/auth-state/b2"),
        genesis,
        market,
        authority,
    ])
}

/// `NAME hex` rows, sorted: `vectors/chunked-levels-b2.txt`.
pub fn vectors_b2() -> Vec<(String, Hash)> {
    let none = |_: u32| (0i64, 0i64);
    let mut two = MapBook::default();
    two.0.insert((1, 100), vec![(1, 1, 3), (2, 2, 4)]);
    let deep = book_of(&[
        ((1, 513), 2000),
        ((0, 512), 65),
        ((1, 520), 32),
        ((0, 3), 1),
    ]);
    let bal = |a: u32| match a {
        1 => (-3, 300),
        2 => (3, -300),
        _ => (0, 0),
    };
    let deep_root = market_root_b2(3, 2100, 2098, &bal, &deep);
    let mut out = vec![
        (
            "MARKET_B2_GENESIS".to_string(),
            market_root_b2(0, 0, 0, &none, &MapBook::default()),
        ),
        (
            "MARKET_B2_TWO_ASKS".to_string(),
            market_root_b2(0, 2, 2, &none, &two),
        ),
        ("MARKET_B2_DEEP".to_string(), deep_root),
        (
            "STATE_B2_DEEP".to_string(),
            state_root_b2(&[0xA5; 32], &deep_root, &sha(&[b"authority"])),
        ),
    ];
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

// ---- Chunked levels with collateral: market-state/c2 ----------------------------
// Collateral's header (market-state/c1:
// with the market's total collateral, over the 32-byte account rows of
// accounts-leaf/c1) over chunked levels' v3 level leaves. The state root keeps
// b2's label. The single-switch forms (b1, b2, c1) are unchanged.

/// Collateral's account leaf (accounts-leaf/c1): `row(a)` = (net_lots, collateral,
/// sent, received).
pub fn accounts_leaf_c1(group: u32, row: &dyn Fn(u32) -> (i64, i64, u64, u64)) -> Hash {
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/accounts-leaf/c1"));
    h.update(group.to_le_bytes());
    for a in group * GROUP..(group + 1) * GROUP {
        let (lots, collateral, sent, received) = row(a);
        h.update(lots.to_le_bytes());
        h.update(collateral.to_le_bytes());
        h.update(sent.to_le_bytes());
        h.update(received.to_le_bytes());
    }
    h.finalize().into()
}

/// Format B's market root with chunked levels and collateral (label c2).
pub fn market_root_c2(
    market: u32,
    executed: u64,
    total_collateral: u64,
    live: u32,
    row: &dyn Fn(u32) -> (i64, i64, u64, u64),
    book: &dyn Book,
) -> Hash {
    let accounts: Vec<Hash> = (0..ACCOUNTS / GROUP)
        .map(|g| accounts_leaf_c1(g, row))
        .collect();
    let bids: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(0, g, book))
        .collect();
    let asks: Vec<Hash> = (0..TICKS / GROUP)
        .map(|g| levels_leaf(1, g, book))
        .collect();
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/market-state/c2"));
    h.update(market.to_le_bytes());
    h.update(executed.to_le_bytes());
    h.update(total_collateral.to_le_bytes());
    for v in [TICKS, ORDERS, ACCOUNTS, GROUP, live] {
        h.update(v.to_le_bytes());
    }
    h.update(state_tree(&accounts));
    h.update(state_tree(&bids));
    h.update(state_tree(&asks));
    h.finalize().into()
}

/// `NAME hex` rows, sorted: `vectors/chunked-levels-c2.txt` (the Python model's
/// `examples_c2`, tests/vectors/chunked-levels-c2.json, holds the same values).
pub fn vectors_c2() -> Vec<(String, Hash)> {
    let none = |_: u32| (0i64, 0i64, 0u64, 0u64);
    let funded = |a: u32| match a {
        1 | 2 => (0, 1_000_000_000, 0, 0),
        _ => (0, 0, 0, 0),
    };
    let mut two = MapBook::default();
    two.0.insert((1, 100), vec![(1, 1, 3), (2, 2, 4)]);
    let deep = book_of(&[
        ((1, 513), 2000),
        ((0, 512), 65),
        ((1, 520), 32),
        ((0, 3), 1),
    ]);
    let rows = |a: u32| match a {
        1 => (-3, 1_000_000_300, 5, 7),
        2 => (3, 999_999_700, 0, 1_000),
        _ => (0, 0, 0, 0),
    };
    let deep_root = market_root_c2(3, 2100, 2_000_000_000, 2098, &rows, &deep);
    let mut out = vec![
        (
            "MARKET_C2_GENESIS".to_string(),
            market_root_c2(0, 0, 0, 0, &none, &MapBook::default()),
        ),
        (
            "MARKET_C2_TWO_ASKS".to_string(),
            market_root_c2(0, 2, 2_000_000_000, 2, &funded, &two),
        ),
        ("MARKET_C2_DEEP".to_string(), deep_root),
        (
            "STATE_C2_DEEP".to_string(),
            state_root_b2(&[0xA5; 32], &deep_root, &sha(&[b"authority"])),
        ),
    ];
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
