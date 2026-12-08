//! The chunked-level state root (format B, label v3) against its vectors, the
//! Python model and the A100's own roots.

use std::path::Path;
use tensor_model::levels::*;

fn hex(h: &Hash) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}
fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// `vectors/chunked-levels-v3.txt` equals `levels::vectors()`. The same file is
/// compared with the Python model's examples by `tests/chunked_levels_model.py`.
#[test]
fn vectors_match() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/chunked-levels-v3.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let want: Vec<(String, String)> = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut f = l.split_whitespace();
            (f.next().unwrap().to_string(), f.next().unwrap().to_string())
        })
        .collect();
    let got: Vec<(String, String)> = vectors().into_iter().map(|(k, v)| (k, hex(&v))).collect();
    assert_eq!(got, want);
}

/// `vectors/chunked-levels-b2.txt` (format B's market and state roots, label
/// b2) equals `levels::vectors_b2()`; the Python model checks the same file.
#[test]
fn vectors_b2_match() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/chunked-levels-b2.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let want: Vec<String> = text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_string)
        .collect();
    let got: Vec<String> = vectors_b2()
        .into_iter()
        .map(|(k, v)| format!("{k} {}", hex(&v)))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn chunk_boundaries_and_labels() {
    // 32 orders are one chunk: the queue root is that chunk's digest
    let b = book_of(&[((0, 7), 32)]);
    assert_eq!(
        queue_root(0, 7, b.level(0, 7)),
        chunk_digest(0, 7, 0, b.level(0, 7))
    );
    // 33 orders: two chunks under one queue node
    let b = book_of(&[((0, 7), 33)]);
    let l = b.level(0, 7);
    let two = queue_node(
        &chunk_digest(0, 7, 0, &l[..32]),
        &chunk_digest(0, 7, 1, &l[32..]),
    );
    assert_eq!(queue_root(0, 7, l), two);
    // the index is bound: the same records as chunk 0 and chunk 1 differ
    assert_ne!(
        chunk_digest(0, 7, 0, &l[..1]),
        chunk_digest(0, 7, 1, &l[..1])
    );
    // the side and the price are bound
    assert_ne!(
        chunk_digest(0, 7, 0, &l[..1]),
        chunk_digest(1, 7, 0, &l[..1])
    );
    assert_ne!(
        chunk_digest(0, 7, 0, &l[..1]),
        chunk_digest(0, 8, 0, &l[..1])
    );
    assert_eq!(queue_root(0, 7, &[]), [0u8; 32]);
}

#[test]
fn every_order_has_a_short_proof() {
    for n in [1u32, 31, 32, 33, 100, 2000, 4096] {
        let b = book_of(&[((1, 513), n)]);
        let l = b.level(1, 513);
        let root = queue_root(1, 513, l);
        let digests: Vec<Hash> = l
            .chunks(CHUNK)
            .enumerate()
            .map(|(c, r)| chunk_digest(1, 513, c as u32, r))
            .collect();
        let depth = (digests.len() as f64).log2().ceil() as usize;
        for c in 0..digests.len() {
            let path = queue_path(c, &digests);
            assert!(path.len() <= depth);
            let recs = &l[c * CHUNK..(c * CHUNK + CHUNK).min(l.len())];
            assert!(verify_chunk(1, 513, c as u32, n, recs, &path, &root));
            if c > 0 {
                assert!(!verify_chunk(1, 513, c as u32 - 1, n, recs, &path, &root));
            }
            assert!(!verify_chunk(
                1,
                513,
                c as u32,
                n,
                &recs[..recs.len() - 1],
                &path,
                &root
            ));
        }
        assert!(depth <= 7);
    }
}

struct Cell {
    label: String,
    head: Header,
    balances: std::collections::BTreeMap<u32, (i64, i64)>,
    book: MapBook,
    root: Vec<u8>,
}

fn read_card(path: &Path) -> Vec<Cell> {
    let mut cells = Vec::new();
    let mut cur: Option<Cell> = None;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "cell" => {
                cur = Some(Cell {
                    label: f[1].into(),
                    head: Header {
                        market: 0,
                        executed: 0,
                        digest: [0; 32],
                        live: 0,
                    },
                    balances: Default::default(),
                    book: MapBook::default(),
                    root: vec![],
                })
            }
            "head" => {
                let c = cur.as_mut().unwrap();
                c.head = Header {
                    market: f[1].parse().unwrap(),
                    executed: f[2].parse().unwrap(),
                    digest: unhex(f[3]).try_into().unwrap(),
                    live: f[4].parse().unwrap(),
                };
            }
            "bal" => {
                cur.as_mut().unwrap().balances.insert(
                    f[1].parse().unwrap(),
                    (f[2].parse().unwrap(), f[3].parse().unwrap()),
                );
            }
            "ord" => {
                let k = (f[1].parse().unwrap(), f[2].parse().unwrap());
                let r = (
                    f[3].parse().unwrap(),
                    f[4].parse().unwrap(),
                    f[5].parse().unwrap(),
                );
                cur.as_mut().unwrap().book.0.entry(k).or_default().push(r);
            }
            "root" => cur.as_mut().unwrap().root = unhex(f[1]),
            "end" => cells.push(cur.take().unwrap()),
            _ => panic!("bad row {line}"),
        }
    }
    cells
}

/// The roots the A100 computed (ns_root4, equal to its one-thread reference)
/// for real end-of-step books, recomputed here.
#[test]
fn card_roots_match() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/vectors/chunked-levels-v3-card.txt");
    let cells = read_card(&path);
    assert!(!cells.is_empty());
    for c in &cells {
        let bal = |a: u32| c.balances.get(&a).copied().unwrap_or((0, 0));
        let got = market_root(&c.head, &bal, &c.book);
        assert_eq!(got.to_vec(), c.root, "card cell {}", c.label);
    }
}

/// Raw card dumps (node_stages_gpu.py NSK_DUMP: card root, reference root,
/// MarketState bytes), when CHUNKED_DUMPS names a folder of them. Not a vector:
/// the dumps stay in the build cache.
#[test]
fn card_dumps_match_when_given() {
    let Ok(dir) = std::env::var("CHUNKED_DUMPS") else {
        eprintln!("SKIPPED: CHUNKED_DUMPS not set");
        return;
    };
    let mut n = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        let raw = std::fs::read(&path).unwrap();
        let (card, refr, s) = (&raw[..32], &raw[32..64], &raw[64..]);
        let u32_at = |o: usize| u32::from_le_bytes(s[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
        let (levels, orders, accounts) = (
            64usize,
            64 + 16 * TICKS as usize,
            64 + 16 * TICKS as usize + 24 * ORDERS as usize,
        );
        let head = Header {
            market: u32_at(40),
            executed: u64_at(32),
            digest: s[..32].try_into().unwrap(),
            live: u32_at(48),
        };
        let mut book = MapBook::default();
        for side in 0..2u32 {
            for price in 0..TICKS {
                let mut slot = u32_at(levels + 8 * (side * TICKS + price) as usize);
                let mut v = Vec::new();
                while slot != u32::MAX {
                    let o = orders + 24 * slot as usize;
                    v.push((u64_at(o), u32_at(o + 8), u32_at(o + 12)));
                    slot = u32_at(o + 16);
                    assert!(v.len() <= ORDERS as usize);
                }
                if !v.is_empty() {
                    book.0.insert((side, price), v);
                }
            }
        }
        let bal = |a: u32| {
            let o = accounts + 16 * a as usize;
            (u64_at(o) as i64, u64_at(o + 8) as i64)
        };
        let got = market_root(&head, &bal, &book);
        assert_eq!(&got[..], card, "{}", path.display());
        assert_eq!(&got[..], refr, "{}", path.display());
        n += 1;
    }
    assert!(n > 0);
    eprintln!("card dumps: {n} match");
}
