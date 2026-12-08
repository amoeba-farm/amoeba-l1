//! Chunked levels with collateral (format B, label c2;
//! tensor/release/docs/state-commitments.md): `vectors/chunked-levels-c2.txt`
//! equals `levels::vectors_c2()`; the Python model (tests/chunked_levels_model.py
//! `examples_c2`) checks the same file. New file; no earlier vector changed.
use tensor_model::levels::*;

fn hex(h: &Hash) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}
const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/chunked-levels-c2.txt");
fn text() -> String {
    vectors_c2()
        .into_iter()
        .map(|(k, v)| format!("{k} {}\n", hex(&v)))
        .collect()
}

#[test]
fn vectors_c2_match() {
    let file = std::fs::read_to_string(PATH).expect("vectors/chunked-levels-c2.txt");
    assert_eq!(file, text());
}

/// Writes the file once (run with --ignored); never used to change it.
#[test]
#[ignore]
fn write_vectors_c2() {
    assert!(
        std::fs::metadata(PATH).is_err(),
        "the vector file exists: never regenerated"
    );
    std::fs::write(PATH, text()).unwrap();
}

#[test]
fn c2_is_not_b2_and_binds_the_rows_and_total() {
    let none = |_: u32| (0i64, 0i64, 0u64, 0u64);
    let zero = |_: u32| (0i64, 0i64);
    let mut two = MapBook::default();
    two.0.insert((1, 100), vec![(1, 1, 3), (2, 2, 4)]);
    let c2 = market_root_c2(0, 2, 0, 2, &none, &two);
    assert_ne!(c2, market_root_b2(0, 2, 2, &zero, &two));
    assert_ne!(c2, market_root_c2(0, 2, 1, 2, &none, &two));
    let received = |a: u32| if a == 5 { (0, 0, 0, 1) } else { (0, 0, 0, 0) };
    assert_ne!(c2, market_root_c2(0, 2, 0, 2, &received, &two));
}
