//! The runtime demo's expected rows with collateral (collateral::runtime_demo):
//! the reference values the runtime runs compare against
//! (tests/runtime_kernel_gpu.py --collateral-expect). New file; the earlier
//! vectors are unchanged.
use tensor_model::collateral::{runtime_demo, runtime_vectors};

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/vectors/collateral-runtime-v1.txt"
);

#[test]
fn runtime_vectors_match_the_file() {
    let file = std::fs::read_to_string(PATH).expect("vectors/collateral-runtime-v1.txt");
    assert!(
        file == runtime_vectors(),
        "vectors/collateral-runtime-v1.txt differs from collateral::runtime_vectors()"
    );
}

/// Writes the file once (run with --ignored); never used to change it.
#[test]
#[ignore]
fn write_runtime_vectors() {
    assert!(
        std::fs::metadata(PATH).is_err(),
        "the vector file exists: never regenerated"
    );
    std::fs::write(PATH, runtime_vectors()).unwrap();
}

#[test]
fn funded_demo_trades_and_settles_exactly() {
    let k = 2_000i64;
    let d = runtime_demo(100, 1_000_000_000_000, 1_000_000_000_000, 712_345);
    assert_eq!(d.refused, [0, 0]);
    assert_eq!(
        (d.before_close[0].net_lots, d.before_close[1].net_lots),
        (-100, 100)
    );
    assert_eq!(
        d.before_close[0].collateral,
        1_000_000_000_000 + 10 * k * 100
    );
    assert_eq!(d.s, 24_690);
    let total: i64 = d.settled.iter().map(|a| a.collateral).sum();
    assert_eq!(total, 2_000_000_000_000);
    assert!(d
        .settled
        .iter()
        .all(|a| a.collateral >= 0 && a.net_lots == 0));
}

#[test]
fn under_funded_seller_is_refused_and_the_buyer_rests() {
    let d = runtime_demo(100, 1_000_000, 1_000_000_000_000, 712_345);
    assert_eq!(d.refused, [100, 0]);
    assert_eq!(d.live_before_close, 100);
    assert_eq!(d.before_close[0].collateral, 1_000_000);
    assert_eq!(d.settled[1].collateral, 1_000_000_000_000);
}
