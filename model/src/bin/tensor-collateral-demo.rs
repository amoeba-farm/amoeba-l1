//! The collateral rulebook's rows for the runtime's demo
//! (`collateral::runtime_case`), in the format of
//! `vectors/collateral-runtime-v1.txt`, for a settle value and market terms
//! the vector file does not hold (the runner's `--oracle-service` with the
//! reference profile's `--terms collateral`). TEST TOOL: no key material.
//!
//! tensor-collateral-demo --case NAME --rounds R --g0 G0 --g1 G1 --value V
//!     --terms LO,VPT,K
use tensor_model::collateral;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
            .unwrap_or_else(|| panic!("{name} required"))
    };
    let num = |name: &str| -> u64 { get(name).parse().expect("a number") };
    let t: Vec<u64> = get("--terms")
        .split(',')
        .map(|x| x.parse().expect("a number"))
        .collect();
    assert_eq!(t.len(), 3, "--terms LO,VPT,K");
    let mut terms = collateral::runtime_terms();
    terms.lo_value = t[0];
    terms.value_per_tick = t[1];
    terms.k = t[2];
    print!(
        "{}",
        collateral::runtime_case(
            &get("--case"),
            num("--rounds") as u32,
            num("--g0"),
            num("--g1"),
            num("--value"),
            terms
        )
    );
}
