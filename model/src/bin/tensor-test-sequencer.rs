//! TEST ONLY: writes the test network's ordered log (`tensor_model::feed`),
//! the stand-in for agreement on the lists' events
//! (`tensor/release/docs/oracle.md`).
//!
//! tensor-test-sequencer --out LOG (--roots FILE | --stand-in-roots)
//!     [--scenario oracle|fallback] [--seed N] [--unapproved I,J] [--short I,J]
//!     [--profile equal|reference] [--lock l1|l2] [--participation PCT]
//!     [--terms card|collateral] [--owner-validators N]
//!
//! `--profile reference` (`tensor_model::reference`, test values): owner 20%
//! locked, users 60%, misc 20%; `--lock` l1 (locked AMBA bonds and votes; the
//! first root is the owner's validator) or l2 (it does neither; default l1);
//! `--participation` the percentage of each user's AMBA staked (default 50).
//! `--owner-validators N` (reference profile, l1): the owner's stake split
//! evenly across the first N roots (default 1; the vote totals do not change).
//! `--terms collateral`: lo_value 0, value_per_tick 200,000, k 2,000 (what
//! collateral requires) instead of the card's 700,000, 1,000, 1,000.
//!
//! `--roots`: the test validators' Falcon-512 public keys, one hex line each
//! (public keys only; no key material).
use tensor_model::feed::{self, Config, MarketTerms, Profile, Scenario};
use tensor_model::stake::LockMode;
use tensor_model::validators::ROOT_BYTES;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn list(s: &str) -> Vec<usize> {
    s.split(',')
        .filter(|x| !x.is_empty())
        .map(|x| x.parse().expect("an index"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let out = get("--out").expect("--out LOG");
    let roots: Vec<[u8; ROOT_BYTES]> = if let Some(path) = get("--roots") {
        std::fs::read_to_string(path)
            .expect("roots file")
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| hex(l.trim()).try_into().expect("an 897-byte public key"))
            .collect()
    } else if args.iter().any(|a| a == "--stand-in-roots") {
        (0..4).map(feed::stand_in_root).collect()
    } else {
        panic!("--roots FILE or --stand-in-roots");
    };
    let scenario = match get("--scenario").as_deref() {
        None | Some("oracle") => Scenario::Oracle,
        Some("fallback") => Scenario::Fallback,
        Some(other) => panic!("no scenario {other}"),
    };
    let seed = get("--seed")
        .map(|s| s.parse().expect("a seed"))
        .unwrap_or(7);
    let mut cfg = Config::new(seed, scenario, roots);
    cfg.unapproved = get("--unapproved").map(|s| list(&s)).unwrap_or_default();
    cfg.short = get("--short").map(|s| list(&s)).unwrap_or_default();
    cfg.profile = match get("--profile").as_deref() {
        None | Some("equal") => Profile::Equal,
        Some("reference") => Profile::Reference {
            lock: match get("--lock").as_deref() {
                None | Some("l1") => LockMode::BondAndVote,
                Some("l2") => LockMode::NoStake,
                Some(other) => panic!("no lock meaning {other}"),
            },
            participation_bps: get("--participation")
                .map(|p| p.parse::<u64>().expect("a percentage") * 100)
                .unwrap_or(5_000),
        },
        Some(other) => panic!("no profile {other}"),
    };
    cfg.terms = match get("--terms").as_deref() {
        None | Some("card") => MarketTerms::Card,
        Some("collateral") => MarketTerms::Collateral,
        Some(other) => panic!("no terms {other}"),
    };
    cfg.owner_validators = get("--owner-validators")
        .map(|n| n.parse().expect("a count"))
        .unwrap_or(1);
    let log = feed::test_log(&cfg).unwrap_or_else(|e| panic!("the sequencer: {e}"));
    std::fs::write(&out, log.to_bytes()).expect("write the log");
    println!(
        "{{\"log\":\"{out}\",\"entries\":{},\"scenario\":\"{:?}\",\"seed\":{seed},\"profile\":\"{:?}\",\"terms\":\"{:?}\",\"owner_validators\":{},\"test_only\":true}}",
        log.entries.len(),
        scenario,
        cfg.profile,
        cfg.terms,
        cfg.owner_validators
    );
}
