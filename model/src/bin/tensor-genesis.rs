//! The test network's committee, from its lists
//! (`tensor/release/docs/oracle.md`, section 2): runs the
//! ordered log and writes the committee of the staking list's latest
//! configuration in the form `tests/runtime_setup.py` takes (keys and
//! weights in committee order). A validator the lists do not list is not in
//! it. Public keys only.
//!
//! tensor-genesis --log LOG --out COMMITTEE.json
use tensor_model::service::{Log, Service};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let log =
        Log::from_bytes(&std::fs::read(get("--log").expect("--log LOG")).expect("read the log"))
            .expect("a log");
    let s = Service::run(&log).unwrap_or_else(|e| panic!("the lists refused a node: {e}"));
    let Some(c) = s.committee() else {
        eprintln!("no configuration: the lists list no committee");
        std::process::exit(2);
    };
    let largest = c.members.iter().map(|m| m.weight).max().unwrap_or(0);
    let share = if c.total == 0 {
        0
    } else {
        u128::from(largest) * 10_000 / u128::from(c.total)
    };
    let members: Vec<String> = c
        .members
        .iter()
        .map(|m| {
            format!(
                "    {{\"validator\": \"{}\", \"public_key\": \"{}\", \"weight\": {}}}",
                hex(&m.validator.0),
                hex(&m.root),
                m.weight
            )
        })
        .collect();
    let json = format!(
        "{{\n  \"source\": \"tensor-genesis: the staking list's configuration at position {}\",\n  \"configuration_position\": {},\n  \"total\": {},\n  \"largest_share_bps\": {},\n  \"validators\": [\n{}\n  ]\n}}\n",
        c.position,
        c.position,
        c.total,
        share,
        members.join(",\n")
    );
    std::fs::write(get("--out").expect("--out FILE"), json).expect("write");
    println!(
        "{{\"members\":{},\"total\":{},\"largest_share_bps\":{},\"position\":{}}}",
        c.members.len(),
        c.total,
        share,
        c.position
    );
}
