//! TEST ONLY: the test sequencer's log as the events accounts submit
//! (`order::ticks_of_log`): one line a tick, `CLOCK_MS SUBMISSION...` (borsh,
//! hex), for the rig's runner to hand to the four list services
//! (`tensor/release/docs/oracle.md`, section 4).
//!
//! tensor-list-ticks --log LOG --out FILE
use tensor_model::order::{hex, ticks_of_log};
use tensor_model::service::Log;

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
    let ticks = ticks_of_log(&log);
    let text: String = ticks
        .iter()
        .map(|(clock, subs)| {
            let mut l = clock.to_string();
            for s in subs {
                l.push(' ');
                l.push_str(&hex(&borsh::to_vec(s).expect("an event serializes")));
            }
            l + "\n"
        })
        .collect();
    std::fs::write(get("--out").expect("--out FILE"), text).expect("write");
    println!("{{\"ticks\":{},\"test_only\":true}}", ticks.len());
}
