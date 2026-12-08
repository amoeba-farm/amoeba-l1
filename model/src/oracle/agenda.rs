//! What falls due, and the oracle list doing it itself. Each step that leaves
//! something to happen later puts it on the agenda: a commit's refund, a
//! claim's and a source case's resolution, an Open head's expiry, a
//! contract's settlement. Before each node's calls the oracle list runs
//! what is due ([`crate::oracle::OracleList::tick`]): no keeper, no
//! transactions, nothing waits for a crank. Every step stays a
//! [`crate::oracle::Call`] anyone can send too.
//!
//! The agenda keeps one record per day of what falls due that day (entries
//! of fixed width, appended as they come), and one record of the days with
//! their earliest due time, so a node with nothing due reads one small
//! record and scheduling a step decodes nothing.
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::oracle::records::{ClaimStatus, Contract};
use crate::oracle::{claims, contracts, delegation, keys, sources, Oracle, OracleList, Res};

/// How long a step that isn't ready yet waits before its next try.
pub const RETRY_SECS: u64 = 60;

const DAY: u64 = 86_400;

#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Task {
    Expire {
        product: [u8; 32],
        head: u32,
    },
    RefundCommit {
        product: [u8; 32],
        head: u32,
        seq: u32,
    },
    FinalizeClaim {
        product: [u8; 32],
        head: u32,
        seq: u32,
    },
    FinalizeCase {
        product: [u8; 32],
        head: u32,
    },
    Settle {
        product: [u8; 32],
        expiry_ts: u64,
    },
}

/// The days with anything due, and the earliest due time of each.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Days {
    pub earliest: BTreeMap<u64, u64>,
}

/// Bytes of one agenda entry: due time, task kind, product, head, and the
/// claim's sequence or the contract's expiry.
const ENTRY: usize = 8 + 1 + 32 + 4 + 8;

fn encode(due: u64, task: &Task) -> [u8; ENTRY] {
    let (kind, product, head, n) = match task {
        Task::Expire { product, head } => (0u8, product, *head, 0u64),
        Task::RefundCommit { product, head, seq } => (1, product, *head, u64::from(*seq)),
        Task::FinalizeClaim { product, head, seq } => (2, product, *head, u64::from(*seq)),
        Task::FinalizeCase { product, head } => (3, product, *head, 0),
        Task::Settle { product, expiry_ts } => (4, product, 0, *expiry_ts),
    };
    let mut e = [0u8; ENTRY];
    e[..8].copy_from_slice(&due.to_le_bytes());
    e[8] = kind;
    e[9..41].copy_from_slice(product);
    e[41..45].copy_from_slice(&head.to_le_bytes());
    e[45..].copy_from_slice(&n.to_le_bytes());
    e
}

fn decode(e: &[u8]) -> Option<(u64, Task)> {
    let due = u64::from_le_bytes(e[..8].try_into().ok()?);
    let product: [u8; 32] = e[9..41].try_into().ok()?;
    let head = u32::from_le_bytes(e[41..45].try_into().ok()?);
    let n = u64::from_le_bytes(e[45..ENTRY].try_into().ok()?);
    let seq = u32::try_from(n).ok();
    let task = match e[8] {
        0 => Task::Expire { product, head },
        1 => Task::RefundCommit {
            product,
            head,
            seq: seq?,
        },
        2 => Task::FinalizeClaim {
            product,
            head,
            seq: seq?,
        },
        3 => Task::FinalizeCase { product, head },
        4 => Task::Settle {
            product,
            expiry_ts: n,
        },
        _ => return None,
    };
    Some((due, task))
}

pub fn days(list: &OracleList) -> Days {
    list.record(&keys::agenda_days())
        .and_then(|mut b| Days::deserialize(&mut b).ok())
        .unwrap_or_default()
}

/// One day's tasks, in the order they fall due.
pub fn bucket(list: &OracleList, day: u64) -> Vec<(u64, Task)> {
    let mut out: Vec<(u64, Task)> = list
        .record(&keys::agenda(day))
        .unwrap_or_default()
        .chunks_exact(ENTRY)
        .filter_map(decode)
        .collect();
    out.sort_unstable();
    out
}

/// `task` at `due`: appended to its day's entries as they are (no decoding;
/// the same entry twice is one).
pub(crate) fn schedule(o: &mut Oracle<'_>, due: u64, task: Task) -> Res<()> {
    let day = due / DAY;
    let key = keys::agenda(day);
    let entry = encode(due, &task);
    let had = o.list.record(&key).unwrap_or_default();
    if had.chunks_exact(ENTRY).any(|e| e == entry) {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(had.len() + ENTRY);
    bytes.extend_from_slice(had);
    bytes.extend_from_slice(&entry);
    o.list.put_record(key, bytes)?;
    let mut d = days(&*o.list);
    let earliest = d.earliest.entry(day).or_insert(u64::MAX);
    if due < *earliest {
        *earliest = due;
        o.put(keys::agenda_days(), &d)?;
    }
    Ok(())
}

/// Takes every task due by `now` off the agenda, in order.
fn take_due(o: &mut Oracle<'_>) -> Res<Vec<Task>> {
    let mut d = days(&*o.list);
    let due_days: Vec<u64> = d
        .earliest
        .iter()
        .filter(|(_, earliest)| **earliest <= o.now)
        .map(|(day, _)| *day)
        .collect();
    if due_days.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for day in due_days {
        let key = keys::agenda(day);
        let tasks = bucket(&*o.list, day);
        let split = tasks.partition_point(|(due, _)| *due <= o.now);
        let rest: Vec<u8> = tasks[split..]
            .iter()
            .flat_map(|(due, t)| encode(*due, t))
            .collect();
        match tasks.get(split) {
            Some((next, _)) => {
                d.earliest.insert(day, *next);
                o.list.put_record(key, rest)?;
            }
            None => {
                d.earliest.remove(&day);
                o.list.remove_record(&key);
            }
        }
        out.extend(tasks.into_iter().take(split).map(|(_, t)| t));
    }
    o.put(keys::agenda_days(), &d)?;
    Ok(out)
}

/// Whether a task that failed should try again later.
fn retry(o: &Oracle<'_>, task: &Task) -> bool {
    match task {
        Task::RefundCommit { product, head, seq } => o
            .claim(product, *head, *seq)
            .is_ok_and(|c| c.status == ClaimStatus::Committed),
        // Until it settles, as long as its period still waits for it.
        Task::Settle { product, expiry_ts } => {
            let period = contracts::period_address(product, *expiry_ts);
            o.get::<Contract>(&keys::contract(&period))
                .ok()
                .flatten()
                .is_some_and(|c| c.status != crate::oracle::records::ContractStatus::Settled)
                && o.list
                    .period_at(&period)
                    .is_some_and(|p| p.status == crate::oracle::PeriodStatus::Live)
        }
        // A claim or case that isn't ready is put back by what makes it
        // ready (a ruling, or the later window a challenge set); a head that
        // went Active never expires.
        Task::Expire { .. } | Task::FinalizeClaim { .. } | Task::FinalizeCase { .. } => false,
    }
}

fn step(o: &mut Oracle<'_>, task: &Task) -> Res<()> {
    match task {
        Task::Expire { product, head } => delegation::expire(o, product, *head),
        Task::RefundCommit { product, head, seq } => claims::refund(o, product, *head, *seq),
        Task::FinalizeClaim { product, head, seq } => claims::finalize(o, product, *head, *seq),
        Task::FinalizeCase { product, head } => sources::finalize(o, product, *head),
        Task::Settle { product, expiry_ts } => contracts::settle(o, product, *expiry_ts),
    }
}

/// Runs what is due: each task on its own (a failing one puts back only
/// itself); one not ready yet goes back on the agenda.
pub(crate) fn run(o: &mut Oracle<'_>) -> Res<usize> {
    let tasks = take_due(o)?;
    let mut done = 0;
    for task in tasks {
        let at = o.list.clone();
        match step(o, &task) {
            Ok(()) => done += 1,
            Err(_) => {
                *o.list = at;
                if retry(o, &task) {
                    schedule(o, o.now.saturating_add(RETRY_SECS), task)?;
                }
            }
        }
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_and_sort_by_due_then_task() {
        let p = [7u8; 32];
        let tasks = [
            (
                5,
                Task::Settle {
                    product: p,
                    expiry_ts: u64::MAX,
                },
            ),
            (
                5,
                Task::Expire {
                    product: p,
                    head: 3,
                },
            ),
            (
                2,
                Task::FinalizeClaim {
                    product: p,
                    head: 1,
                    seq: u32::MAX,
                },
            ),
            (
                2,
                Task::RefundCommit {
                    product: p,
                    head: 9,
                    seq: 0,
                },
            ),
            (
                9,
                Task::FinalizeCase {
                    product: p,
                    head: 0,
                },
            ),
        ];
        for (due, t) in &tasks {
            assert_eq!(decode(&encode(*due, t)), Some((*due, t.clone())));
        }
        let mut by_bytes: Vec<(u64, Task)> = tasks.to_vec();
        by_bytes.sort_unstable();
        let mut derived = tasks.to_vec();
        derived.sort();
        assert_eq!(by_bytes, derived);
        assert_eq!(
            by_bytes[0].1,
            Task::RefundCommit {
                product: p,
                head: 9,
                seq: 0
            }
        );
    }
}
