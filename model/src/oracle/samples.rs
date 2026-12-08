//! A contract's levels from fixed samples.
//!
//! Each contract has ten fixed instants: five evenly spaced over its freeze
//! level's window `[freeze_window, freeze]` and five over its settlement
//! window `[freeze, expiry]`, the last of each at its window's end
//! ([`instants`]). A sample is the source's level at its instant: the latest
//! print the contract admits with a source time at or before it, latest by
//! source time and then by the observation's value and reset, unless past its own reset (an LTA
//! price, which is in effect at its source time). A level is the median of
//! its window's samples, so how often a page is captured cannot move it.
//!
//! A head keeps, per board slot, the print deciding each instant so far. A
//! print the contract admits ([`admitted`]: committed before the expiry, its
//! window ended and every challenge ruled by the contract's cutoff K,
//! standing) takes every instant at or after its source time whose deciding
//! print is earlier ([`print`]). The latest is a maximum, so the order claims
//! finalize in never matters, and a claim that never prints moves nothing. A
//! sample is final once nothing the contract may admit is open: settlement
//! waits for those (`Samples::waiting`), and a claim ruled after K never
//! counts.
use crate::oracle::records::{
    Board, Claim, ClaimStatus, Head, Sample, Samples, SAMPLES, WINDOW_SAMPLES,
};
use crate::oracle::{Error, Res};

/// The instants of a contract: five from `freeze_window` to `freeze`, five
/// from `freeze` to `expiry`, the last of each at its window's end.
pub fn instants(freeze_window: u64, freeze: u64, expiry: u64) -> [u64; SAMPLES] {
    core::array::from_fn(|j| {
        let (start, end, k) = if j < WINDOW_SAMPLES {
            (freeze_window, freeze, j)
        } else {
            (freeze, expiry, j - WINDOW_SAMPLES)
        };
        start + end.saturating_sub(start) * (k as u64 + 1) / WINDOW_SAMPLES as u64
    })
}

fn slot_instants(board: &Board, i: usize) -> [u64; SAMPLES] {
    let s = &board.slots[i];
    instants(s.freeze_window_ts, s.freeze_ts, s.expiry_ts)
}

/// Slot `i` is open and the head's view of it is on its contract.
fn open(board: &Board, head: &Head, i: usize) -> bool {
    let slot = &board.slots[i];
    slot.open() && head.captures[i].period == slot.period
}

/// A print's level at `at`: its value, unless past its own reset (0: none).
fn level(value: u64, reset: u64, at: u64) -> u64 {
    if reset == 0 || at < reset {
        value
    } else {
        0
    }
}

/// Whether `claim` is the head's latest observation. Claim sequence and
/// arrival order cannot change which observation wins a tie in source time.
pub fn latest(head: &Head, claim: &Claim) -> bool {
    (
        claim.source_ts,
        claim.value,
        claim.lta.next_reset_ts,
        claim.origin,
        claim.lta.effective_from_ts,
        claim.lta.floor,
        claim.lta.ceiling,
    ) > (
        head.value_source_ts,
        head.value,
        head.lta.next_reset_ts,
        head.origin,
        head.lta.effective_from_ts,
        head.lta.floor,
        head.lta.ceiling,
    )
}

/// A slot starts on the contract the head first sees there (on its sync):
/// every instant from the head's latest print then (every print syncs the
/// head first, and a contract lists no later than its first instant, so that
/// print decides every instant from the listing on), waiting for every claim
/// revealed and still open then: the contract may admit them.
pub fn restart(board: &Board, head: &mut Head, i: usize) {
    let at = slot_instants(board, i);
    let printed = head.value_source_ts != 0;
    let origin = if printed { head.origin } else { [0; 32] };
    let s = &mut head.samples[i];
    s.at.clear();
    s.at.extend(at.iter().map(|&tau| {
        if !printed || head.value_source_ts > tau {
            Sample::default()
        } else {
            Sample {
                source_ts: head.value_source_ts,
                reset: head.lta.next_reset_ts,
                value: head.value,
            }
        }
    }));
    s.origin = origin;
    s.freeze_origin = origin;
    s.restart_reveals = head.reveals;
    s.waiting =
        u16::try_from(head.reveals.saturating_sub(head.finalized_reveals)).unwrap_or(u16::MAX);
}

/// Whether slot `i`'s contract admits `claim`, on facts that do not change
/// after its cutoff K.
pub fn admitted(board: &Board, i: usize, claim: &Claim) -> bool {
    let slot = &board.slots[i];
    claim.status == ClaimStatus::Revealed
        && claim.commit_ts < slot.expiry_ts
        && claim.window_end_ts <= slot.cutoff_ts
        && claim.ruled()
        && !claim.won()
        && claim.last_ruled_ts() <= slot.cutoff_ts
}

/// The slots that count `claim` as waited for now: revealed before the slot
/// started and open, or revealed since and admitted. [`track`] compares them
/// before and after a change.
pub fn admissions(
    board: &Board,
    head: &Head,
    claim: &Claim,
) -> [bool; crate::oracle::records::RING] {
    core::array::from_fn(|i| {
        open(board, head, i)
            && claim.status == ClaimStatus::Revealed
            && (claim.reveal_index < head.samples[i].restart_reveals || admitted(board, i, claim))
    })
}

/// Moves what each slot waits for from `before` ([`admissions`] before the
/// change) to now.
pub fn track(
    board: &Board,
    head: &mut Head,
    before: [bool; crate::oracle::records::RING],
    claim: &Claim,
) -> Res<()> {
    let after = admissions(board, head, claim);
    for (i, s) in head.samples.iter_mut().enumerate() {
        if before[i] && !after[i] {
            s.waiting = s.waiting.saturating_sub(1);
        } else if after[i] && !before[i] {
            s.waiting = s.waiting.checked_add(1).ok_or(Error("overflow"))?;
        }
    }
    Ok(())
}

/// A standing claim prints (the head synced, the claim still `Revealed`):
/// each open contract that admits it takes it at every instant at or after
/// its source time whose deciding print is earlier.
pub fn print(board: &Board, head: &mut Head, claim: &Claim) {
    let key = (claim.source_ts, claim.value, claim.lta.next_reset_ts);
    for i in 0..board.slots.len() {
        if !open(board, head, i) || !admitted(board, i, claim) {
            continue;
        }
        let at = slot_instants(board, i);
        let s = &mut head.samples[i];
        for (j, (&tau, sample)) in at.iter().zip(s.at.iter_mut()).enumerate() {
            if tau < claim.source_ts {
                continue;
            }
            let held = (sample.source_ts, sample.value, sample.reset);
            let origin = match j {
                _ if j == WINDOW_SAMPLES - 1 => Some(s.freeze_origin),
                _ if j == SAMPLES - 1 => Some(s.origin),
                _ => None,
            };
            let takes = match key.cmp(&held) {
                core::cmp::Ordering::Greater => true,
                core::cmp::Ordering::Equal => origin.is_some_and(|o| claim.origin > o),
                core::cmp::Ordering::Less => false,
            };
            if !takes {
                continue;
            }
            *sample = Sample {
                source_ts: claim.source_ts,
                reset: claim.lta.next_reset_ts,
                value: claim.value,
            };
            if j == WINDOW_SAMPLES - 1 {
                s.freeze_origin = claim.origin;
            }
            if j == SAMPLES - 1 {
                s.origin = claim.origin;
            }
        }
    }
}

/// A slot's `(level, freeze level)` once nothing more can be admitted: the
/// medians of the samples of each window that have a level.
pub fn levels(s: &Samples, instants: &[u64; SAMPLES]) -> (Option<u64>, Option<u64>) {
    let values: Vec<u64> =
        s.at.iter()
            .zip(instants)
            .map(|(s, &at)| level(s.value, s.reset, at))
            .collect();
    let median = |w: &[u64]| {
        let mut v: Vec<u64> = w.iter().copied().filter(|v| *v > 0).collect();
        ameba_oracle_heads::median::median_u64(&mut v)
    };
    let split = values.len().min(WINDOW_SAMPLES);
    (median(&values[split..]), median(&values[..split]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::records::{Capture, Challenge, Lta, Ruling, Slot, RING, SLOT_ACCUMULATING};

    const DAY: u64 = 86_400;

    /// A board with one open contract in slot 0: freeze window from day 10,
    /// freeze day 20, expiry day 30, cutoff day 31.
    fn board() -> Board {
        let mut slots = vec![Slot::default(); RING];
        slots[0] = Slot {
            period: crate::oracle::keys::Key([7; 32]),
            listing_ts: DAY,
            freeze_ts: 20 * DAY,
            expiry_ts: 30 * DAY,
            status: SLOT_ACCUMULATING,
            freeze_window_ts: 10 * DAY,
            cutoff_ts: 31 * DAY,
            gen: 1,
            ..Slot::default()
        };
        Board {
            slots,
            ..Board::default()
        }
    }

    fn claim(seq: u32, value: u64, source_ts: u64, reset: u64) -> Claim {
        Claim {
            status: ClaimStatus::Revealed,
            seq,
            value,
            source_ts,
            commit_ts: source_ts,
            window_end_ts: source_ts + DAY,
            lta: Lta {
                effective_from_ts: if reset == 0 { 0 } else { source_ts },
                next_reset_ts: reset,
                ..Lta::default()
            },
            origin: [seq as u8; 32],
            ..Claim::default()
        }
    }

    /// A head on the board's contract, its slot started from a print of
    /// `value` on day 5.
    fn head(b: &Board, value: u64) -> Head {
        let mut h = Head {
            value,
            value_source_ts: 5 * DAY,
            reveals: 1,
            finalized_reveals: 1,
            captures: vec![Capture::default(); RING],
            samples: vec![Samples::default(); RING],
            ..Head::default()
        };
        h.captures[0].period = b.slots[0].period;
        restart(b, &mut h, 0);
        h
    }

    fn values(h: &Head) -> Vec<u64> {
        h.samples[0].at.iter().map(|s| s.value).collect()
    }

    #[test]
    fn instants_end_each_window() {
        let at = instants(10 * DAY, 20 * DAY, 30 * DAY);
        assert_eq!(at[0], 12 * DAY);
        assert_eq!(at[WINDOW_SAMPLES - 1], 20 * DAY);
        assert_eq!(at[WINDOW_SAMPLES], 22 * DAY);
        assert_eq!(at[SAMPLES - 1], 30 * DAY);
    }

    /// LTA: a print is the level from its source time until its own reset,
    /// after which it is none; an identical recapture changes nothing.
    #[test]
    fn an_lta_print_lapses_at_its_reset() {
        let b = board();
        for recapture in [false, true] {
            let mut h = head(&b, 500);
            print(&b, &mut h, &claim(1, 580, 23 * DAY, 27 * DAY));
            if recapture {
                print(&b, &mut h, &claim(2, 580, 24 * DAY, 27 * DAY));
            }
            assert_eq!(values(&h)[..6], [500; 6]);
            // Settlement instants: days 22 (500), 24 and 26 (580), 28 and
            // 30 (none).
            assert_eq!(
                levels(&h.samples[0], &slot_instants(&b, 0)),
                (Some(580), Some(500))
            );
        }
    }

    /// The samples are the same in every order the prints come in, an earlier
    /// observation arriving after a later one included; equal source times
    /// go by the observation's value and reset.
    #[test]
    fn every_order_of_prints_gives_the_same_samples() {
        let b = board();
        let prints = [
            claim(1, 100, 13 * DAY, 0),
            claim(2, 200, 21 * DAY, 0),
            claim(3, 300, 21 * DAY, 0),
            claim(4, 400, 26 * DAY, 0),
            claim(5, 150, 11 * DAY, 0),
        ];
        let mut first: Option<Samples> = None;
        let mut order: Vec<usize> = (0..prints.len()).collect();
        let mut c = [0usize; 5];
        let mut check = |order: &[usize]| {
            let mut h = head(&b, 50);
            for &n in order {
                print(&b, &mut h, &prints[n]);
            }
            match &first {
                None => first = Some(h.samples[0].clone()),
                Some(f) => assert_eq!(f, &h.samples[0]),
            }
        };
        // Every permutation of five (Heap's algorithm).
        check(&order);
        let mut i = 0;
        while i < order.len() {
            if c[i] < i {
                order.swap(if i % 2 == 0 { 0 } else { c[i] }, i);
                check(&order);
                c[i] += 1;
                i = 0;
            } else {
                c[i] = 0;
                i += 1;
            }
        }
        let s = first.unwrap();
        let v: Vec<u64> = s.at.iter().map(|x| x.value).collect();
        // Freeze window 12, 14, 16, 18, 20; settlement 22, 24, 26, 28, 30.
        assert_eq!(v, [150, 100, 100, 100, 100, 300, 300, 400, 400, 400]);
        assert_eq!((s.origin, s.freeze_origin), ([4; 32], [1; 32]));
    }

    /// A claim the contract does not admit (committed at the expiry) prints
    /// for nothing in it.
    #[test]
    fn only_admitted_prints_decide_samples() {
        let b = board();
        let mut h = head(&b, 50);
        let mut late = claim(1, 900, 29 * DAY, 0);
        late.commit_ts = 30 * DAY;
        print(&b, &mut h, &late);
        assert_eq!(values(&h), [50; 10]);
    }

    #[test]
    fn replay_cannot_replace_a_same_second_observation() {
        let b = board();
        for reversed in [false, true] {
            let mut h = head(&b, 50);
            let low = claim(100, 100, 23 * DAY, 0);
            let high = claim(1, 200, 23 * DAY, 0);
            for c in if reversed {
                [&high, &low]
            } else {
                [&low, &high]
            } {
                print(&b, &mut h, c);
            }
            assert_eq!(h.samples[0].at[SAMPLES - 1].value, 200);
            let before = h.samples[0].clone();
            let mut replay = low.clone();
            replay.seq = u32::MAX;
            print(&b, &mut h, &replay);
            assert_eq!(h.samples[0], before);
        }
    }

    #[test]
    fn equal_observations_order_origins_and_resets_without_claim_sequence() {
        let b = board();
        let mut h = head(&b, 50);
        let mut low = claim(20, 200, 15 * DAY, 25 * DAY);
        low.origin = [1; 32];
        let mut high = low.clone();
        high.seq = 1;
        high.origin = [2; 32];
        print(&b, &mut h, &high);
        print(&b, &mut h, &low);
        assert_eq!(h.samples[0].freeze_origin, [2; 32]);
        assert_eq!(h.samples[0].origin, [2; 32]);
        // The raw observation survives its reset; its level does not. A
        // later reset wins even where both observations' levels would be zero.
        let mut later_reset = low;
        later_reset.lta.next_reset_ts = 27 * DAY;
        print(&b, &mut h, &later_reset);
        assert_eq!(h.samples[0].at[SAMPLES - 1].reset, 27 * DAY);
        assert_eq!(h.samples[0].origin, [1; 32]);
        assert_eq!(
            levels(&h.samples[0], &slot_instants(&b, 0)),
            (Some(200), Some(200))
        );
    }

    fn ruled(ruling: Ruling, ts: u64) -> Challenge {
        Challenge {
            ruling,
            ruled_ts: ts,
            ..Challenge::default()
        }
    }

    /// Admission is decided on facts as of the cutoff: committed after the
    /// expiry, its window ending after K, a challenge pending or ruled after
    /// K, or a winning challenge: out.
    #[test]
    fn admission_follows_the_cutoff() {
        let b = board();
        let ok = claim(1, 1, 25 * DAY, 0);
        assert!(admitted(&b, 0, &ok));
        let mut c = ok.clone();
        c.commit_ts = 30 * DAY;
        assert!(!admitted(&b, 0, &c), "committed at the expiry");
        let mut c = ok.clone();
        c.window_end_ts = 31 * DAY + 1;
        assert!(!admitted(&b, 0, &c), "window past K");
        let mut c = ok.clone();
        c.challenges = vec![ruled(Ruling::Pending, 0)];
        assert!(!admitted(&b, 0, &c), "unruled");
        c.challenges = vec![ruled(Ruling::Lost, 31 * DAY)];
        assert!(admitted(&b, 0, &c), "ruled at K");
        c.challenges = vec![ruled(Ruling::Lost, 31 * DAY + 1)];
        assert!(!admitted(&b, 0, &c), "ruled after K");
        c.challenges = vec![ruled(Ruling::Won, 26 * DAY)];
        assert!(!admitted(&b, 0, &c), "fallen");
    }

    /// A slot starting with claims revealed and open waits for every one of
    /// them, admitted or not, until each finalizes; later reveals count
    /// while admitted.
    #[test]
    fn a_slot_waits_for_the_claims_open_when_it_started() {
        let b = board();
        let mut h = Head {
            reveals: 3,
            finalized_reveals: 1,
            captures: vec![Capture::default(); RING],
            samples: vec![Samples::default(); RING],
            ..Head::default()
        };
        h.captures[0].period = b.slots[0].period;
        restart(&b, &mut h, 0);
        assert_eq!(h.samples[0].waiting, 2);
        assert_eq!(values(&h), [0; 10], "no print: no level");
        let mut early = claim(1, 1, 3 * DAY, 0);
        early.reveal_index = 2;
        early.commit_ts = 40 * DAY; // admitted nowhere, still waited for
        let before = admissions(&b, &h, &early);
        assert!(before[0]);
        early.status = ClaimStatus::Stood;
        track(&b, &mut h, before, &early).unwrap();
        assert_eq!(h.samples[0].waiting, 1);
        let mut later = claim(2, 1, 25 * DAY, 0);
        later.reveal_index = 3;
        track(&b, &mut h, [false; RING], &later).unwrap();
        assert_eq!(h.samples[0].waiting, 2);
    }
}
