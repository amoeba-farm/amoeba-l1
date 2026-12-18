//! The time a node carries (specification §2). Whole UTC seconds since 1970.
//!
//! Time is leader-stamped: the leader puts a
//! time on a node, and a voter refuses one that goes backwards or strays from
//! its own clock. The tolerance is a genesis parameter the owner sets; no
//! value is chosen here.

/// Whether a voter whose own clock reads `local` accepts a node stamped
/// `proposed` on a parent stamped `parent`. Equal to the parent is allowed:
/// several nodes may fall in one second.
pub fn acceptable(parent: u64, proposed: u64, local: u64, tolerance: u64) -> bool {
    proposed >= parent && proposed.abs_diff(local) <= tolerance
}

/// What a leader whose own clock reads `local` stamps on a node whose parent
/// is stamped `parent`: its own clock, or the parent's time when a parent
/// stamped ahead has not been caught up with yet.
pub fn stamp(parent: u64, local: u64) -> u64 {
    parent.max(local)
}

pub use ameba_oracle_heads::time::{
    first_weekly_expiry, is_weekly_expiry, next_weekly_expiry, WEEK,
};

/// One day of node time.
pub const DAY: u64 = 86_400;

/// The settlement window's length in calendar days (seven calendar days,
/// not business days). Heads counts
/// `settlement_business_days` UTC business days back instead (5 on every
/// board; weekends skipped), which is 7 calendar days only when the expiry
/// falls on a Monday to Friday at midnight (`tensor/release/docs/markets.md`, "Settlement"
/// §6.1).
pub const SETTLEMENT_WINDOW_DAYS: u64 = 7;

/// The start of the settlement window that ends at `end`: seven calendar
/// days of node time before it. The oracle list uses it for the freeze (the
/// window before expiry) and for the freeze level's window (the one before
/// the freeze), the two places Heads calls `settlement_window_start`.
pub fn settlement_window_start(end: u64) -> u64 {
    end.saturating_sub(SETTLEMENT_WINDOW_DAYS * DAY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settlement_window_is_seven_calendar_days() {
        // 2026-11-01 00:00 UTC, a Sunday: Heads' five business days go back
        // to Monday 26 October (6 days); the L1 goes back 7, to Sunday 25.
        let sunday = 1_793_491_200;
        assert_eq!(settlement_window_start(sunday), sunday - 7 * DAY);
        assert_eq!(
            ameba_oracle_heads::time::settlement_window_start(sunday, 5),
            sunday - 6 * DAY
        );
        // 2027-04-01 00:00 UTC, a Thursday: both are 7 days.
        let thursday = 1_806_537_600;
        assert_eq!(settlement_window_start(thursday), thursday - 7 * DAY);
        assert_eq!(
            ameba_oracle_heads::time::settlement_window_start(thursday, 5),
            thursday - 7 * DAY
        );
        // A Saturday expiry (2026-10-31): Heads 5 days, the L1 7.
        let saturday = sunday - DAY;
        assert_eq!(settlement_window_start(saturday), saturday - 7 * DAY);
        assert_eq!(
            ameba_oracle_heads::time::settlement_window_start(saturday, 5),
            saturday - 5 * DAY
        );
        assert_eq!(settlement_window_start(3 * DAY), 0, "never below zero");
    }

    #[test]
    fn a_node_may_not_go_back_or_stray() {
        assert!(acceptable(100, 100, 100, 0));
        assert!(acceptable(100, 105, 103, 2));
        assert!(!acceptable(100, 99, 99, 5), "earlier than its parent");
        assert!(!acceptable(100, 106, 103, 2), "ahead of the voter's clock");
        assert!(!acceptable(100, 100, 103, 2), "behind the voter's clock");
    }

    #[test]
    fn an_honest_stamp_on_an_accepted_parent_is_accepted() {
        // A parent stamped as far ahead as the tolerance lets a leader lean.
        let (tolerance, then) = (3, 1_000);
        let parent = then + tolerance;
        assert!(acceptable(990, parent, then, tolerance));
        // The next leader's and every voter's clock moved on by the same
        // second; clocks that agree accept the honest stamp.
        for later in then..then + 10 {
            let proposed = stamp(parent, later);
            assert!(proposed >= parent);
            assert!(acceptable(parent, proposed, later, tolerance));
        }
    }
}
