//! A period: one product's index over one fixed expiry, the record a futures
//! market settles on. The fields, their meanings and the status rules are the
//! oracle interface's (`oracle/crates/oracle-interface`, `Period`), without
//! its Solana account layout and address bump.
use crate::{Error, Res};

/// Weekly and quarter boundaries are disjoint. The validated expiry therefore
/// identifies the kind without adding a byte to existing periods or logs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeriodKind {
    Quarter,
    Weekly,
}

impl PeriodKind {
    pub fn of_expiry(expiry: u64) -> Self {
        if crate::time::is_weekly_expiry(expiry) {
            Self::Weekly
        } else {
            Self::Quarter
        }
    }

    pub(crate) fn window_start(self, end: u64) -> u64 {
        match self {
            Self::Quarter => crate::time::settlement_window_start(end),
            Self::Weekly => end.saturating_sub(crate::time::DAY),
        }
    }

    /// The date bound into this contract's listing mix commitment.
    pub(crate) fn start(self, expiry: u64) -> u64 {
        match self {
            Self::Quarter => {
                let (year, quarter) = ameba_oracle_heads::time::contract_quarter(expiry);
                ameba_oracle_heads::time::quarter_start(year, quarter)
            }
            Self::Weekly => expiry.saturating_sub(crate::time::WEEK),
        }
    }
}

/// The largest number of value decimals a period may carry (the interface's
/// `MAX_VALUE_DECIMALS`).
pub const MAX_VALUE_DECIMALS: u8 = 18;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PeriodStatus {
    /// Sources and the opening value are still being formed. Not tradable.
    Forming,
    /// The opening value is final; trading may run from `effective_listing_ts`.
    Live,
    /// The settlement value is final and immutable.
    Settled,
    /// The period will never list or settle through the ordinary path.
    Failed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Period {
    pub status: PeriodStatus,
    pub value_decimals: u8,
    pub product_id: [u8; 32],
    pub planned_listing_ts: u64,
    /// Immutable. Late formation may move effective listing, never expiry.
    pub expiry_ts: u64,
    /// Zero until Live; then at or after planned listing and before expiry.
    pub effective_listing_ts: u64,
    /// Zero before settlement, and also a valid settled value.
    pub settlement_value: u64,
    /// Zero until Settled; then at or after expiry.
    pub settled_ts: u64,
    /// Commitment to the full settlement computation. Zero until Settled.
    pub settlement_digest: [u8; 32],
}

impl Period {
    pub fn kind(&self) -> PeriodKind {
        PeriodKind::of_expiry(self.expiry_ts)
    }

    pub fn new_forming(
        product_id: [u8; 32],
        planned_listing_ts: u64,
        expiry_ts: u64,
        value_decimals: u8,
    ) -> Self {
        Self {
            status: PeriodStatus::Forming,
            value_decimals,
            product_id,
            planned_listing_ts,
            expiry_ts,
            effective_listing_ts: 0,
            settlement_value: 0,
            settled_ts: 0,
            settlement_digest: [0; 32],
        }
    }

    /// The interface's invariants for each status.
    pub fn validate(&self) -> Res<()> {
        let listed = self.effective_listing_ts >= self.planned_listing_ts
            && self.effective_listing_ts < self.expiry_ts;
        let unsettled =
            self.settlement_value == 0 && self.settled_ts == 0 && self.settlement_digest == [0; 32];
        let consistent = match self.status {
            PeriodStatus::Forming => self.effective_listing_ts == 0 && unsettled,
            PeriodStatus::Live => listed && unsettled,
            PeriodStatus::Settled => {
                listed && self.settled_ts >= self.expiry_ts && self.settlement_digest != [0; 32]
            }
            PeriodStatus::Failed => (self.effective_listing_ts == 0 || listed) && unsettled,
        };
        if !consistent
            || self.product_id == [0; 32]
            || self.planned_listing_ts >= self.expiry_ts
            || self.value_decimals > MAX_VALUE_DECIMALS
        {
            return Err(Error("invalid period"));
        }
        Ok(())
    }

    /// Live, listed and not yet expired at `now`.
    pub fn is_tradable_at(&self, now: u64) -> bool {
        self.status == PeriodStatus::Live
            && now >= self.effective_listing_ts
            && now < self.expiry_ts
    }
}
