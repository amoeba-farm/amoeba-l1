//! Canonical, unaligned little-endian transport records.
use crate::{
    hash,
    verifier::{verify, Program},
    Error, Hash,
};

macro_rules! wire_enum {
    ($name:ident { $($variant:ident = $value:literal),+ }) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub enum $name { $($variant = $value),+ }
        impl TryFrom<u8> for $name {
            type Error = Error;
            fn try_from(raw:u8)->Result<Self, Error> {
                match raw { $($value=>Ok(Self::$variant),)+ _=>Err(concat!("invalid ",stringify!($name))) }
            }
        }
    };
}
wire_enum!(Tier { Tier1=1, Tier2=2 });
wire_enum!(Status { Ok=0, OutOfGas=1, MemOob=2, MemRo=3, OutputFull=4, Argument=5 });
wire_enum!(Action { None=0, Place=1, Cancel=2, Modify=3 });
wire_enum!(Side { Bid=0, Ask=1 });
impl Tier {
    pub fn budget(self) -> u32 {
        match self {
            Self::Tier1 => 65536,
            Self::Tier2 => 262144,
        }
    }
    pub fn weight(self) -> u64 {
        match self {
            Self::Tier1 => 1,
            Self::Tier2 => 4,
        }
    }
    pub fn scratch(self) -> usize {
        match self {
            Self::Tier1 => 16384,
            Self::Tier2 => 49152,
        }
    }
    pub fn state_limit(self) -> usize {
        match self {
            Self::Tier1 => 4096,
            Self::Tier2 => 16384,
        }
    }
    pub fn image_limit(self) -> usize {
        match self {
            Self::Tier1 => 32768,
            Self::Tier2 => 262144,
        }
    }
}

// The record macro supplies exact-width slices. Every scalar is encoded
// independently, even on hosts where the in-memory layout matches the wire.
trait Field: Sized {
    fn write(&self, dst: &mut [u8]);
    fn read(src: &[u8]) -> Self;
}
macro_rules! scalar {
    ($($ty:ty),+) => {$(impl Field for $ty {
        fn write(&self,dst:&mut [u8]) { dst.copy_from_slice(&self.to_le_bytes()); }
        fn read(src:&[u8])->Self { Self::from_le_bytes(src.try_into().unwrap()) }
    })+};
}
scalar!(u8, u16, u32, i32, u64, i64);
impl<T: Field, const N: usize> Field for [T; N] {
    fn write(&self, dst: &mut [u8]) {
        for (value, chunk) in self.iter().zip(dst.chunks_exact_mut(size_of::<T>())) {
            value.write(chunk);
        }
    }
    fn read(src: &[u8]) -> Self {
        let mut chunks = src.chunks_exact(size_of::<T>());
        std::array::from_fn(|_| T::read(chunks.next().unwrap()))
    }
}
use std::mem::{align_of, offset_of, size_of};
macro_rules! record {
    ($name:ident, $size:literal, $align:literal, { $($offset:literal $field:ident : $ty:ty),+ $(,)? }) => {
        #[repr(C, align($align))]
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        pub struct $name { $(pub $field: $ty),+ }

        const _: () = {
            assert!(size_of::<$name>() == $size && align_of::<$name>() == $align);
            $(assert!(offset_of!($name, $field) == $offset);)+
        };

        impl Field for $name {
            fn write(&self, dst: &mut [u8]) {
                $(self.$field.write(&mut dst[$offset..$offset + size_of::<$ty>()]);)+
            }
            fn read(src: &[u8]) -> Self {
                Self { $($field: <$ty>::read(&src[$offset..$offset + size_of::<$ty>()])),+ }
            }
        }
        impl $name {
            pub fn to_bytes(&self) -> [u8; $size] {
                let mut bytes = [0; $size];
                self.write(&mut bytes);
                bytes
            }
            /// Structural decoding preserves all bytes. Semantic checks occur at the protocol boundary.
            pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
                if bytes.len() != $size {
                    return Err(concat!("wrong size for ", stringify!($name)));
                }
                Ok(Self::read(bytes))
            }
        }
    };
}
record!(WormHeader, 152, 8, {
    0 worm_id: u64,
    8 owner_account: [u8; 32],
    40 staked_amba: u64,
    48 bytecode_hash: Hash,
    80 weights_hash: Hash,
    112 max_position_notional: u64,
    120 max_drawdown_bps: u16,
    122 tier: u8,
    123 active: u8,
    124 code_len: u32,
    128 weights_len: u32,
    132 state_len: u32,
    136 peak_equity: i64,
    144 reserved: [u8; 8],
});

record!(BookLevel, 24, 8, {
    0 price: i64,
    8 size: i64,
    16 order_count: u32,
    20 _pad: u32,
});

record!(TradeEntry, 24, 8, {
    0 price: i64,
    8 size: i64,
    16 side: u8,
    17 _pad: [u8; 7],
});

record!(MarketSnapshot, 1072, 8, {
    0 tick: u64,
    8 market_id: u32,
    12 reserved0: u32,
    16 block_hash: Hash,
    48 oracle_mark_price: i64,
    56 funding_rate_bps: i64,
    64 mid_price: i64,
    72 spread: i64,
    80 imbalance_q16: i64,
    88 last_trade_price: i64,
    96 last_trade_size: i64,
    104 bid_levels: u32,
    108 ask_levels: u32,
    112 bids: [BookLevel; 16],
    496 asks: [BookLevel; 16],
    880 trades: [TradeEntry; 8],
});

record!(WormAccountView, 40, 8, {
    0 collateral: i64,
    8 position_lots: i64,
    16 entry_price: i64,
    24 equity: i64,
    32 open_orders: u32,
    36 _pad: u32,
});

record!(WormContext, 1112, 8, {
    0 market: MarketSnapshot,
    1072 account: WormAccountView,
});

record!(OrderIntent, 48, 8, {
    0 action: u8,
    1 side: u8,
    2 flags: u8,
    3 _pad: u8,
    4 client_order_id: u32,
    8 target_order_id: u64,
    16 price: i64,
    24 size: i64,
    32 reserved: u64,
    40 reserved_tail: [u8; 8],
});

record!(TreeNode, 16, 4, {
    0 feature_idx: u16,
    2 flags: u16,
    4 threshold: i32,
    8 left: u16,
    10 right: u16,
    12 leaf_value: i32,
});

pub fn code_hash(code: &[u8]) -> Hash {
    hash(&[b"amoeba/tensor/worm-code/v2", code])
}
pub fn weights_hash(weights: &[u8]) -> Hash {
    hash(&[b"amoeba/tensor/worm-weights/v2", weights])
}

impl WormHeader {
    /// Validate the fixed header before allocating or reading either image section.
    pub fn payload_len(&self) -> Result<usize, Error> {
        let tier = Tier::try_from(self.tier)?;
        if self.active > 1 || self.max_drawdown_bps > 10000 || self.reserved != [0; 8] {
            return Err("invalid header");
        }
        let len = u64::from(self.code_len) + u64::from(self.weights_len);
        if self.code_len == 0
            || !self.code_len.is_multiple_of(8)
            || len > tier.image_limit() as u64
            || self.state_len as usize > tier.state_limit()
        {
            return Err("invalid section lengths");
        }
        Ok(len as usize)
    }
}

#[derive(Clone, Debug)]
pub struct Upload {
    pub(crate) header: WormHeader,
    pub(crate) program: Program,
    pub(crate) weights: Vec<u8>,
}
impl Upload {
    pub fn header(&self) -> &WormHeader {
        &self.header
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    pub fn weights(&self) -> &[u8] {
        &self.weights
    }
    pub fn decode(image: &[u8]) -> Result<Self, Error> {
        let h = WormHeader::from_bytes(image.get(..152).ok_or("missing header")?)?;
        let payload = &image[152..];
        if h.payload_len()? != payload.len() {
            return Err("invalid section lengths");
        }
        let (code, weights) = payload.split_at(h.code_len as usize);
        if code_hash(code) != h.bytecode_hash || weights_hash(weights) != h.weights_hash {
            return Err("image hash mismatch");
        }
        Ok(Self {
            header: h,
            program: verify(code)?,
            weights: weights.to_vec(),
        })
    }
}

impl MarketSnapshot {
    pub(crate) fn book_metrics(&self) -> (i64, i64, i64) {
        let bid = self.bids[0];
        let ask = self.asks[0];
        let (mid, spread) = if self.bid_levels > 0 && self.ask_levels > 0 {
            (
                ((i128::from(bid.price) + i128::from(ask.price)) / 2) as i64,
                ask.price - bid.price,
            )
        } else {
            (self.oracle_mark_price, 0)
        };
        let total =
            |levels: &[BookLevel; 16]| levels.iter().map(|l| i128::from(l.size)).sum::<i128>();
        let (b, a) = (total(&self.bids), total(&self.asks));
        let imbalance = if b + a == 0 {
            0
        } else {
            (65536 * (b - a) / (b + a)) as i64
        };
        (mid, spread, imbalance)
    }
    pub fn validate(&self) -> Result<(), Error> {
        if self.oracle_mark_price <= 0 || self.reserved0 != 0 {
            return Err("invalid snapshot header");
        }
        for (levels, count, side) in [
            (&self.bids, self.bid_levels, Side::Bid),
            (&self.asks, self.ask_levels, Side::Ask),
        ] {
            if count > 16 {
                return Err("too many displayed levels");
            }
            let (used, unused) = levels.split_at(count as usize);
            if unused.iter().any(|l| *l != BookLevel::default())
                || used.iter().any(|l| {
                    l.price <= 0
                        || l.order_count == 0
                        || i64::from(l.order_count) > l.size
                        || l._pad != 0
                })
                || used.windows(2).any(|p| match side {
                    Side::Bid => p[0].price <= p[1].price,
                    Side::Ask => p[0].price >= p[1].price,
                })
            {
                return Err("invalid book levels");
            }
        }
        let mut missing = false;
        for trade in self.trades {
            if trade == TradeEntry::default() {
                missing = true;
            } else if missing
                || trade.price <= 0
                || trade.size <= 0
                || trade.side > 1
                || trade._pad != [0; 7]
            {
                return Err("invalid trade history");
            }
        }
        if (self.last_trade_price, self.last_trade_size)
            != (self.trades[0].price, self.trades[0].size)
            || self.book_metrics() != (self.mid_price, self.spread, self.imbalance_q16)
        {
            return Err("inconsistent snapshot");
        }
        Ok(())
    }
}
impl WormContext {
    pub fn validate(&self) -> Result<(), Error> {
        if self.account._pad != 0
            || (self.account.position_lots == 0 && self.account.entry_price != 0)
        {
            return Err("invalid account view");
        }
        self.market.validate()
    }
}
