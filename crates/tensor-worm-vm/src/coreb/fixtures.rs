//! Shared scenario builders for the Core B tests and the WVMCB001 differential bundle.
use super::{
    market::{CbMarket, CbOrder},
    registry::{owner_id, Bank, Funded},
    wire::{self, Register, Request, OBJECT_IMAGE},
};
use crate::{
    abi::{code_hash, weights_hash, OrderIntent, WormHeader},
    isa::{Assembler, Op::*},
    Hash,
};

pub const CHAIN: Hash = [0x5a; 32];
/// The slot minimum of the test stake parameters (10,000 AMBA in atoms).
pub const MIN: u64 = super::registry::TEST_STAKE.min_slot_stake;
pub const MARKET: u32 = 3;

/// A program that copies the given 48-byte intent records from its weights into scratch
/// and emits them in order, then returns `intents.len()`. Optionally stores the tick
/// into state bytes 0..8 first (state must then be at least 8 bytes).
pub fn emitter(intents: &[OrderIntent], store_tick: bool) -> (Vec<u8>, Vec<u8>) {
    let mut a = Assembler::default();
    a.constant(4, 0x4000_0000).constant(6, 0xc000_0000);
    if store_tick {
        a.constant(7, 0x8000_0000).store(St64, 7, 3, 0);
    }
    for (i, _) in intents.iter().enumerate() {
        for k in 0..6 {
            let off = (48 * i + 8 * k) as i32;
            a.load(Ld64, 5, 4, off).store(St64, 6, 5, off);
        }
        a.constant(8, 0xc000_0000 + 48 * i as i64).emit(8);
    }
    a.constant(0, intents.len() as i64);
    let code = a.halt().bytes();
    let weights = intents.iter().flat_map(|i| i.to_bytes()).collect();
    (code, weights)
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub worm_id: u64,
    pub tier: u8,
    pub stake: u64,
    pub max_position_notional: u64,
    pub max_drawdown_bps: u16,
    pub state_len: u32,
    pub peak: i64,
    pub active: u8,
}
impl Spec {
    pub fn new(worm_id: u64) -> Self {
        Self {
            worm_id,
            tier: 1,
            stake: MIN,
            // The cap at the minimum: one USDC of notional per whole AMBA.
            max_position_notional: (MIN / super::registry::AMBA) * super::registry::USDC,
            max_drawdown_bps: 10_000,
            state_len: 8,
            peak: 0,
            active: 1,
        }
    }
}

pub fn image(spec: &Spec, owner_slot: u32, code: &[u8], weights: &[u8]) -> Vec<u8> {
    let h = WormHeader {
        worm_id: spec.worm_id,
        owner_account: owner_id(&CHAIN, MARKET, owner_slot),
        staked_amba: spec.stake,
        bytecode_hash: code_hash(code),
        weights_hash: weights_hash(weights),
        max_position_notional: spec.max_position_notional,
        max_drawdown_bps: spec.max_drawdown_bps,
        tier: spec.tier,
        active: spec.active,
        code_len: code.len() as u32,
        weights_len: weights.len() as u32,
        state_len: spec.state_len,
        peak_equity: spec.peak,
        reserved: [0; 8],
    };
    [h.to_bytes().as_slice(), code, weights].concat()
}

/// A program that faults every time (a load past its 8 state bytes: FAULT_MEM_OOB).
pub fn faulting() -> Vec<u8> {
    let mut a = Assembler::default();
    a.constant(4, 0x8000_0000).load(Ld64, 5, 4, 1000);
    a.halt().bytes()
}

pub fn parts(object: u32, bytes: &[u8], owner_slot: u32) -> Vec<Request> {
    wire::split(object, bytes, CHAIN, MARKET, owner_slot)
}

/// A bank and market with owners funded and sub-accounts allocated.
pub struct World {
    pub bank: Bank,
    pub market: CbMarket,
}
impl World {
    pub fn new() -> Self {
        Self {
            bank: Bank::new(CHAIN, MARKET, 1024, 64),
            market: CbMarket {
                market: MARKET,
                executed: 100,
                accounts: Default::default(),
                book: Vec::new(),
                order_capacity: 4096,
                house: None,
            },
        }
    }
    pub fn fund(&mut self, owner: u32, amba: u64) {
        self.bank.set_funds(owner, amba);
    }
    pub fn allocate(&mut self, sub: u32, owner: u32, collateral: i64) {
        self.bank.allocations.insert(sub, owner);
        self.market.accounts.insert(
            sub,
            Funded {
                net_lots: 0,
                collateral,
            },
        );
    }
    pub fn row(&self, account: u32) -> Funded {
        self.market
            .accounts
            .get(&account)
            .copied()
            .unwrap_or_default()
    }
    pub fn upload(&mut self, object: u32, bytes: &[u8], owner: u32) -> Hash {
        let ps = parts(object, bytes, owner);
        for p in &ps {
            let part = wire::parse_part(&p.to_bytes()).unwrap();
            self.bank.upload(part).unwrap();
        }
        ps[0].id()
    }
    /// Upload and register a worm emitting `intents` every tick.
    pub fn worm(
        &mut self,
        spec: Spec,
        owner: u32,
        sub: u32,
        intents: &[OrderIntent],
    ) -> Result<(), super::registry::Refusal> {
        let (code, weights) = emitter(intents, spec.state_len >= 8);
        let mut spec = spec;
        spec.peak = self
            .bank
            .kind
            .equity(self.row(sub), self.bank.mark)
            .unwrap_or(0);
        let img = image(&spec, owner, &code, &weights);
        let head = self.upload(OBJECT_IMAGE, &img, owner);
        let live = self.market.book.iter().filter(|o| o.account == sub).count() as u32;
        let row = self.row(sub);
        self.bank
            .register(
                owner,
                &Register {
                    head,
                    sub_account: sub,
                },
                row,
                live,
            )
            .map(|_| ())
    }
    /// Rest an ordinary order at the next position.
    pub fn rest(&mut self, account: u32, side: u8, tick: u16, lots: u32) -> u64 {
        self.market.executed += 1;
        let position = self.market.executed;
        self.market.book.push(CbOrder {
            position,
            account,
            side,
            tick,
            remaining: lots,
        });
        position
    }
}
impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}
