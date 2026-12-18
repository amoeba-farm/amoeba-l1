//! The Rust rulebook (`src/unified.rs`) standing in for the unified engine's
//! host harness (the unified contract, section 5):
//! it reads `AMUNIF01` events and writes `AMUNIFR1` outcomes and checkpoints,
//! so `traffic/unified_fuzz.py --engine` compares the two references (this and
//! `traffic/oracle.py`'s `UnifiedBook`) on every stream before the engine core
//! exists. Not an engine: nothing runs it but that comparison.
//!
//!   unified_engine IN OUT
use std::io::Write;

use sha2::{Digest, Sha256};
use tensor_model::unified::{Config, Engine, Entry, Kind, Tx, CREDIT_NONE, DIRECTORY, SECTIONS};

const ACCOUNTS: u32 = 1024;
const ORDERS: usize = 4096;

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let out = &self.data[self.at..self.at + n];
        self.at += n;
        out
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().expect("4 bytes"))
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().expect("8 bytes"))
    }
}

fn checkpoint(e: &Engine, watch: u32, out: &mut Vec<u8>) {
    let live = e.live_sections();
    out.extend(e.executed.to_le_bytes());
    out.extend(0xFu32.to_le_bytes()); // the rulebook keeps nothing incrementally: its checks hold by construction
    out.extend((live.len() as u32).to_le_bytes());
    out.extend(e.executed.to_le_bytes());
    out.extend((e.total_usdc as u64).to_le_bytes());
    out.extend((e.total_amba as u64).to_le_bytes());
    out.extend((e.directory.len() as u32).to_le_bytes());
    for d in &e.directory {
        for w in [d.market, d.kind as u32, if d.live { 1 } else { 2 }, d.slot] {
            out.extend(w.to_le_bytes());
        }
    }
    for s in live {
        let orders = s.orders();
        out.extend(s.market.to_le_bytes());
        out.extend((s.kind as u32).to_le_bytes());
        out.extend(s.executed.to_le_bytes());
        out.extend((orders.len() as u32).to_le_bytes());
        out.extend((s.phase as u32).to_le_bytes());
        out.extend(s.product.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(s.expiry.to_le_bytes());
        for w in s.terms {
            out.extend(w.to_le_bytes());
        }
        for w in [s.roll_lots, s.roll_ticks] {
            out.extend((w as u64).to_le_bytes());
            out.extend(((w >> 64) as u64).to_le_bytes());
        }
        out.extend(s.rolls.to_le_bytes());
        for w in [s.record.n, s.record.value, s.record.k, s.record.s] {
            out.extend(w.to_le_bytes());
        }
        out.extend(u32::from(s.record.source).to_le_bytes());
        out.extend(0u32.to_le_bytes());
        let owner = if s.kind == Kind::Spot && !e.config.spot_house {
            CREDIT_NONE
        } else {
            s.credit_owner
        };
        out.extend(owner.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        for w in [
            s.credit_limit,
            s.short_d,
            s.short_r,
            s.oracle_in,
            s.oracle_out,
        ] {
            out.extend(w.to_le_bytes());
        }
        if e.config.spot_house {
            for w in [s.target, s.reference, s.ref_n, s.ref_t] {
                out.extend(w.to_le_bytes());
            }
            out.extend(u32::from(s.frozen).to_le_bytes());
            out.extend(0u32.to_le_bytes());
        }
        for a in 0..watch {
            out.extend(s.position(a).to_le_bytes());
            for w in s.sums(a) {
                out.extend((w as i64).to_le_bytes());
            }
        }
        for (side, price, o) in orders {
            out.extend(u32::from(side).to_le_bytes());
            out.extend(price.to_le_bytes());
            out.extend(o.position.to_le_bytes());
            out.extend(o.account.to_le_bytes());
            out.extend(o.remaining.to_le_bytes());
        }
    }
    for a in 0..watch {
        let r = e.rows[a as usize];
        let (hu, ha) = e.holds(a);
        out.extend(r.usdc.to_le_bytes());
        out.extend(r.amba.to_le_bytes());
        for w in [r.usdc_received, r.usdc_sent, r.amba_received, r.amba_sent] {
            out.extend(w.to_le_bytes());
        }
        out.extend((hu as i64).to_le_bytes());
        out.extend((ha as i64).to_le_bytes());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 3, "unified_engine IN OUT");
    let data = std::fs::read(&args[1]).expect("the input");
    let mut r = Reader { data: &data, at: 0 };
    // AMUNIFH1: AMUNIF01 with contract 21's switch on (the spot house), its
    // output AMUNIFRH: each section's house words after its oracle words.
    let magic = r.take(8).to_vec();
    assert!(
        magic == b"AMUNIF01" || magic == b"AMUNIFH1",
        "not AMUNIF01 or AMUNIFH1"
    );
    let house = magic == b"AMUNIFH1";
    let faucet = r.u32() != 0;
    let mut e = Engine::new(Config {
        accounts: ACCOUNTS,
        orders: ORDERS,
        sections: SECTIONS,
        directory: DIRECTORY,
        faucet,
        spot_house: house,
    });
    let roots = r.u32();
    for a in 0..roots {
        let (usdc, amba) = (r.u64(), r.u64());
        e.genesis(a, usdc as i64, amba as i64);
    }
    let (watch, every, count) = (r.u32(), r.u32(), r.u32());
    let mut out = if house {
        b"AMUNIFRH".to_vec()
    } else {
        b"AMUNIFR1".to_vec()
    };
    checkpoint(&e, watch, &mut out);
    let mut domain = [0u8; 32];
    domain[..27].copy_from_slice(b"amoeba/tensor/event-leaf/b1");
    for i in 0..count {
        let entry = match r.u32() {
            0 => Entry::Request,
            1 => Entry::Import,
            2 => Entry::Place,
            other => panic!("entry {other}"),
        };
        r.u32();
        let tx = Tx {
            version: r.u8(),
            op: r.u8(),
            side: r.u8(),
            flags: r.u8(),
            market: r.u32(),
            account: r.u32(),
            price: r.u32(),
            qty: r.u32(),
            pad: r.u32(),
            nonce: r.u64(),
            target: r.u64(),
            reserved: [r.u64(), r.u64(), r.u64()],
        };
        let o = e.apply(entry, &tx);
        let mut head = Vec::with_capacity(32);
        head.extend(o.position.to_le_bytes());
        head.extend([o.status, o.reason, 0, 0]);
        for w in [o.fills, o.filled, o.rested] {
            head.extend(w.to_le_bytes());
        }
        head.extend(o.notional.to_le_bytes());
        let mut h = Sha256::new();
        h.update(domain);
        h.update([0u8; 32]);
        for f in &e.fills {
            h.update(f.maker_position.to_le_bytes());
            for w in [f.maker_account, f.price, f.qty, 0] {
                h.update(w.to_le_bytes());
            }
        }
        h.update(&head);
        out.extend(&head);
        out.extend(h.finalize());
        if (every != 0 && (i + 1) % every == 0) || i + 1 == count {
            checkpoint(&e, watch, &mut out);
        }
    }
    std::fs::File::create(&args[2])
        .and_then(|mut f| f.write_all(&out))
        .expect("the output");
}
