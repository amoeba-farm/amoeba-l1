use serde_json::{json, Value};
use std::{
    env,
    ffi::OsString,
    fs,
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
};
use tensor_worm_vm::{
    abi::{OrderIntent, Side, Upload, WormAccountView, WormContext, WormHeader},
    isa::{Assembler, Op::*},
    tick::{state_leaf, Account, MarketInput, Order, Priority},
    vectors::write_bundle,
    vm,
};

fn dump() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = || io::Error::other("usage: tensor-worm-vm dump-vectors <output-path>");
    if args.next().as_deref() != Some("dump-vectors".as_ref()) {
        return Err(usage());
    }
    let path = PathBuf::from(args.next().ok_or_else(usage)?);
    if args.next().is_some() {
        return Err(usage());
    }
    let mut bytes = Vec::new();
    let count = write_bundle(&mut bytes)?;
    fs::write(&path, &bytes)?;
    println!(
        "Wrote {count} vectors ({} bytes) to {}",
        bytes.len(),
        path.display()
    );
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn validate_upload_image(path: OsString) -> io::Result<Upload> {
    read_upload(fs::File::open(path)?)
}

fn read_upload(mut reader: impl Read) -> io::Result<Upload> {
    let mut header = [0; size_of::<WormHeader>()];
    reader.read_exact(&mut header)?;
    let payload_len = WormHeader::from_bytes(&header)
        .and_then(|h| h.payload_len())
        .map_err(io::Error::other)?;
    let mut image = header.to_vec();
    image.resize(header.len() + payload_len, 0);
    reader.read_exact(&mut image[header.len()..])?;
    match reader.read_exact(&mut [0]) {
        Ok(()) => Err(io::Error::other("trailing image bytes")),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            Upload::decode(&image).map_err(io::Error::other)
        }
        Err(e) => Err(e),
    }
}

struct Scenario {
    mid: i64,
    spread: Option<i64>,
    imbalance: i64,
    position: i64,
    collateral: i64,
    ticks: u32,
}

impl Scenario {
    fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<Self> {
        let mut s = Self {
            mid: 100,
            spread: None,
            imbalance: 0,
            position: 0,
            collateral: 10000,
            ticks: 1,
        };
        while let Some(flag) = args.next() {
            let value = args
                .next()
                .ok_or_else(|| io::Error::other(format!("missing value for {flag:?}")))?;
            let value = value
                .to_str()
                .ok_or_else(|| io::Error::other("expected integer"))?;
            let invalid = |_| io::Error::other(format!("invalid integer for {flag:?}"));
            match flag.to_str() {
                Some("--mid") => s.mid = value.parse().map_err(invalid)?,
                Some("--spread") => s.spread = Some(value.parse().map_err(invalid)?),
                Some("--imbalance") => s.imbalance = value.parse().map_err(invalid)?,
                Some("--position") => s.position = value.parse().map_err(invalid)?,
                Some("--collateral") => s.collateral = value.parse().map_err(invalid)?,
                Some("--ticks") => s.ticks = value.parse().map_err(invalid)?,
                _ => return Err(io::Error::other(format!("unknown run option {flag:?}"))),
            }
        }
        Ok(s)
    }

    fn context(&self) -> io::Result<WormContext> {
        if !(-65536..=65536).contains(&self.imbalance) {
            return Err(io::Error::other("imbalance must be Q16 in -65536..65536"));
        }
        let one_sided = self.imbalance.abs() == 65536;
        let ordinary_spread = if one_sided || self.mid == 1 || self.mid == i64::MAX {
            0
        } else {
            2
        };
        let spread = self.spread.unwrap_or(ordinary_spread);
        if one_sided && spread != 0 {
            return Err(io::Error::other("one-sided book requires zero spread"));
        }
        // floor((bid + ask)/2) = mid, even for odd or crossed spreads.
        let bad_price = || io::Error::other("book price outside i64");
        let bid = self
            .mid
            .checked_sub(spread.div_euclid(2))
            .ok_or_else(bad_price)?;
        let ask = bid.checked_add(spread).ok_or_else(bad_price)?;
        let mut market = MarketInput {
            oracle_mark_price: self.mid,
            ..Default::default()
        };
        // A total of 2 * 65536 lots realizes every representable Q16 input exactly.
        for (side, price, size) in [
            (Side::Bid, bid, 65536 + self.imbalance),
            (Side::Ask, ask, 65536 - self.imbalance),
        ] {
            if size > 0 {
                market.book.push(Order {
                    account: Account::Ordinary([0; 32]),
                    id: side as u64,
                    client_id: 0,
                    side,
                    flags: 0,
                    price,
                    size,
                    priority: Priority::Opening(side as u64),
                });
            }
        }
        Ok(WormContext {
            market: market.snapshot().map_err(io::Error::other)?,
            account: WormAccountView {
                collateral: self.collateral,
                equity: self.collateral,
                position_lots: self.position,
                entry_price: if self.position == 0 { 0 } else { self.mid },
                ..Default::default()
            },
        })
    }
}

fn intent_json(i: &OrderIntent) -> Value {
    json!({"action": i.action, "side": i.side, "flags": i.flags, "_pad": i._pad,
           "client_order_id": i.client_order_id, "target_order_id": i.target_order_id,
           "price": i.price, "size": i.size, "reserved": i.reserved, "reserved_tail": hex(&i.reserved_tail)})
}

fn simulate(upload: &Upload, scenario: Scenario) -> io::Result<()> {
    let mut ctx = scenario.context()?;
    let header = upload.header();
    let mut state = vec![0; header.state_len as usize];
    let mut out = io::BufWriter::new(io::stdout().lock());
    write!(out, "{{\"ticks\":[")?;
    for tick in 1..=scenario.ticks {
        ctx.market.tick = u64::from(tick);
        let result = vm::execute(upload, &ctx, &state).map_err(io::Error::other)?;
        state = result.state;
        if tick > 1 {
            write!(out, ",")?;
        }
        serde_json::to_writer(
            &mut out,
            &json!({
                "tick": tick, "status": result.status as u8, "return_value": result.return_value,
                "units_used": result.units_used, "intents": result.intents.iter().map(intent_json).collect::<Vec<_>>(),
                "state_hex": hex(&state), "leaf_hash": hex(&state_leaf(header, &state)),
            }),
        )?;
    }
    writeln!(out, "]}}")?;
    out.flush()
}

fn command() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let command = args
        .next()
        .ok_or_else(|| io::Error::other("expected dump-vectors, verify or run"))?;
    if command == "dump-vectors" {
        return dump();
    }
    if command == "dump-coreb-wire" {
        let path = PathBuf::from(
            args.next()
                .ok_or_else(|| io::Error::other("expected path"))?,
        );
        let mut bytes = Vec::new();
        let count = tensor_worm_vm::coreb::bundle::write_wire_cases(&mut bytes)?;
        fs::write(&path, &bytes)?;
        println!("Wrote {count} WVMWIRE1 cases to {}", path.display());
        return Ok(());
    }
    if command == "coreb-image" {
        return coreb_image(args);
    }
    if command == "coreb-replay" {
        // The service gateway's worm bank (coreb/replay.rs): JSON lines on stdin and stdout.
        let stdin = io::stdin();
        return tensor_worm_vm::coreb::replay::serve(stdin.lock(), io::stdout().lock());
    }
    if command == "dump-coreb" {
        let path = PathBuf::from(
            args.next()
                .ok_or_else(|| io::Error::other("expected path"))?,
        );
        let mut bytes = Vec::new();
        let count = tensor_worm_vm::coreb::bundle::write_bundle(&mut bytes)?;
        fs::write(&path, &bytes)?;
        println!(
            "Wrote {count} WVMCB001 commands ({} bytes) to {}",
            bytes.len(),
            path.display()
        );
        return Ok(());
    }
    let path = args
        .next()
        .ok_or_else(|| io::Error::other("expected image path"))?;
    if command == "verify" && args.next().is_none() {
        let upload = validate_upload_image(path).inspect_err(|e| {
            println!("{}", json!({"ok": false, "error": e.to_string()}));
        })?;
        let h = upload.header();
        println!(
            "{}",
            json!({"ok": true, "worm_id": h.worm_id, "tier": h.tier,
            "code_len": h.code_len, "weights_len": h.weights_len, "state_len": h.state_len,
            "bytecode_hash": hex(&h.bytecode_hash), "weights_hash": hex(&h.weights_hash)})
        );
        Ok(())
    } else if command == "run" {
        simulate(&validate_upload_image(path)?, Scenario::parse(args)?)
    } else {
        Err(io::Error::other(
            "usage: tensor-worm-vm {verify <image>|run <image> [options]|dump-vectors <path>|dump-coreb <path>}",
        ))
    }
}

/// Slice 0's bench models (crates/tensor-gpu/kernels/worm_vm/worm_vm_selftest.cu `mlp_workload`,
/// `lob_mlp_workload`) as the compute a Core B quoter runs before it quotes (`coreb-image --model`): the same
/// precompile calls with the same shapes, on weights from the same generator (`fill_mlp_weights`, seeded by the worm
/// id), the logits and their softmax kept in the worm's state. Only the quoting differs: the bench sizes its quotes
/// from the model's output, the quoter emits its fixed intents (so its quotes stand while live).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    MlpT1,
    MlpT2,
    Mlp15kT2,
}

impl Model {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "mlp-t1" => Some(Self::MlpT1),
            "mlp-t2" => Some(Self::MlpT2),
            "mlp-15k-t2" => Some(Self::Mlp15kT2),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::MlpT1 => "mlp-t1",
            Self::MlpT2 => "mlp-t2",
            Self::Mlp15kT2 => "mlp-15k-t2",
        }
    }

    fn tier(self) -> u8 {
        if self == Self::MlpT1 {
            1
        } else {
            2
        }
    }

    /// The model's compute into `a`, reading its weights at `w` (an address in the weights region). Returns those
    /// weights and the state bytes the model writes (its logits, then their softmax).
    fn compute(self, a: &mut Assembler, w: i64, seed: u32) -> (Vec<u8>, u32) {
        use tensor_worm_vm::examples::{SCRATCH as T, STATE as P};
        const MATMUL: u8 = 1;
        const LUT: u8 = 2;
        const SOFTMAX: u8 = 3;
        const GELU: i64 = 1;
        const SILU: i64 = 2;
        const TANH: i64 = 4;
        let call = |a: &mut Assembler, id: u8, args: &[i64]| {
            for (r, v) in args.iter().enumerate() {
                a.constant(r as u8 + 1, *v);
            }
            a.call(id);
        };
        if self == Self::Mlp15kT2 {
            // 16 levels a side, price in ticks from mid and size, as i8 pairs at T..T+64.
            a.constant(8, 0)
                .load(Ld64, 9, 8, 64)
                .constant(10, T)
                .constant(11, 24)
                .constant(12, 2);
            for side in [112, 496] {
                a.constant(8, side).word(LoopBegin, 0, 0, 0, 16);
                a.load(Ld64, 13, 8, 0)
                    .alu(Sub, 13, 13, 9)
                    .store(St8, 10, 13, 0)
                    .load(Ld64, 13, 8, 8)
                    .store(St8, 10, 13, 1)
                    .alu(Add, 8, 8, 11)
                    .alu(Add, 10, 10, 12)
                    .word(LoopEnd, 0, 0, 0, 0);
            }
            let (w2, w3) = (128 * 64, 128 * 64 + 64 * 128);
            let (h1, h2) = (T + 64, T + 64 + 128);
            call(a, MATMUL, &[T, w, h1, 1, 128, 64, 5]);
            call(a, LUT, &[h1, 128, GELU]);
            call(a, MATMUL, &[h1, w + w2, h2, 1, 64, 128, 5]);
            call(a, LUT, &[h2, 64, SILU]);
            call(a, MATMUL, &[h2, w + w3, P, 1, 16, 64, 5]);
            call(a, SOFTMAX, &[P, P + 16, 16, 1]);
            return (bench_weights(w3 as usize + 16 * 64, seed), 16 + 2 * 16);
        }
        let large = self == Self::MlpT2;
        let (rows, hidden, scratch): (i64, i64, i64) = if large {
            (4, 64, 49152)
        } else {
            (1, 32, 16384)
        };
        let outputs = hidden / 2;
        let (input, logits) = (rows * hidden, rows * outputs);
        let second = input + hidden * hidden;
        // The hidden layer at the top of the tier's scratch, as the bench's.
        let layer = T + scratch - input;
        call(a, MATMUL, &[w, w + input, layer, rows, hidden, hidden, 4]);
        call(a, LUT, &[layer, input, if large { SILU } else { GELU }]);
        call(a, MATMUL, &[layer, w + second, P, rows, outputs, hidden, 4]);
        if !large {
            call(a, LUT, &[P, outputs, TANH]);
        }
        call(a, SOFTMAX, &[P + logits - outputs, P + logits, outputs, 1]);
        (
            bench_weights((second + hidden * outputs) as usize, seed),
            (logits + 2 * outputs) as u32,
        )
    }
}

/// worm_vm_selftest.cu `fill_mlp_weights`: int8 weights in -16..=15 from a linear congruential generator.
fn bench_weights(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 27) as i32 - 16) as u8
        })
        .collect()
}

/// The quoter's intents, `quotes` of them (1..=8): intent i places client id i + 1, a bid `i / 2` ticks under `bid`
/// for even i, an ask `i / 2` ticks over `ask` for odd i, of `lots`, with `flags`.
fn quoter_intents(
    bid: u16,
    ask: u16,
    lots: u32,
    quotes: u32,
    flags: u8,
) -> io::Result<Vec<OrderIntent>> {
    use tensor_worm_vm::coreb::market;
    if !(1..=8).contains(&quotes) {
        return Err(io::Error::other(
            "--quotes: 1..8 (the VM emits at most eight)",
        ));
    }
    (0..quotes)
        .map(|i| {
            let level = (i / 2) as u16;
            let (side, tick) = if i % 2 == 0 {
                (market::BID, bid.checked_sub(level))
            } else {
                (market::ASK, ask.checked_add(level))
            };
            let tick = tick
                .filter(|t| (1..=1022).contains(t))
                .ok_or_else(|| io::Error::other("a quote's tick is outside 1..1022"))?;
            Ok(market::place(side, i + 1, tick, lots, flags))
        })
        .collect()
}

/// The quoter's code and weights, and the state bytes its model writes (0 without one). With no model these are
/// fixtures::emitter's bytes (the card run's quoter, unchanged); with one, the model's compute runs first, its
/// weights after the intents'.
fn quoter(intents: &[OrderIntent], model: Option<Model>, seed: u32) -> (Vec<u8>, Vec<u8>, u32) {
    use tensor_worm_vm::{
        coreb::fixtures::emitter,
        examples::{SCRATCH, WEIGHTS},
    };
    let Some(model) = model else {
        let (code, weights) = emitter(intents, false);
        return (code, weights, 0);
    };
    let mut a = Assembler::default();
    let (model_weights, state) = model.compute(&mut a, WEIGHTS + 48 * intents.len() as i64, seed);
    // fixtures::emitter's emission: each 48-byte intent copied from the weights into scratch and emitted.
    a.constant(4, WEIGHTS).constant(6, SCRATCH);
    for i in 0..intents.len() {
        for k in 0..6 {
            let off = (48 * i + 8 * k) as i32;
            a.load(Ld64, 5, 4, off).store(St64, 6, 5, off);
        }
        a.constant(8, SCRATCH + 48 * i as i64).emit(8);
    }
    a.constant(0, intents.len() as i64);
    let code = a.halt().bytes();
    let weights = intents
        .iter()
        .flat_map(|i| i.to_bytes())
        .chain(model_weights)
        .collect();
    (code, weights, state)
}

/// `coreb-image OUT --chain HEX --market M --owner SLOT --worm-id N --stake ATOMS [--notional ATOMS] [--bid TICK]
/// [--ask TICK] [--lots N] [--state BYTES] [--tier T] [--weights-bytes N] [--peak ATOMS] [--model NAME] [--quotes N]
/// [--flags F] [--spot LO:STEP]`: a TEST worm image for Core B (the card run's two-sided quoter,
/// tensor/tests/testnet/cb/service/drive_worm_vm_card.py): every tick it places a post-only bid (client id 1) and ask
/// (client id 2) of `lots` at those ticks; a place whose client id is still live is rejected, so the quotes stand and
/// one that filled away comes back at the next tick. The header names the owner by its slot on this chain and
/// market (registry::owner_id). `--weights-bytes` pads the weights with zeros to that length (the program reads only
/// its first 96 bytes): an upload at a tier's maximum. `--peak`: the header's peak equity, which REGISTER requires to
/// equal the sub-account's marked equity at registration (its collateral when flat).
/// Latency runs (drive_worm_vm_card.py latency): `--model mlp-t1|mlp-t2|mlp-15k-t2` runs that Slice 0 bench model's
/// compute every tick before quoting (Model; the tier is the model's, the state at least what it writes);
/// `--quotes N` (default 2) quotes N levels in all, alternately bid and ask, each pair a tick further out
/// (quoter_intents); `--flags F` the intents' flags (default 1, post-only; 0: plain limits, which may cross in the
/// tick's auction). `--spot LO:STEP`: the quotes priced on a spot section's grid (tick t costs LO + t x STEP quote
/// atoms a lot; docs/worm.md 6.8) instead of Core B's t x CO_K. Every image is run once on the reference VM against a two-sided book at 300 before it is written
/// (status 0 and every intent emitted, or an error). Prints the image's fields as JSON, with that run's units.
fn coreb_image(mut args: impl Iterator<Item = OsString>) -> io::Result<()> {
    use tensor_worm_vm::{
        abi::{code_hash, weights_hash, Status, Tier},
        coreb::registry::owner_id,
        tick::POST_ONLY,
    };
    let invalid = |e: String| io::Error::other(e);
    let out = PathBuf::from(args.next().ok_or_else(|| invalid("expected OUT".into()))?);
    let (mut chain, mut market_id, mut owner, mut worm_id, mut stake) =
        (None, None, None, None, None);
    let (mut notional, mut bid, mut ask, mut lots, mut state_len) =
        (None, 295u16, 305u16, 2u32, 8u32);
    let (mut tier, mut weights_bytes, mut peak) = (None, 0usize, 0i64);
    let (mut model, mut quotes, mut flags) = (None, 2u32, POST_ONLY);
    let mut spot: Option<(i64, i64)> = None;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .and_then(|v| v.into_string().ok())
            .ok_or_else(|| invalid(format!("{flag:?} needs a value")))?;
        let num = |v: &str| {
            v.parse::<u64>()
                .map_err(|e| invalid(format!("{flag:?}: {e}")))
        };
        match flag.to_str() {
            Some("--chain") => {
                let bytes =
                    hex_bytes(&value).ok_or_else(|| invalid("--chain: 64 hex digits".into()))?;
                chain = Some(
                    <[u8; 32]>::try_from(bytes).map_err(|_| invalid("--chain: 32 bytes".into()))?,
                );
            }
            Some("--market") => market_id = Some(num(&value)? as u32),
            Some("--owner") => owner = Some(num(&value)? as u32),
            Some("--worm-id") => worm_id = Some(num(&value)?),
            Some("--stake") => stake = Some(num(&value)?),
            Some("--notional") => notional = Some(num(&value)?),
            Some("--bid") => bid = num(&value)? as u16,
            Some("--ask") => ask = num(&value)? as u16,
            Some("--lots") => lots = num(&value)? as u32,
            Some("--state") => state_len = num(&value)? as u32,
            Some("--tier") => tier = Some(num(&value)? as u8),
            Some("--weights-bytes") => weights_bytes = num(&value)? as usize,
            Some("--peak") => peak = num(&value)? as i64,
            Some("--model") => {
                model = Some(
                    Model::parse(&value)
                        .ok_or_else(|| invalid("--model: mlp-t1, mlp-t2 or mlp-15k-t2".into()))?,
                )
            }
            Some("--quotes") => quotes = num(&value)? as u32,
            Some("--flags") => flags = num(&value)? as u8,
            Some("--spot") => {
                let grid = value
                    .split_once(':')
                    .and_then(|(lo, step)| {
                        Some((lo.parse::<i64>().ok()?, step.parse::<i64>().ok()?))
                    })
                    .filter(|&(lo, step)| lo >= 0 && step > 0)
                    .ok_or_else(|| invalid("--spot: LO:STEP, LO >= 0, STEP > 0".into()))?;
                spot = Some(grid);
            }
            _ => return Err(invalid(format!("unknown flag {flag:?}"))),
        }
    }
    let tier = match (tier, model) {
        (Some(t), Some(m)) if t != m.tier() => {
            return Err(invalid(format!(
                "--tier {t}: {} is Tier {}",
                m.name(),
                m.tier()
            )))
        }
        (t, m) => t.or(m.map(Model::tier)).unwrap_or(1),
    };
    let need = |v: Option<u64>, what: &str| v.ok_or_else(|| invalid(format!("{what} is required")));
    let chain = chain.ok_or_else(|| invalid("--chain is required".into()))?;
    let market_id = need(market_id.map(u64::from), "--market")? as u32;
    let owner = need(owner.map(u64::from), "--owner")? as u32;
    let stake = need(stake, "--stake")?;
    let worm_id = need(worm_id, "--worm-id")?;
    let notional = notional.unwrap_or(
        (stake / tensor_worm_vm::coreb::registry::AMBA) * tensor_worm_vm::coreb::registry::USDC,
    );
    let mut intents = quoter_intents(bid, ask, lots, quotes, flags)?;
    if let Some((lo, step)) = spot {
        for intent in &mut intents {
            let tick = intent.price / tensor_worm_vm::coreb::registry::CO_K;
            intent.price = tick
                .checked_mul(step)
                .and_then(|p| p.checked_add(lo))
                .ok_or_else(|| invalid("--spot: a quote's price overflows".into()))?;
        }
    }
    let (code, mut weights, model_state) = quoter(&intents, model, worm_id as u32);
    let state_len = state_len.max(model_state);
    if weights_bytes > weights.len() {
        weights.resize(weights_bytes, 0);
    }
    let h = WormHeader {
        worm_id,
        owner_account: owner_id(&chain, market_id, owner),
        staked_amba: stake,
        bytecode_hash: code_hash(&code),
        weights_hash: weights_hash(&weights),
        max_position_notional: notional,
        max_drawdown_bps: 10_000,
        tier,
        active: 1,
        code_len: code.len() as u32,
        weights_len: weights.len() as u32,
        state_len,
        peak_equity: peak,
        reserved: [0; 8],
    };
    let image = [h.to_bytes().as_slice(), &code, &weights].concat();
    // Tier limits, the code's verification and one run on the reference VM, before anything is written.
    let upload = Upload::decode(&image).map_err(|e| invalid(format!("image: {e}")))?;
    let scenario = Scenario {
        mid: 300,
        spread: None,
        imbalance: 0,
        position: 0,
        collateral: 10_000,
        ticks: 1,
    };
    let run = vm::execute(&upload, &scenario.context()?, &vec![0; state_len as usize])
        .map_err(|e| invalid(format!("reference run: {e}")))?;
    if run.status != Status::Ok || run.intents.len() != intents.len() {
        return Err(invalid(format!(
            "reference run: status {:?}, {} of {} intents",
            run.status,
            run.intents.len(),
            intents.len()
        )));
    }
    fs::write(&out, &image)?;
    println!(
        "{}",
        json!({"image": out.display().to_string(), "bytes": image.len(), "worm_id": worm_id,
               "owner": owner, "stake": stake, "notional": notional, "bid": bid, "ask": ask, "lots": lots,
               "tier": tier, "code_len": code.len(), "weights_len": weights.len(),
               "model": model.map(Model::name), "quotes": quotes, "flags": flags, "state_len": state_len,
               "units": run.units_used, "budget": Tier::try_from(tier).map(Tier::budget).unwrap_or(0)})
    );
    Ok(())
}

fn hex_bytes(text: &str) -> Option<Vec<u8>> {
    text.len()
        .is_multiple_of(2)
        .then(|| {
            (0..text.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok())
                .collect()
        })
        .flatten()
}

fn main() -> ExitCode {
    match command() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoter_models_run_their_bench_compute() {
        use tensor_worm_vm::{
            abi::{code_hash, weights_hash, Status, Tier},
            coreb::fixtures::emitter,
            tick::POST_ONLY,
        };
        // No model, two quotes: the card run's quoter, byte for byte.
        let plain = quoter_intents(295, 305, 2, 2, POST_ONLY).unwrap();
        let (code, weights) = emitter(&plain, false);
        assert_eq!(quoter(&plain, None, 7), (code, weights, 0));
        assert!(
            quoter_intents(1, 305, 2, 4, 0).is_err() && quoter_intents(295, 305, 2, 9, 0).is_err()
        );
        let ctx = Scenario {
            mid: 300,
            spread: None,
            imbalance: 0,
            position: 0,
            collateral: 10_000,
            ticks: 1,
        }
        .context()
        .unwrap();
        // The models' matrix products alone (m x n x k / 64 units each): every run pays at least those.
        for (model, quotes, products) in [
            (Model::MlpT1, 4, 16 + 8),
            (Model::MlpT2, 8, 256 + 128),
            (Model::Mlp15kT2, 4, 128 + 128 + 16),
        ] {
            let intents = quoter_intents(296, 304, 2, quotes, 0).unwrap();
            let (code, weights, state_len) = quoter(&intents, Some(model), 9);
            let h = WormHeader {
                worm_id: 9,
                tier: model.tier(),
                active: 1,
                code_len: code.len() as u32,
                weights_len: weights.len() as u32,
                state_len,
                bytecode_hash: code_hash(&code),
                weights_hash: weights_hash(&weights),
                ..Default::default()
            };
            let upload =
                Upload::decode(&[h.to_bytes().as_slice(), &code, &weights].concat()).unwrap();
            let run = vm::execute(&upload, &ctx, &vec![0; state_len as usize]).unwrap();
            assert_eq!(run.status, Status::Ok, "{}", model.name());
            assert_eq!(run.intents, intents, "{}", model.name());
            let budget = Tier::try_from(model.tier()).unwrap().budget();
            assert!(
                run.units_used > products && run.units_used < budget,
                "{}",
                model.name()
            );
            // The softmax of the logits sums to about 65,535: the model wrote its state.
            assert!(run.state.iter().any(|&b| b != 0), "{}", model.name());
        }
    }

    #[test]
    fn upload_read_stops_at_header_or_first_trailing_byte() {
        let mut header = WormHeader {
            tier: 1,
            code_len: 8,
            ..Default::default()
        };
        for weights_len in [0, 32761, u32::MAX] {
            header.weights_len = weights_len;
            let mut reader = io::Cursor::new([header.to_bytes().as_slice(), &[0; 64]].concat());
            let error = read_upload(&mut reader).unwrap_err();
            let (position, message) = if weights_len == 0 {
                (161, "trailing image bytes")
            } else {
                (152, "invalid section lengths")
            };
            assert_eq!(reader.position(), position);
            assert_eq!(error.to_string(), message);
        }
    }
}
