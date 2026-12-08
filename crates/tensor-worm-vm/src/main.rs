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
            "usage: tensor-worm-vm {verify <image>|run <image> [options]|dump-vectors <path>}",
        ))
    }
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
