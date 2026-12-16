//! JSON for users' calls (`crate::user`), for clients without borsh: the gateway's encoder (`tensor-oracle-svc
//! encode`) turns this into the request bytes whose digest the user's session signs, and the services' status shows
//! the oracle's state in it. The bytes are what counts: a client that does not trust the encoder decodes them again
//! (`tensor-oracle-svc decode`) or encodes them itself.
//!
//! A request: `{"chain": HEX32, "market": N, "account": N, "call": {NAME: {...}}}` for the oracle list, or
//! `"stake": {NAME: {...}}` for the staking list. Numbers may be JSON numbers or decimal strings (u64 beyond 2^53).
//! A product is its ticker ("RAMX") or 64 hex digits; an account id is `{"account": N}` or 64 hex digits.
//!
//! Oracle calls: Poke, Seal {kind, bytes}, Bounce {product, head, spec, amount}, PostHead {product, expected_head,
//! component, access_class, amount, spec, name}, Delegate / Undelegate {product, head, amount}, Sync {product, head,
//! owner}, Expire {product, head}, Commit {product, head, expected_seq, kind: "Fill"|"Update", bond, and commit_hash
//! or reveal (the hash computed here, with this account as the fetcher)}, Reveal {product, head, seq, reveal},
//! ChallengeClaim {product, head, seq, file}, ChallengeSource {product, head, file}, FinalizeClaim / RefundCommit /
//! ClaimPrize {product, head, seq}, FinalizeCase / ClaimRewards {product, head}, SettleContract / OpenValueCase
//! {product, expiry_ts}, Fund {product, amount}, RollOverPrizes {product, month}, Vote {case, yes}, VoteValue {case,
//! value}, CashOut {amount} (oracle cash back to the account's collateral on the chain), WithdrawAmba {amount} (AMBA
//! in the oracle back to the staking list, for CollectOracle). A reveal: {value, source_ts, salt, origin?, lta?: {effective_from_ts, next_reset_ts, floor, ceiling},
//! evidence?: {kind, commitment}}. A file: {bond, reason, alternative_value?, alternative_source_ts?, evidence?,
//! reason_hash?}. Staking: Stake / Unstake {amount}, Point {source: {product, head, spec}, amount}, Settle {account,
//! source}, Collect {account}, ToPool {amount} (AMBA, not staked, back to the account's free AMBA in the credit pool),
//! DepositOracle {amount} (AMBA, not staked, to the oracle for an AMBA board's bonds and funding), CollectOracle
//! {account} (AMBA the oracle paid back, credited as AMBA not staked).
use serde_json::{json, Map, Value};

use crate::oracle::calls::{commitment, File, Reveal};
use crate::oracle::records::{Claim, ClaimKind, Evidence, Head, Lta};
use crate::oracle::Call;
use crate::stake::{Event, Target};
use crate::user::{account_id, Body, UserRequest, VERSION};
use crate::{Id, Source};

type R<T> = Result<T, String>;

fn field<'a>(o: &'a Value, k: &str) -> R<&'a Value> {
    o.get(k).ok_or_else(|| format!("missing {k}"))
}

fn num(v: &Value, k: &str) -> R<u64> {
    match v {
        Value::Number(n) => n.as_u64().ok_or_else(|| format!("{k}: not a whole number")),
        Value::String(s) => s.parse().map_err(|_| format!("{k}: not a whole number")),
        _ => Err(format!("{k}: not a number")),
    }
}

fn u64_of(o: &Value, k: &str) -> R<u64> {
    num(field(o, k)?, k)
}

fn u64_or(o: &Value, k: &str, d: u64) -> R<u64> {
    o.get(k).map_or(Ok(d), |v| num(v, k))
}

fn u32_of(o: &Value, k: &str) -> R<u32> {
    u32::try_from(u64_of(o, k)?).map_err(|_| format!("{k}: too large"))
}

fn u8_of(o: &Value, k: &str) -> R<u8> {
    u8::try_from(u64_of(o, k)?).map_err(|_| format!("{k}: too large"))
}

fn hex32(v: &Value, k: &str) -> R<[u8; 32]> {
    let s = v.as_str().ok_or_else(|| format!("{k}: not hex"))?;
    let b = unhex(s).ok_or_else(|| format!("{k}: not hex"))?;
    b.try_into().map_err(|_| format!("{k}: not 32 bytes"))
}

fn hex32_of(o: &Value, k: &str) -> R<[u8; 32]> {
    hex32(field(o, k)?, k)
}

fn hex32_or_zero(o: &Value, k: &str) -> R<[u8; 32]> {
    o.get(k).map_or(Ok([0; 32]), |v| hex32(v, k))
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// A product: its ticker (letters and digits, at most 32) or 64 hex digits.
fn product(o: &Value) -> R<[u8; 32]> {
    let v = field(o, "product")?;
    let s = v.as_str().ok_or("product: not a string")?;
    if s.len() == 64 {
        return hex32(v, "product");
    }
    if s.is_empty() || s.len() > 32 || !s.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err("product: a ticker or 64 hex digits".into());
    }
    let mut p = [0u8; 32];
    p[..s.len()].copy_from_slice(s.as_bytes());
    Ok(p)
}

/// The ticker a product id holds, else its hex.
pub fn product_name(p: &[u8; 32]) -> String {
    let n = p.iter().position(|&b| b == 0).unwrap_or(32);
    if n > 0 && p[n..].iter().all(|&b| b == 0) && p[..n].iter().all(|b| b.is_ascii_alphanumeric()) {
        String::from_utf8_lossy(&p[..n]).into_owned()
    } else {
        hex(p)
    }
}

fn id(v: &Value, k: &str) -> R<Id> {
    if let Some(a) = v.get("account") {
        let a = num(a, k)?;
        return Ok(account_id(
            u32::try_from(a).map_err(|_| format!("{k}: account too large"))?,
        ));
    }
    Ok(Id(hex32(v, k)?))
}

/// An id as JSON: `{"account": N}` for a user account, else its hex.
pub fn id_json(i: &Id) -> Value {
    crate::user::user_account(i).map_or_else(|| json!(hex(&i.0)), |a| json!({ "account": a }))
}

fn evidence(o: &Value) -> R<Evidence> {
    match o.get("evidence") {
        None | Some(Value::Null) => Ok(Evidence::default()),
        Some(e) => Ok(Evidence {
            kind: u8_of(e, "kind")?,
            commitment: hex32_of(e, "commitment")?,
        }),
    }
}

fn lta(o: &Value) -> R<Lta> {
    match o.get("lta") {
        None | Some(Value::Null) => Ok(Lta::default()),
        Some(l) => Ok(Lta {
            effective_from_ts: u64_or(l, "effective_from_ts", 0)?,
            next_reset_ts: u64_or(l, "next_reset_ts", 0)?,
            floor: u64_or(l, "floor", 0)?,
            ceiling: u64_or(l, "ceiling", 0)?,
        }),
    }
}

fn reveal(v: &Value) -> R<Reveal> {
    Ok(Reveal {
        value: u64_of(v, "value")?,
        source_ts: u64_of(v, "source_ts")?,
        origin: hex32_or_zero(v, "origin")?,
        lta: lta(v)?,
        salt: hex32_of(v, "salt")?,
        evidence: evidence(v)?,
    })
}

fn file(v: &Value) -> R<File> {
    Ok(File {
        bond: u64_of(v, "bond")?,
        reason: u8_of(v, "reason")?,
        alternative_value: u64_or(v, "alternative_value", 0)?,
        alternative_source_ts: u64_or(v, "alternative_source_ts", 0)?,
        evidence: evidence(v)?,
        reason_hash: hex32_or_zero(v, "reason_hash")?,
    })
}

fn source(v: &Value) -> R<Source> {
    Ok(Source {
        product: product(v)?,
        head: u32_of(v, "head")?,
        spec: hex32_of(v, "spec")?,
    })
}

fn one(v: &Value, what: &str) -> R<(String, Value)> {
    let o: &Map<String, Value> = v
        .as_object()
        .ok_or_else(|| format!("{what}: an object with one name"))?;
    if o.len() != 1 {
        return Err(format!("{what}: an object with one name"));
    }
    let (k, a) = o.iter().next().unwrap();
    Ok((k.clone(), if a.is_null() { json!({}) } else { a.clone() }))
}

fn call(v: &Value, account: u32) -> R<Call> {
    let (name, a) = one(v, "call")?;
    let a = &a;
    Ok(match name.as_str() {
        "Poke" => Call::Poke,
        "Seal" => Call::Seal {
            kind: u8_of(a, "kind")?,
            bytes: unhex(field(a, "bytes")?.as_str().ok_or("bytes: hex")?).ok_or("bytes: hex")?,
        },
        "Bounce" => Call::Bounce {
            product: product(a)?,
            head: u32_of(a, "head")?,
            spec: hex32_of(a, "spec")?,
            amount: u64_of(a, "amount")?,
        },
        "PostHead" => Call::PostHead {
            product: product(a)?,
            expected_head: u32_of(a, "expected_head")?,
            component: u8_of(a, "component")?,
            access_class: u8_of(a, "access_class")?,
            amount: u64_of(a, "amount")?,
            spec: hex32_of(a, "spec")?,
            name: field(a, "name")?
                .as_str()
                .ok_or("name: a string")?
                .to_string(),
        },
        "Delegate" => Call::Delegate {
            product: product(a)?,
            head: u32_of(a, "head")?,
            amount: u64_of(a, "amount")?,
        },
        "Undelegate" => Call::Undelegate {
            product: product(a)?,
            head: u32_of(a, "head")?,
            amount: u64_of(a, "amount")?,
        },
        "Sync" => Call::Sync {
            product: product(a)?,
            head: u32_of(a, "head")?,
            owner: id(field(a, "owner")?, "owner")?,
        },
        "Expire" => Call::Expire {
            product: product(a)?,
            head: u32_of(a, "head")?,
        },
        "Commit" => {
            let p = product(a)?;
            let head = u32_of(a, "head")?;
            let seq = u32_of(a, "expected_seq")?;
            let commit_hash = match (a.get("commit_hash"), a.get("reveal")) {
                (Some(h), _) => hex32(h, "commit_hash")?,
                (None, Some(r)) => commitment(&p, head, seq, &account_id(account), &reveal(r)?),
                (None, None) => return Err("Commit: commit_hash or reveal".into()),
            };
            let kind = match field(a, "kind")?.as_str() {
                Some("Fill") => ClaimKind::Fill,
                Some("Update") => ClaimKind::Update,
                _ => return Err("kind: Fill or Update".into()),
            };
            Call::Commit {
                product: p,
                head,
                expected_seq: seq,
                kind,
                commit_hash,
                bond: u64_of(a, "bond")?,
            }
        }
        "Reveal" => Call::Reveal {
            product: product(a)?,
            head: u32_of(a, "head")?,
            seq: u32_of(a, "seq")?,
            reveal: reveal(field(a, "reveal")?)?,
        },
        "ChallengeClaim" => Call::ChallengeClaim {
            product: product(a)?,
            head: u32_of(a, "head")?,
            seq: u32_of(a, "seq")?,
            file: file(field(a, "file")?)?,
        },
        "ChallengeSource" => Call::ChallengeSource {
            product: product(a)?,
            head: u32_of(a, "head")?,
            file: file(field(a, "file")?)?,
        },
        "FinalizeClaim" => Call::FinalizeClaim {
            product: product(a)?,
            head: u32_of(a, "head")?,
            seq: u32_of(a, "seq")?,
        },
        "RefundCommit" => Call::RefundCommit {
            product: product(a)?,
            head: u32_of(a, "head")?,
            seq: u32_of(a, "seq")?,
        },
        "ClaimPrize" => Call::ClaimPrize {
            product: product(a)?,
            head: u32_of(a, "head")?,
            seq: u32_of(a, "seq")?,
        },
        "FinalizeCase" => Call::FinalizeCase {
            product: product(a)?,
            head: u32_of(a, "head")?,
        },
        "ClaimRewards" => Call::ClaimRewards {
            product: product(a)?,
            head: u32_of(a, "head")?,
        },
        "SettleContract" => Call::SettleContract {
            product: product(a)?,
            expiry_ts: u64_of(a, "expiry_ts")?,
        },
        "OpenValueCase" => Call::OpenValueCase {
            product: product(a)?,
            expiry_ts: u64_of(a, "expiry_ts")?,
        },
        "Fund" => Call::Fund {
            product: product(a)?,
            amount: u64_of(a, "amount")?,
        },
        "RollOverPrizes" => Call::RollOverPrizes {
            product: product(a)?,
            month: u32_of(a, "month")?,
        },
        "Vote" => Call::Vote {
            case: u64_of(a, "case")?,
            yes: field(a, "yes")?.as_bool().ok_or("yes: true or false")?,
        },
        "VoteValue" => Call::VoteValue {
            case: u64_of(a, "case")?,
            value: u64_of(a, "value")?,
        },
        // Oracle cash back to the account's collateral on the chain (tensor/release/docs/oracle.md section 8). Into the
        // oracle is the account's own cash request on the chain, not a call.
        "CashOut" => Call::CashOut {
            amount: u64_of(a, "amount")?,
        },
        // AMBA in the oracle (an AMBA board's money) back to the staking list.
        "WithdrawAmba" => Call::WithdrawAmba {
            amount: u64_of(a, "amount")?,
        },
        other => return Err(format!("no user call {other}")),
    })
}

fn stake(v: &Value) -> R<Event> {
    let (name, a) = one(v, "stake")?;
    let a = &a;
    Ok(match name.as_str() {
        "Stake" => Event::Stake {
            amount: u64_of(a, "amount")?,
        },
        "Unstake" => Event::Unstake {
            amount: u64_of(a, "amount")?,
        },
        "Point" => Event::Point {
            target: Target::Source(source(field(a, "source")?)?),
            amount: u64_of(a, "amount")?,
        },
        "Settle" => Event::Settle {
            account: id(field(a, "account")?, "account")?,
            source: source(field(a, "source")?)?,
        },
        "Collect" => Event::Collect {
            account: id(field(a, "account")?, "account")?,
        },
        "ToPool" => Event::ToPool {
            amount: u64_of(a, "amount")?,
        },
        "DepositOracle" => Event::DepositOracle {
            amount: u64_of(a, "amount")?,
        },
        "CollectOracle" => Event::CollectOracle {
            account: id(field(a, "account")?, "account")?,
        },
        other => return Err(format!("no user staking event {other}")),
    })
}

/// A request from its JSON.
pub fn request_from_json(v: &Value) -> R<UserRequest> {
    let chain = hex32_of(v, "chain")?;
    let market = u32_of(v, "market")?;
    let account = u32_of(v, "account")?;
    let body = match (v.get("call"), v.get("stake")) {
        (Some(c), None) => Body::Oracle(call(c, account)?),
        (None, Some(s)) => Body::Stake(stake(s)?),
        _ => return Err("a call or a stake event, not both".into()),
    };
    if !crate::user::allowed(&body) {
        return Err("not a user's call".into());
    }
    Ok(UserRequest {
        version: VERSION,
        chain,
        market,
        account,
        body,
    })
}

/// A claim as the services show it.
pub fn claim_json(c: &Claim) -> Value {
    json!({
        "seq": c.seq,
        "kind": format!("{:?}", c.kind),
        "status": format!("{:?}", c.status),
        "fetcher": id_json(&c.fetcher),
        "bond": c.bond,
        "value": c.value,
        "sourceTs": c.source_ts,
        "commitTs": c.commit_ts,
        "revealedTs": c.revealed_ts,
        "windowEndTs": c.window_end_ts,
        "challenges": c.challenges.len(),
    })
}

/// A head as the services show it, with its claims.
pub fn head_json(h: &Head, claims: Vec<Value>) -> Value {
    json!({
        "head": h.head_id,
        "name": h.name,
        "status": format!("{:?}", h.status),
        "component": h.component,
        "channel": h.channel,
        "accessClass": h.access_class,
        "spec": hex(&h.spec),
        "proposer": id_json(&h.proposer),
        "delegation": h.delegation,
        "delegators": h.delegators,
        "value": h.value,
        "valueSourceTs": h.value_source_ts,
        "printCount": h.print_count,
        "claimSeq": h.claim_seq,
        "openClaims": h.open_claims,
        "claims": claims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(call: Value) -> Value {
        json!({"chain": hex(&[7; 32]), "market": 1, "account": 5, "call": call})
    }

    #[test]
    fn commit_hash_from_the_reveal_is_the_rules_commitment() {
        let r = json!({"value": "123456789", "source_ts": 1796600000, "salt": hex(&[9; 32])});
        let req = request_from_json(&base(
            json!({"Commit": {"product": "RAMX", "head": 0, "expected_seq": 3,
            "kind": "Update", "bond": 10, "reveal": r}}),
        ))
        .unwrap();
        let Body::Oracle(Call::Commit {
            commit_hash,
            product,
            ..
        }) = req.body
        else {
            panic!()
        };
        let want = commitment(&product, 0, 3, &account_id(5), &reveal(&r).unwrap());
        assert_eq!(commit_hash, want);
        assert_eq!(product_name(&product), "RAMX");
    }

    #[test]
    fn every_listed_call_parses_and_others_do_not() {
        let spec = hex(&[1; 32]);
        let src = json!({"product": "RAMX", "head": 0, "spec": spec});
        let calls = [
            json!({"Poke": {}}),
            json!({"Seal": {"kind": 2, "bytes": "00ff"}}),
            json!({"PostHead": {"product": "RAMX", "expected_head": 1, "component": 0, "access_class": 0,
                "amount": 5, "spec": spec, "name": "x"}}),
            json!({"Delegate": {"product": "RAMX", "head": 0, "amount": 5}}),
            json!({"Sync": {"product": "RAMX", "head": 0, "owner": {"account": 9}}}),
            json!({"ChallengeClaim": {"product": "RAMX", "head": 0, "seq": 1, "file": {"bond": 3, "reason": 1}}}),
            json!({"Fund": {"product": "RAMX", "amount": 7}}),
            json!({"Vote": {"case": 1, "yes": true}}),
        ];
        for c in calls {
            request_from_json(&base(c.clone())).unwrap_or_else(|e| panic!("{c}: {e}"));
        }
        for s in [
            json!({"Stake": {"amount": 1}}),
            json!({"Point": {"source": src, "amount": 1}}),
            json!({"Collect": {"account": {"account": 5}}}),
            json!({"ToPool": {"amount": 1}}),
        ] {
            let v = json!({"chain": hex(&[7; 32]), "market": 1, "account": 5, "stake": s});
            request_from_json(&v).unwrap();
        }
        assert!(request_from_json(&base(
            json!({"SetRulingDeadline": {"product": "RAMX", "secs": 1}})
        ))
        .is_err());
        assert!(request_from_json(&base(json!({"Poke": {}, "Fund": {}}))).is_err());
        assert!(
            request_from_json(&base(json!({"Fund": {"product": "RAMX!", "amount": 1}}))).is_err()
        );
    }
}
