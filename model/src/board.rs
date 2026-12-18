//! Board definitions: what an oracle board measures, as data
//! (`amoeba.l1.board.v1`, documented in `docs/oracle.md`).
//!
//! A definition is to a board what a program's account data is to a program:
//! the rules (`crate::oracle`) are fixed and know no product; a definition
//! names a product's items (basket members and their weights), each item's
//! channel mix and its three components' sentences, the board's parameters,
//! and the sources to post at the start, each with how a fetcher reads it.
//! The genesis applies a definition as ordinary calls ([`BoardDef::setup`]):
//! `InitBoard`, a `Seal` and `SetComponent` per component, a `Seal` per
//! source spec. The same calls are what a user's board proposal will carry
//! (`Call::Propose` with `Decision::InitBoard` / `SetComponent`, decided by
//! the stakers): one format for the genesis's boards and the users'.
//!
//! Nothing here is product-specific. The first definitions are generated
//! from the registry the Solana markets ran on (`tensor/model/boards/`).
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::oracle::calls::Call;
use crate::oracle::records::{Currency, Item, Params, CHANNELS, MAX_ITEMS, NAME_MAX};
use crate::oracle::PeriodKind;
use crate::{Error, Res};

pub const SCHEMA: &str = "amoeba.l1.board.v1";
/// Sealed objects' kind (`oracle::setup::SEALED`).
const SEALED: u8 = 2;
const CHANNEL_NAMES: [&str; CHANNELS] = ["spot", "contract", "lta"];

/// One item: a basket member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemDef {
    /// The definition's own name for it (unique on the board).
    pub key: String,
    pub bucket_id: [u8; 32],
    pub weight_bps: u16,
    /// Spot, contract, LTA shares (10,000 in all).
    pub mix: [u16; CHANNELS],
    /// `MixBasis`: 0 none, 1 assumed, 2 matched.
    pub basis: u8,
    /// Each channel's component sentence, sealed and set on the board.
    pub sentences: [Vec<u8>; CHANNELS],
}

/// One source posted at the start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceDef {
    /// The definition's own name for it: the reporter's inbox line is
    /// `TICKER.KEY VALUE TS`.
    pub key: String,
    /// Index of its item and its channel: component `item * 3 + channel`.
    pub item: u8,
    pub channel: u8,
    pub name: String,
    /// The source's spec, sealed; its SHA-256 is the head's spec.
    pub spec: Vec<u8>,
    /// How a fetcher reads it: opaque to the chain, read by the reporter
    /// (`index_feed.py`), e.g. `{"kind": "cfm", "series": 100262, ...}`.
    pub fetch: Value,
}

impl SourceDef {
    pub fn spec_hash(&self) -> [u8; 32] {
        Sha256::digest(&self.spec).into()
    }

    pub fn component(&self) -> u8 {
        self.item * CHANNELS as u8 + self.channel
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardDef {
    /// The product's ticker (its id is the ticker zero-padded: `feed::product`).
    pub product: String,
    /// The calendar quarter whose contract this board is for, (year, 1-4): a quarter starts fresh, on its own
    /// board, its own heads and its own reserve; its contract expires at the quarter's end ([`BoardDef::expiry`]).
    /// Weekly boards have no named quarter; (0, 0) when omitted.
    pub quarter: (u32, u8),
    pub schedule: PeriodKind,
    /// A locked board: the house's bootstrap (2026-Q4 on CFM, as Solana's CFM launch month): its sources are posted
    /// by the definition, its claims are the house reporter's and carry no bond (`claimBond` 0), and users' calls on it
    /// are refused (`user::CallNotes::locked`). Only a locked board may name sources; an open board starts with none and
    /// its heads are the users'.
    pub locked: bool,
    /// What the board's bonds, funding, rewards and prizes are paid in (`"currency": "usdc" | "amba"`, USDC when
    /// absent): an AMBA board's money is AMBA from the staking list, in atoms (9 decimals), and needs no USDC at all.
    pub currency: Currency,
    pub params: Params,
    pub items: Vec<ItemDef>,
    pub sources: Vec<SourceDef>,
    /// SHA-256 of the definition's bytes as read.
    pub digest: [u8; 32],
}

fn bad(what: &'static str) -> Error {
    Error(what)
}

fn hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

fn u64_of(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str()?.parse().ok())
}

/// `YYYY-Qn` → (year, n).
fn quarter_of(s: &str) -> Option<(u32, u8)> {
    let (y, q) = s.split_once("-Q")?;
    let (y, q): (u32, u8) = (y.parse().ok()?, q.parse().ok()?);
    (y.to_string().len() == 4 && (1..=4).contains(&q)).then_some((y, q))
}

fn params_of(v: &Value) -> Res<Params> {
    let n = |k: &str| u64_of(&v[k]).ok_or(bad("board params: a whole number is missing"));
    let b =
        |k: &str| n(k).and_then(|x| u16::try_from(x).map_err(|_| bad("board params: too large")));
    let p = Params {
        slash_rate_bps: b("slashRateBps")?,
        max_strikes: u8::try_from(n("maxStrikes")?).map_err(|_| bad("maxStrikes"))?,
        proposer_slash_bps: b("proposerSlashBps")?,
        prize_cut_bps: b("prizeCutBps")?,
        base_fill_prize: n("baseFillPrize")?,
        fill_prize_slope_ppb: n("fillPrizeSlopePpb")?,
        base_update_prize: n("baseUpdatePrize")?,
        update_prize_slope_ppb: n("updatePrizeSlopePpb")?,
        claim_bond: n("claimBond")?,
        challenge_bond: n("challengeBond")?,
        challenge_window_secs: n("challengeWindowSecs")?,
        challenge_extension_secs: n("challengeExtensionSecs")?,
        head_ttl_secs: n("headTtlSecs")?,
        cooldown_secs: n("cooldownSecs")?,
        min_delegators: b("minDelegators")?,
        min_live_sources: b("minLiveSources")?,
        min_settle_weight: n("minSettleWeight")?,
        alpha_bps: b("alphaBps")?,
        floor_post: n("floorPost")?,
        beta_bps: b("betaBps")?,
        floor_activate: n("floorActivate")?,
        settlement_business_days: 5,
    };
    if !p.valid() {
        return Err(bad("board params: the rules refuse them"));
    }
    Ok(p)
}

impl BoardDef {
    /// Reads and checks a definition. Every check the rules would make at
    /// `InitBoard` and at listing is made here too, so a bad file stops the
    /// start rather than a genesis node.
    pub fn parse(bytes: &[u8]) -> Res<Self> {
        let v: Value = serde_json::from_slice(bytes).map_err(|_| bad("board: not JSON"))?;
        if v["schema"].as_str() != Some(SCHEMA) {
            return Err(bad("board: schema is not amoeba.l1.board.v1"));
        }
        let product = v["product"]
            .as_str()
            .ok_or(bad("board: product"))?
            .to_string();
        if product.is_empty()
            || product.len() > 32
            || !product
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            return Err(bad("board: product is 1-32 capitals or digits"));
        }
        let schedule = match v.get("schedule") {
            None => PeriodKind::Quarter,
            Some(s) if s == "quarter" => PeriodKind::Quarter,
            Some(s) if s == "weekly" => PeriodKind::Weekly,
            _ => return Err(bad("board: schedule is quarter or weekly")),
        };
        let quarter = match v.get("quarter") {
            None if schedule == PeriodKind::Weekly => (0, 0),
            q => q
                .and_then(Value::as_str)
                .and_then(quarter_of)
                .ok_or(bad("board: quarter is YYYY-Q1 to YYYY-Q4"))?,
        };
        let locked = match &v["locked"] {
            Value::Null => false,
            Value::Bool(b) => *b,
            _ => return Err(bad("board: locked is true or false")),
        };
        let currency = match &v["currency"] {
            Value::Null => Currency::Usdc,
            Value::String(s) if s == "usdc" => Currency::Usdc,
            Value::String(s) if s == "amba" => Currency::Amba,
            _ => return Err(bad("board: currency is usdc or amba")),
        };
        let params = params_of(&v["params"])?;
        if locked && params.claim_bond != 0 {
            return Err(bad(
                "board: a locked board's house claims carry no bond (claimBond 0)",
            ));
        }
        let mut items = Vec::new();
        for it in v["items"].as_array().ok_or(bad("board: items"))? {
            let key = it["key"].as_str().ok_or(bad("item: key"))?.to_string();
            let mix_v = it["mixBps"].as_array().ok_or(bad("item: mixBps"))?;
            if mix_v.len() != CHANNELS {
                return Err(bad("item: mixBps has three shares"));
            }
            let mut mix = [0u16; CHANNELS];
            for (m, x) in mix.iter_mut().zip(mix_v) {
                *m = u64_of(x)
                    .and_then(|x| u16::try_from(x).ok())
                    .ok_or(bad("item: mix share"))?;
            }
            let basis = match it["basis"].as_str() {
                Some("none") => 0,
                Some("assumed") => 1,
                Some("matched") => 2,
                _ => return Err(bad("item: basis is none, assumed or matched")),
            };
            let sv = &it["sentences"];
            let sentences = CHANNEL_NAMES.map(|c| sv[c].as_str().unwrap_or("").as_bytes().to_vec());
            if sentences.iter().any(Vec::is_empty) {
                return Err(bad("item: a sentence for spot, contract and lta"));
            }
            items.push(ItemDef {
                bucket_id: hex32(it["bucketId"].as_str().unwrap_or(""))
                    .ok_or(bad("item: bucketId"))?,
                weight_bps: u64_of(&it["weightBps"])
                    .and_then(|x| u16::try_from(x).ok())
                    .ok_or(bad("item: weightBps"))?,
                key,
                mix,
                basis,
                sentences,
            });
        }
        if items.is_empty() || items.len() > MAX_ITEMS {
            return Err(bad("board: 1 to MAX_ITEMS items"));
        }
        if items.iter().map(|i| u32::from(i.weight_bps)).sum::<u32>() != 10_000 {
            return Err(bad("board: item weights add up to 10,000"));
        }
        if items
            .iter()
            .any(|i| i.mix.iter().map(|s| u32::from(*s)).sum::<u32>() != 10_000)
        {
            return Err(bad("board: each mix adds up to 10,000"));
        }
        for (i, a) in items.iter().enumerate() {
            if items[..i]
                .iter()
                .any(|b| b.key == a.key || b.bucket_id == a.bucket_id)
            {
                return Err(bad("board: item keys and buckets are distinct"));
            }
        }
        let mut sources = Vec::new();
        for s in v["sources"].as_array().ok_or(bad("board: sources"))? {
            let key = s["key"].as_str().ok_or(bad("source: key"))?.to_string();
            let item_key = s["item"].as_str().ok_or(bad("source: item"))?;
            let item = items
                .iter()
                .position(|i| i.key == item_key)
                .and_then(|i| u8::try_from(i).ok())
                .ok_or(bad("source: no such item"))?;
            let channel = CHANNEL_NAMES
                .iter()
                .position(|c| Some(*c) == s["channel"].as_str())
                .ok_or(bad("source: channel is spot, contract or lta"))?
                as u8;
            let name = s["name"].as_str().ok_or(bad("source: name"))?.to_string();
            let spec = s["spec"]
                .as_str()
                .ok_or(bad("source: spec"))?
                .as_bytes()
                .to_vec();
            if name.is_empty() || name.len() > NAME_MAX || spec.is_empty() {
                return Err(bad("source: a name of 1-64 bytes and a spec"));
            }
            if sources.iter().any(|o: &SourceDef| o.key == key) {
                return Err(bad("source: keys are distinct"));
            }
            sources.push(SourceDef {
                key,
                item,
                channel,
                name,
                spec,
                fetch: s["fetch"].clone(),
            });
        }
        if !locked && !sources.is_empty() {
            return Err(bad(
                "board: only a locked board names sources; an open board's heads are the users'",
            ));
        }
        Ok(Self {
            product,
            quarter,
            schedule,
            locked,
            currency,
            params,
            items,
            sources,
            digest: Sha256::digest(bytes).into(),
        })
    }

    pub fn read(path: &std::path::Path) -> Res<Self> {
        Self::parse(&std::fs::read(path).map_err(|_| bad("board: can't read the file"))?)
    }

    /// Initial expiry at genesis. A weekly board takes its date from the listing.
    pub fn first_expiry(&self, listing: u64) -> u64 {
        match self.schedule {
            PeriodKind::Quarter => self.expiry(),
            PeriodKind::Weekly => crate::time::first_weekly_expiry(listing),
        }
    }

    /// The quarter's contract expiry: the start of the next quarter.
    pub fn expiry(&self) -> u64 {
        assert_eq!(
            self.schedule,
            PeriodKind::Quarter,
            "weekly expiry needs the listing time"
        );
        let (y, q) = self.quarter;
        if q == 4 {
            ameba_oracle_heads::time::quarter_start(i64::from(y) + 1, 1)
        } else {
            ameba_oracle_heads::time::quarter_start(i64::from(y), q + 1)
        }
    }

    /// `YYYY-Qn`.
    pub fn quarter_name(&self) -> String {
        format!("{}-Q{}", self.quarter.0, self.quarter.1)
    }

    pub fn product_id(&self) -> [u8; 32] {
        crate::feed::product(&self.product)
    }

    /// The board's items as the rules take them.
    pub fn rule_items(&self) -> Vec<Item> {
        self.items
            .iter()
            .map(|i| Item {
                bucket_id: i.bucket_id,
                weight_bps: i.weight_bps,
                mix: i.mix,
                basis: i.basis,
            })
            .collect()
    }

    /// The calls that set the board up: `InitBoard`, each component's
    /// sentence sealed and set, each source's spec sealed (posting is the
    /// proposers', after they stake).
    pub fn setup(&self) -> Vec<Call> {
        let product = self.product_id();
        let mut calls = vec![Call::InitBoard {
            product,
            params: self.params,
            items: self.rule_items(),
        }];
        if self.currency != Currency::Usdc {
            calls.push(Call::SetBoardCurrency {
                product,
                currency: self.currency,
            });
        }
        for (i, item) in self.items.iter().enumerate() {
            for (c, bytes) in item.sentences.iter().enumerate() {
                calls.push(Call::Seal {
                    kind: SEALED,
                    bytes: bytes.clone(),
                });
                calls.push(Call::SetComponent {
                    product,
                    index: (i * CHANNELS + c) as u8,
                    sentence: Sha256::digest(bytes).into(),
                });
            }
        }
        for s in &self.sources {
            calls.push(Call::Seal {
                kind: SEALED,
                bytes: s.spec.clone(),
            });
        }
        calls
    }

    /// The head a source key is (sources post in the definition's order).
    pub fn head_of(&self, key: &str) -> Option<u32> {
        self.sources
            .iter()
            .position(|s| s.key == key)
            .and_then(|h| u32::try_from(h).ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boards_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("boards")
    }

    #[test]
    fn the_cfm_boards_read() {
        let ramx = BoardDef::read(&boards_dir().join("ramx.cfm.v1.json")).expect("RAMX");
        let nandx = BoardDef::read(&boards_dir().join("nandx.cfm.v1.json")).expect("NANDX");
        assert_eq!((ramx.items.len(), ramx.sources.len()), (13, 13));
        assert_eq!((nandx.items.len(), nandx.sources.len()), (22, 22));
        assert_eq!(ramx.sources[0].name, "CFM R01 DDR5 RDIMM 32GB");
        assert_eq!(ramx.head_of("R01"), Some(0));
        assert_eq!(nandx.head_of("N20"), Some(19));
        assert_eq!(nandx.sources[19].component(), 19 * 3);
        // InitBoard, then a seal and a sentence per component, then a seal per source.
        assert_eq!(ramx.setup().len(), 1 + 13 * 3 * 2 + 13);
    }

    #[test]
    fn the_quarter_boards_read() {
        let cfm = BoardDef::read(&boards_dir().join("ramx.cfm.v1.json")).expect("RAMX Q4");
        assert_eq!(cfm.quarter, (2026, 4));
        assert_eq!(cfm.expiry(), 1_798_761_600); // 2027-01-01 00:00 UTC
        for p in ["ramx", "nandx", "batx"] {
            let b = BoardDef::read(&boards_dir().join(format!("{p}.heads.2027-q1.json")))
                .unwrap_or_else(|e| panic!("{p}: {e:?}"));
            assert_eq!(b.quarter_name(), "2027-Q1");
            assert_eq!(b.expiry(), 1_806_537_600); // 2027-04-01 00:00 UTC
            assert_eq!(b.items.len(), 4);
            // A quarter starts fresh: no seeded sources, the users' heads only.
            assert!(b.sources.is_empty());
            // An AMBA board: nobody needs USDC.
            assert_eq!(b.currency, Currency::Amba);
            assert_eq!(b.params.min_live_sources, 1);
            assert!(!b.locked);
        }
        assert!(cfm.locked && cfm.params.claim_bond == 0);
        assert_eq!(cfm.currency, Currency::Usdc, "no currency named: USDC");
        let batx = BoardDef::read(&boards_dir().join("batx.heads.2027-q1.json")).unwrap();
        let ev = batx.items.iter().find(|i| i.key == "LFP_EV").unwrap();
        assert_eq!(ev.mix, [500, 2300, 7200]);
        assert_eq!(&ev.bucket_id[..6], b"LFP_EV");
    }

    #[test]
    fn refusals() {
        let text = std::fs::read_to_string(boards_dir().join("ramx.cfm.v1.json")).unwrap();
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["items"][0]["weightBps"] = 801.into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["items"][0]["sentences"]["lta"] = "".into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["sources"][0]["item"] = "R99".into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["params"]["claimBond"] = Value::Null;
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        // A locked board's house claims carry no bond; only a locked board names sources.
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["params"]["claimBond"] = 5_000_000.into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["locked"] = false.into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v["currency"] = "eur".into();
        assert!(BoardDef::parse(v.to_string().as_bytes()).is_err());
        v["currency"] = "amba".into();
        let b = BoardDef::parse(v.to_string().as_bytes()).unwrap();
        assert!(matches!(
            b.setup()[1],
            Call::SetBoardCurrency {
                currency: Currency::Amba,
                ..
            }
        ));
    }
}
