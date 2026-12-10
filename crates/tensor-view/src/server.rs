//! The HTTP side: GET reads in the website's existing shapes, Server-Sent
//! Events for live updates, and nothing that writes. Every POST, and every
//! transaction, faucet, quote or RPC path, is answered 404: this is a
//! read-only view.
use crate::api::{self, Names};
use crate::mirror::Mirror;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server};

pub struct Shared {
    pub mirror: RwLock<Mirror>,
    pub names: Names,
    pub version: Mutex<u64>,
    pub changed: Condvar,
}

const UNAVAILABLE: &str = "not available: this is a read-only view of the Amoeba L1";

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

fn respond(req: Request, status: u16, body: &Value) {
    let text = body.to_string();
    let r = Response::from_string(text)
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
        .with_header(header("Cache-Control", "no-store"));
    let _ = req.respond(r);
}

fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                match u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16)
                {
                    Ok(v) => {
                        out.push(v);
                        i += 3;
                        continue;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn split(url: &str) -> (Vec<String>, Vec<(String, String)>) {
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    let segs = path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(decode)
        .collect();
    let q = query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (decode(k), decode(v))
        })
        .collect();
    (segs, q)
}

fn param<'a>(q: &'a [(String, String)], k: &str) -> Option<&'a str> {
    q.iter()
        .find(|(a, _)| a == k)
        .map(|(_, v)| v.as_str())
        .filter(|v| !v.is_empty())
}

pub fn handle(shared: Arc<Shared>, req: Request) {
    let (segs, q) = split(req.url());
    let s: Vec<&str> = segs.iter().map(String::as_str).collect();
    if *req.method() != Method::Get && *req.method() != Method::Head {
        return respond(req, 404, &json!({"error": UNAVAILABLE}));
    }
    if s == ["v1", "stream"] {
        return stream(shared, req, q);
    }
    let names = &shared.names;
    let mirror = shared.mirror.read().unwrap();
    let not_found = |what: &str| json!({"error": format!("unknown {what}")});
    let (status, body) = match s.as_slice() {
        ["health"] => (
            200,
            json!({"ok": true, "viewOnly": true, "wallTime": crate::mirror::now_ms() / 1000, "chainTime": crate::mirror::now_ms() / 1000}),
        ),
        ["v1", "config"] => (200, api::config(&mirror, names)),
        ["v1", "l1", "status"] => (200, api::status(&mirror, names)),
        ["v1", "markets"] => (
            200,
            api::markets(
                &mirror,
                names,
                param(&q, "all").is_some_and(|v| v != "0" && v != "false"),
            ),
        ),
        ["v1", "markets", m, rest @ ..] => match api::resolve(&mirror, names, m) {
            None => (404, not_found("market")),
            Some((gi, id)) => {
                let key = api::market_key(&mirror, gi, id);
                match rest {
                    [] => (200, api::market_view(&mirror, names, gi, id)),
                    ["book"] => (
                        200,
                        api::book(
                            &mirror,
                            gi,
                            id,
                            &key,
                            param(&q, "tentative").is_some_and(|v| v == "1" || v == "true"),
                        ),
                    ),
                    ["depth"] => {
                        let n = |k| param(&q, k).and_then(|v| v.parse::<u32>().ok());
                        match api::depth(&mirror, gi, id, n("lo"), n("hi")) {
                            Ok(v) => (200, v),
                            Err(e) => (400, json!({"error": e})),
                        }
                    }
                    ["trades"] => {
                        let limit = param(&q, "limit")
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(100)
                            .clamp(1, 1000);
                        (
                            200,
                            api::trades(&mirror, gi, id, limit, param(&q, "before")),
                        )
                    }
                    ["candles"] => {
                        let n = |k| param(&q, k).and_then(|v| v.parse::<u64>().ok());
                        let res = n("resolution").unwrap_or(300);
                        if ![60, 300, 900, 3600, 14400, 86400].contains(&res) {
                            (
                                400,
                                json!({"error": "resolution is one of 60, 300, 900, 3600, 14400, 86400"}),
                            )
                        } else {
                            (200, api::candles(&mirror, gi, id, res, n("from"), n("to")))
                        }
                    }
                    ["index"] => (200, api::index(&mirror, names, gi, id)),
                    ["worms"] => {
                        let limit = param(&q, "limit")
                            .and_then(|v| v.parse::<usize>().ok())
                            .unwrap_or(50)
                            .clamp(1, 1000);
                        (200, api::worms(&mirror, gi, id, &key, limit))
                    }
                    _ => (404, not_found("path")),
                }
            }
        },
        ["v1", "accounts", owner] => (200, api::account(&mirror, names, owner)),
        ["v1", "accounts", owner, "history"] => (200, json!({"owner": owner, "items": []})),
        ["v1", "accounts", owner, "earn"] => (
            200,
            json!({"owner": owner, "usdc": "0", "vault": null, "position": {
            "address": "", "exists": false, "shares": "0", "valueLow": "0", "valueHigh": "0", "deposited": "0", "withdrawn": "0",
            "earningsLow": "0", "earningsHigh": "0", "share": "0", "withdrawable": "0", "rewards": null}}),
        ),
        ["v1", "accounts", owner, "earn", "activity"] => {
            (200, json!({"owner": owner, "activity": []}))
        }
        ["v1", "accounts", owner, "portfolio"] => {
            (200, json!({"owner": owner, "now": null, "points": []}))
        }
        ["v1", "accounts", owner, "stake"] => (
            200,
            json!({"owner": owner, "amba": "0", "pool": null, "position": null}),
        ),
        ["v1", "earn"] => (200, json!({"vault": null})),
        ["v1", "stake"] => (200, json!({"pool": null})),
        ["v1", "news"] => (200, json!({"stories": []})),
        ["v1", "leaderboard"] => (
            200,
            json!({"generatedAt": 0, "traders": [], "index": {"latestEventAt": null, "events": 0}}),
        ),
        ["v1", "oracle", "public-snapshot"] => (
            503,
            json!({"ok": false, "code": "ORACLE_SNAPSHOT_PREPARING", "message": "The L1 view has no oracle."}),
        ),
        ["v1", "wallets", owner, "usdc"] => (
            200,
            json!({"owner": owner, "ata": "", "usdcAtoms": "0", "decimals": 6, "slot": 1}),
        ),
        _ => (404, json!({"error": UNAVAILABLE})),
    };
    drop(mirror);
    respond(req, status, &body);
}

/// `GET /v1/stream?market=`: `book` on connect and on every change of the
/// committed book, `trade` for every new fill. `?owner=` alone streams only
/// keep-alive comments.
fn stream(shared: Arc<Shared>, req: Request, q: Vec<(String, String)>) {
    let market = param(&q, "market")
        .or_else(|| param(&q, "instrument"))
        .map(str::to_string);
    if market.is_none() && param(&q, "owner").is_none() {
        return respond(req, 400, &json!({"error": "market or owner is required"}));
    }
    let target = match &market {
        Some(m) => {
            let mirror = shared.mirror.read().unwrap();
            match api::resolve(&mirror, &shared.names, m) {
                Some(t) => Some(t),
                None => {
                    drop(mirror);
                    return respond(req, 404, &json!({"error": "unknown market"}));
                }
            }
        }
        None => None,
    };
    let mut w = req.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    if w.write_all(head.as_bytes())
        .and_then(|_| w.flush())
        .is_err()
    {
        return;
    }
    let mut last_book = String::new();
    // Trades already in /trades when the stream opened are not sent; after
    // that each fill is sent once (a tentative fill is not sent again when
    // it becomes final).
    let mut sent: HashSet<String> = HashSet::new();
    let mut committed_seen: Option<(String, usize)> = None;
    let mut seen = *shared.version.lock().unwrap();
    loop {
        let mut out = String::new();
        if let Some((gi0, id)) = target {
            let mirror = shared.mirror.read().unwrap();
            // A restart can make another genesis the newest: follow the same key.
            let (gi, id) = market
                .as_deref()
                .and_then(|m| api::resolve(&mirror, &shared.names, m))
                .unwrap_or((gi0, id));
            let key = api::market_key(&mirror, gi, id);
            let book = api::book_event(&mirror, gi, id, &key).to_string();
            if book != last_book {
                out.push_str(&format!("event: book\ndata: {book}\n\n"));
                last_book = book;
            }
            let m = &mirror.geneses[gi].chain.markets[&id];
            let genesis = mirror.geneses[gi].chain.id_hex();
            let opened = committed_seen.is_none();
            let from = match &committed_seen {
                Some((g, n)) if *g == genesis && *n <= m.fills.len() => *n,
                Some(_) => 0,
                None => m.fills.len(),
            };
            let fresh = m.fills[from..].iter().chain(m.tentative_fills.iter());
            for f in fresh {
                if sent.insert(api::signature(&mirror, gi, id, f)) && !opened {
                    let t = api::trade_json(&mirror, gi, id, f, &key);
                    out.push_str(&format!("event: trade\ndata: {t}\n\n"));
                }
            }
            committed_seen = Some((genesis, m.fills.len()));
        }
        if out.is_empty() {
            out.push_str(": keep-alive\n\n");
        }
        if w.write_all(out.as_bytes()).and_then(|_| w.flush()).is_err() {
            return;
        }
        // Wait for a change, or 15 s for the keep-alive.
        let v = shared.version.lock().unwrap();
        let (v, _) = shared
            .changed
            .wait_timeout_while(v, Duration::from_secs(15), |v| *v == seen)
            .unwrap();
        seen = *v;
    }
}

pub fn serve(shared: Arc<Shared>, listen: &str) -> Result<(), String> {
    let server = Server::http(listen).map_err(|e| format!("listen {listen}: {e}"))?;
    eprintln!("tensor-view: serving on http://{listen} (read-only)");
    for req in server.incoming_requests() {
        let shared = shared.clone();
        std::thread::spawn(move || handle(shared, req));
    }
    Ok(())
}
