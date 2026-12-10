//! Following the mirror: `<root>/<genesis-id>/` holds `archives/` (the journal
//! log's archive files, growing), `stdout.jsonl` (the node's JSON lines,
//! growing), `arrivals.tsv` (`file<TAB>unix_ms` when this VM first received a
//! file) and `genesis.json`. Nothing here writes, renames or deletes anything
//! in the mirror.
use crate::chain::GenesisChain;
use crate::journal::unhex;
use crate::report::Reports;
use crate::worm::Opening;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn mtime_ms(path: &Path) -> Option<u64> {
    let m = fs::metadata(path).ok()?.modified().ok()?;
    Some(m.duration_since(UNIX_EPOCH).ok()?.as_millis() as u64)
}

/// Bytes of `path` from `offset` to its current end.
fn read_from(path: &Path, offset: u64) -> std::io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    if len <= offset {
        return Ok(Vec::new());
    }
    f.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::with_capacity((len - offset) as usize);
    f.take(len - offset).read_to_end(&mut out)?;
    Ok(out)
}

pub struct GenesisDir {
    pub path: PathBuf,
    pub name: String,
    pub chain: GenesisChain,
    pub reports: Reports,
    pub genesis_json: Option<Value>,
    files: Vec<(String, u64)>,
    arrivals: HashMap<String, u64>,
    arrivals_read: u64,
    arrivals_partial: Vec<u8>,
    stdout_read: u64,
    pub archive_files: usize,
    pub archive_bytes: u64,
    /// When this genesis began, as best known: its first archive's arrival.
    pub first_ms: u64,
    /// The last time a new archive byte or stdout line arrived (local clock).
    pub last_change_ms: u64,
    /// The newest arrival time among the archive files (the mirror's clock).
    pub last_arrival_ms: u64,
    pub errors: Vec<String>,
}

impl GenesisDir {
    pub fn new(path: PathBuf) -> GenesisDir {
        GenesisDir::with_openings(path, BTreeMap::new())
    }

    /// `openings`: the Worm VM v2 openings of this genesis's VM-on markets.
    pub fn with_openings(path: PathBuf, openings: BTreeMap<u32, Opening>) -> GenesisDir {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let genesis = unhex(&name).and_then(|b| <[u8; 32]>::try_from(b).ok());
        GenesisDir {
            path,
            name,
            chain: GenesisChain::new(genesis, Vec::new()).with_openings(openings),
            reports: Reports::default(),
            genesis_json: None,
            files: Vec::new(),
            arrivals: HashMap::new(),
            arrivals_read: 0,
            arrivals_partial: Vec::new(),
            stdout_read: 0,
            archive_files: 0,
            archive_bytes: 0,
            first_ms: u64::MAX,
            last_change_ms: 0,
            last_arrival_ms: 0,
            errors: Vec::new(),
        }
    }

    fn error(&mut self, text: String) {
        if !self.errors.contains(&text) {
            eprintln!("tensor-view: {}: {text}", self.name);
            self.errors.push(text);
        }
    }

    pub fn profile(&self) -> Option<String> {
        self.genesis_json
            .as_ref()
            .and_then(|g| g["profile"].as_str().map(str::to_string))
    }

    /// Read whatever arrived. True when something did.
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        if self.genesis_json.is_none() {
            if let Ok(bytes) = fs::read(self.path.join("genesis.json")) {
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    let weights: Vec<u64> = v["validators"]
                        .as_array()
                        .map(|a| a.iter().filter_map(|x| x["weight"].as_u64()).collect())
                        .unwrap_or_default();
                    if self.chain.markets.is_empty() {
                        let genesis = self.chain.genesis;
                        let openings = std::mem::take(&mut self.chain.openings);
                        self.chain = GenesisChain::new(genesis, weights).with_openings(openings);
                    }
                    let ids: Vec<u32> = v["markets"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_u64().map(|x| x as u32))
                                .collect()
                        })
                        .unwrap_or_default();
                    self.chain.declare(&ids);
                    self.genesis_json = Some(v);
                    changed = true;
                }
            }
        }
        // arrivals.tsv
        let arrivals = self.path.join("arrivals.tsv");
        if let Ok(bytes) = read_from(&arrivals, self.arrivals_read) {
            self.arrivals_read += bytes.len() as u64;
            self.arrivals_partial.extend(bytes);
            while let Some(end) = self.arrivals_partial.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.arrivals_partial.drain(..=end).collect();
                let line = String::from_utf8_lossy(&line);
                let mut parts = line.trim_end().split('\t');
                if let (Some(file), Some(ms)) = (
                    parts.next(),
                    parts.next().and_then(|m| m.trim().parse::<u64>().ok()),
                ) {
                    let file = file.rsplit('/').next().unwrap_or(file).to_string();
                    self.arrivals.entry(file).or_insert(ms);
                }
            }
        }
        // archives, in name order
        let dir = self.path.join("archives");
        let mut names: Vec<String> = fs::read_dir(&dir)
            .map(|d| {
                d.filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.starts_with("journal-log-") && n.ends_with(".journal"))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        for (i, (name, read)) in self.files.clone().into_iter().enumerate() {
            if names.get(i) != Some(&name) {
                self.error(format!("archive file list changed under {name}: a file sorts before one already read; reading stopped"));
                return changed;
            }
            if i + 1 < self.files.len() {
                let len = fs::metadata(dir.join(&name)).map(|m| m.len()).unwrap_or(0);
                if len != read {
                    self.error(format!("archive file {name} changed size after the next file was read ({read} -> {len})"));
                }
            }
        }
        if !self.errors.is_empty() {
            return changed;
        }
        let start = self.files.len().saturating_sub(1);
        for (i, name) in names.iter().enumerate().skip(start) {
            if i == self.files.len() {
                self.files.push((name.clone(), 0));
            }
            let path = dir.join(name);
            let offset = self.files[i].1;
            let bytes = match read_from(&path, offset) {
                Ok(b) => b,
                Err(e) => {
                    self.error(format!("reading {name}: {e}"));
                    break;
                }
            };
            if bytes.is_empty() {
                continue;
            }
            let ms = self
                .arrivals
                .get(name)
                .copied()
                .or_else(|| mtime_ms(&path))
                .unwrap_or_else(now_ms);
            self.first_ms = self.first_ms.min(ms);
            self.last_arrival_ms = self.last_arrival_ms.max(ms);
            self.files[i].1 += bytes.len() as u64;
            self.archive_bytes += bytes.len() as u64;
            self.chain.push(&bytes, ms);
            changed = true;
        }
        self.archive_files = self.files.len();
        // stdout.jsonl
        let stdout = self.path.join("stdout.jsonl");
        if let Ok(bytes) = read_from(&stdout, self.stdout_read) {
            if !bytes.is_empty() {
                self.stdout_read += bytes.len() as u64;
                let ms = mtime_ms(&stdout).unwrap_or_else(now_ms);
                let genesis = self.chain.id_hex();
                self.reports.push(&bytes, ms, &genesis);
                changed = true;
            }
        }
        if changed {
            self.last_change_ms = now_ms();
            if self.first_ms == u64::MAX {
                self.first_ms = mtime_ms(&self.path.join("genesis.json"))
                    .or_else(|| mtime_ms(&self.path))
                    .unwrap_or(0);
            }
            self.chain.refresh();
            self.reports.resolve(&self.chain);
        }
        changed
    }
}

pub struct Mirror {
    pub root: PathBuf,
    /// Single directory mode: `root` is itself one genesis directory.
    single: bool,
    pub geneses: Vec<GenesisDir>,
    /// Worm VM v2 openings by market id, for every genesis (`--worm-vm-open`).
    pub openings: BTreeMap<u32, Opening>,
}

impl Mirror {
    pub fn open(root: &Path) -> Mirror {
        let single = root.join("archives").is_dir() || root.join("stdout.jsonl").is_file();
        Mirror {
            root: root.to_path_buf(),
            single,
            geneses: Vec::new(),
            openings: BTreeMap::new(),
        }
    }

    /// Markets opened with Worm VM v2: the opening of each, by market id
    /// (applies to every genesis read after this).
    pub fn with_openings(mut self, openings: BTreeMap<u32, Opening>) -> Mirror {
        self.openings = openings;
        self
    }

    pub fn poll(&mut self) -> bool {
        let mut dirs: Vec<PathBuf> = if self.single {
            vec![self.root.clone()]
        } else {
            fs::read_dir(&self.root)
                .map(|d| {
                    d.filter_map(|e| e.ok())
                        // `current` and other links name a directory listed under its own name.
                        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
                        .map(|e| e.path())
                        .filter(|p| p.join("archives").is_dir() || p.join("stdout.jsonl").is_file())
                        .collect()
                })
                .unwrap_or_default()
        };
        dirs.sort();
        let mut changed = false;
        for d in dirs {
            if !self.geneses.iter().any(|g| g.path == d) {
                self.geneses
                    .push(GenesisDir::with_openings(d, self.openings.clone()));
                changed = true;
            }
        }
        for g in &mut self.geneses {
            changed |= g.poll();
        }
        if changed {
            // Oldest first; the last is the newest genesis.
            self.geneses.sort_by_key(|g| (g.first_ms, g.name.clone()));
        }
        changed
    }

    pub fn newest(&self) -> Option<&GenesisDir> {
        self.geneses.last()
    }

    pub fn last_change_ms(&self) -> u64 {
        self.geneses
            .iter()
            .map(|g| g.last_change_ms)
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{self, Names};
    use crate::chain::tests::sample_log_for;
    use crate::journal::hex;

    /// Two geneses in a mirror, the second started later: the newest is
    /// `l1-1`, its trades continue the earlier genesis's, which is listed
    /// (with ?all=1) as a closed market of its own.
    #[test]
    fn a_restart_keeps_earlier_history() {
        let root = std::env::temp_dir().join(format!("tensor-view-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (name, g, rounds, ms) in [
            ("aaaa", [1u8; 32], 3u64, 1_000_000u64),
            ("bbbb", [2u8; 32], 2, 2_000_000),
        ] {
            let dir = root.join(name);
            fs::create_dir_all(dir.join("archives")).unwrap();
            let (log, nodes) = sample_log_for(&g, rounds);
            fs::write(
                dir.join("archives/journal-log-00000000000000000001.journal"),
                &log,
            )
            .unwrap();
            fs::write(
                dir.join("arrivals.tsv"),
                format!("journal-log-00000000000000000001.journal\t{ms}\n"),
            )
            .unwrap();
            let last = nodes.last().unwrap();
            fs::write(
                dir.join("stdout.jsonl"),
                format!(
                    "{{\"kind\":\"runtime-stop\",\"markets\":[{{\"market\":1,\"genesis\":\"{}\",\"client_committed\":{},\"client_node\":\"{}\",\"accounts\":[[-{rounds},{}],[{rounds},-{}]],\"live_orders\":0}}]}}\n",
                    hex(&g),
                    last.position,
                    hex(&last.id),
                    rounds * 10,
                    rounds * 10
                ),
            )
            .unwrap();
        }
        // `current` links to a directory already listed: not read twice.
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("bbbb"), root.join("current")).unwrap();
        let mut m = Mirror::open(&root);
        m.poll();
        assert_eq!(m.geneses.len(), 2);
        let names = Names {
            symbols: [(1, "RAMX".to_string())].into(),
        };
        assert_eq!(m.newest().unwrap().chain.id_hex(), hex(&[2u8; 32]));
        for g in &m.geneses {
            assert_eq!(
                g.reports.totals().matched,
                1,
                "{:?}",
                g.reports.first_mismatch
            );
        }
        let listed = api::markets(&m, &names, false);
        assert_eq!(listed["markets"].as_array().unwrap().len(), 1);
        assert_eq!(listed["markets"][0]["market"], "l1-1");
        let all = api::markets(&m, &names, true);
        assert_eq!(all["markets"][1]["market"], "l1-01010101-1");
        assert_eq!(all["markets"][1]["closed"], true);
        let (gi, id) = api::resolve(&m, &names, "l1-1").unwrap();
        let t = api::trades(&m, gi, id, 100, None);
        let t = t["trades"].as_array().unwrap();
        assert_eq!(t.len(), 5);
        assert_eq!(t[0]["signature"], "02020202-m1-p6-f0");
        assert_eq!(t[4]["signature"], "01010101-m1-p4-f0");
        assert_eq!(t[0]["ts"], 2000);
        assert_eq!(t[4]["ts"], 1000);
        let page = api::trades(&m, gi, id, 2, Some("02020202-m1-p4-f0"));
        assert_eq!(page["trades"][0]["signature"], "01010101-m1-p8-f0");
        let old = api::resolve(&m, &names, "l1-01010101-1").unwrap();
        assert_eq!(
            api::trades(&m, old.0, old.1, 100, None)["trades"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        let a = api::account(&m, &names, "l1-account-0");
        assert_eq!(a["markets"][0]["l1"]["netLots"], -2);
        assert_eq!(
            api::account(&m, &names, "someone")["markets"]
                .as_array()
                .unwrap()
                .len(),
            0
        );
        let _ = fs::remove_dir_all(&root);
    }
}
