//! The journal log's framing, reimplemented from `tensor-gpu/src/storage.rs`
//! (this crate must not depend on `tensor-gpu`). The archive files
//! `journal-log-<20-digit sequence>.journal`, joined in name order, are the log:
//!
//! ```text
//! group   = "TCJLOG01" | sequence u64 | body bytes u32 | entries u32
//!           | body crc32c u32 | header crc32c u32 (of the 28 bytes before) | entry*
//! entry   = market u32 | validator u32 | offset u64 | length u32
//!           | crc32c u32 (of the 20 bytes before and the record) | record
//! ```
//!
//! Every check here is reported; nothing that fails one is skipped silently.
//! After an error the reader stops: what came before stays, nothing after is
//! read.
use std::collections::HashMap;

pub const MAGIC: [u8; 8] = *b"TCJLOG01";
pub const GROUP_HEADER: usize = 32;
pub const ENTRY_HEADER: usize = 24;

/// CRC-32C (Castagnoli).
pub fn crc32c(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0x82F6_3B78 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    !bytes.iter().fold(!0u32, |c, &b| {
        TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8)
    })
}

pub fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
pub fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// One entry: a whole record of journal (market, validator).
#[derive(Clone, Debug)]
pub struct Entry {
    pub market: u32,
    pub validator: u32,
    pub offset: u64,
    pub group: u64,
    pub record: Vec<u8>,
}

/// Reads the log as its bytes arrive, group by group.
#[derive(Default)]
pub struct LogReader {
    buf: Vec<u8>,
    /// Log bytes consumed (complete, checked groups).
    pub complete: u64,
    pub last_group: u64,
    pub groups: u64,
    pub entries: u64,
    /// Each journal's length so far: the next entry's offset must equal it.
    lengths: HashMap<(u32, u32), u64>,
    pub error: Option<String>,
}

impl LogReader {
    /// Bytes waiting for the rest of their group.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    /// Append log bytes and return the entries of every group they complete.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Entry> {
        let mut out = Vec::new();
        if self.error.is_some() {
            return out;
        }
        self.buf.extend_from_slice(bytes);
        let mut at = 0usize;
        loop {
            let rest = &self.buf[at..];
            if rest.len() < GROUP_HEADER {
                break;
            }
            let where_ = self.complete + at as u64;
            if rest[..8] != MAGIC {
                self.error = Some(format!("log byte {where_}: no group magic"));
                break;
            }
            if u32_at(rest, 28) != crc32c(&rest[..28]) {
                self.error = Some(format!("log byte {where_}: group header CRC-32C mismatch"));
                break;
            }
            let sequence = u64_at(rest, 8);
            if sequence != self.last_group + 1 {
                self.error = Some(format!(
                    "log byte {where_}: group sequence {sequence} after {}",
                    self.last_group
                ));
                break;
            }
            let length = u32_at(rest, 16) as usize;
            let count = u32_at(rest, 20) as usize;
            if rest.len() < GROUP_HEADER + length {
                break; // the rest of the group has not arrived yet
            }
            let body = &rest[GROUP_HEADER..GROUP_HEADER + length];
            if u32_at(rest, 24) != crc32c(body) {
                self.error = Some(format!(
                    "log byte {where_}: group {sequence} body CRC-32C mismatch"
                ));
                break;
            }
            if count == 0 {
                self.error = Some(format!(
                    "log byte {where_}: group {sequence} has no entries"
                ));
                break;
            }
            let mut cursor = 0usize;
            let mut group_entries = Vec::with_capacity(count);
            let mut lengths = self.lengths.clone();
            let mut bad = None;
            for i in 0..count {
                if body.len() < cursor + ENTRY_HEADER {
                    bad = Some(format!("group {sequence} entry {i}: truncated header"));
                    break;
                }
                let head = &body[cursor..cursor + ENTRY_HEADER];
                let record_len = u32_at(head, 16) as usize;
                let start = cursor + ENTRY_HEADER;
                if body.len() < start + record_len {
                    bad = Some(format!("group {sequence} entry {i}: record past the body"));
                    break;
                }
                let record = &body[start..start + record_len];
                let mut check = head[..20].to_vec();
                check.extend_from_slice(record);
                if u32_at(head, 20) != crc32c(&check) {
                    bad = Some(format!(
                        "group {sequence} entry {i}: entry CRC-32C mismatch"
                    ));
                    break;
                }
                let (market, validator, offset) =
                    (u32_at(head, 0), u32_at(head, 4), u64_at(head, 8));
                let length = lengths.entry((market, validator)).or_insert(0);
                if offset != *length {
                    bad = Some(format!(
                        "group {sequence} entry {i}: journal ({market},{validator}) offset {offset}, expected {length}"
                    ));
                    break;
                }
                *length += record_len as u64;
                group_entries.push(Entry {
                    market,
                    validator,
                    offset,
                    group: sequence,
                    record: record.to_vec(),
                });
                cursor = start + record_len;
            }
            if bad.is_none() && cursor != body.len() {
                bad = Some(format!(
                    "group {sequence}: {} bytes after its entries",
                    body.len() - cursor
                ));
            }
            if let Some(why) = bad {
                self.error = Some(format!("log byte {where_}: {why}"));
                break;
            }
            self.lengths = lengths;
            self.last_group = sequence;
            self.groups += 1;
            self.entries += group_entries.len() as u64;
            out.extend(group_entries);
            at += GROUP_HEADER + length;
        }
        self.buf.drain(..at);
        self.complete += at as u64;
        out
    }
}

/// Frame one group, as the storage helper does (tests only, here and in other modules).
pub fn frame_group(sequence: u64, entries: &[(u32, u32, u64, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (market, validator, offset, record) in entries {
        let mut head = Vec::new();
        head.extend_from_slice(&market.to_le_bytes());
        head.extend_from_slice(&validator.to_le_bytes());
        head.extend_from_slice(&offset.to_le_bytes());
        head.extend_from_slice(&(record.len() as u32).to_le_bytes());
        let mut check = head.clone();
        check.extend_from_slice(record);
        head.extend_from_slice(&crc32c(&check).to_le_bytes());
        body.extend_from_slice(&head);
        body.extend_from_slice(record);
    }
    let mut group = Vec::from(MAGIC.as_slice());
    group.extend_from_slice(&sequence.to_le_bytes());
    group.extend_from_slice(&(body.len() as u32).to_le_bytes());
    group.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    group.extend_from_slice(&crc32c(&body).to_le_bytes());
    let header = crc32c(&group[..28]);
    group.extend_from_slice(&header.to_le_bytes());
    group.extend_from_slice(&body);
    group
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0);
    }

    #[test]
    fn groups_split_anywhere_read_the_same() {
        let a = frame_group(1, &[(1, 0, 0, b"abc"), (1, 1, 0, b"de")]);
        let b = frame_group(2, &[(1, 0, 3, b"fgh")]);
        let all = [a.clone(), b.clone()].concat();
        for cut in 0..all.len() {
            let mut r = LogReader::default();
            let mut got = r.push(&all[..cut]);
            got.extend(r.push(&all[cut..]));
            assert!(r.error.is_none(), "{:?}", r.error);
            assert_eq!(got.len(), 3);
            assert_eq!(got[2].record, b"fgh");
            assert_eq!(r.last_group, 2);
            assert_eq!(r.pending(), 0);
        }
    }

    #[test]
    fn every_check_reports() {
        let a = frame_group(1, &[(1, 0, 0, b"abc")]);
        // a flipped record byte: entry CRC (body CRC first)
        let mut bad = a.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        let mut r = LogReader::default();
        assert!(r.push(&bad).is_empty());
        assert!(r.error.as_ref().unwrap().contains("body CRC"));
        // out of sequence
        let mut r = LogReader::default();
        r.push(&a);
        r.push(&frame_group(3, &[(1, 0, 3, b"x")]));
        assert!(r.error.as_ref().unwrap().contains("sequence 3 after 1"));
        // offset gap
        let mut r = LogReader::default();
        r.push(&a);
        r.push(&frame_group(2, &[(1, 0, 4, b"x")]));
        assert!(r.error.as_ref().unwrap().contains("offset 4, expected 3"));
        // header damage
        let mut bad = a.clone();
        bad[9] ^= 1;
        let mut r = LogReader::default();
        r.push(&bad);
        assert!(r.error.as_ref().unwrap().contains("header CRC"));
    }
}
