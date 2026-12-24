//! Admission checks the ZIP library does not expose as read options.
//! Bound the index *before* giving the reader to ZipArchive. Require one
//! unambiguous, contiguous, single-disk central directory at the end.

use super::{Limits, Read, Result, Seek, SeekFrom, context, invalid};

fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}
fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from(word(bytes, at)) | u32::from(word(bytes, at + 2)) << 16
}
fn wide(bytes: &[u8], at: usize) -> u64 {
    u64::from(dword(bytes, at)) | u64::from(dword(bytes, at + 4)) << 32
}

fn read_at(reader: &mut (impl Read + Seek), offset: u64, buf: &mut [u8]) -> Result<()> {
    reader
        .seek(SeekFrom::Start(offset))
        .and_then(|_| reader.read_exact(buf))
        .map_err(|e| context(format_args!("index at byte {offset}"), e))
}

pub(super) struct Index {
    pub start: u64,
    pub count: u64,
    bytes: u64,
}

impl Index {
    pub fn admit(reader: &mut (impl Read + Seek), limits: Limits) -> Result<Self> {
        const END: &[u8] = b"PK\x05\x06";
        let len = reader
            .seek(SeekFrom::End(0))
            .map_err(|e| context("archive size", e))?;
        let mut pos = len
            .checked_sub(22)
            .ok_or_else(|| invalid("truncated ZIP footer"))?;
        let mut end = [0; 22];
        read_at(reader, pos, &mut end)?;
        if !end.starts_with(END) || word(&end, 20) != 0 {
            let mut tail = vec![0; len.min(22 + u64::from(u16::MAX)) as usize];
            read_at(reader, len - tail.len() as u64, &mut tail)?;
            let at = tail
                .windows(4)
                .rposition(|bytes| bytes == END)
                .ok_or_else(|| invalid("missing ZIP footer"))?;
            let suffix = &tail[at..];
            if suffix.len() < 22 || suffix.len() != 22 + usize::from(word(suffix, 20)) {
                return Err(invalid("truncated or ambiguous ZIP comment"));
            }
            end.copy_from_slice(&suffix[..22]);
            pos = len - suffix.len() as u64;
        }
        if dword(&end, 4) != 0 || word(&end, 8) != word(&end, 10) {
            return Err(invalid("multi-disk ZIP is unsupported"));
        }
        let mut index = Self {
            count: word(&end, 10).into(),
            bytes: dword(&end, 12).into(),
            start: dword(&end, 16).into(),
        };
        if let Some(offset) = pos.checked_sub(20) {
            let mut locator = [0; 20];
            read_at(reader, offset, &mut locator)?;
            if locator.starts_with(b"PK\x06\x07") {
                pos = wide(&locator, 8);
                if dword(&locator, 4) != 0
                    || dword(&locator, 16) != 1
                    || pos.checked_add(56) != Some(offset)
                {
                    return Err(invalid("expected one disk and a fixed ZIP64 footer"));
                }
                let mut record = [0; 56];
                read_at(reader, pos, &mut record)?;
                if !record.starts_with(b"PK\x06\x06")
                    || wide(&record, 4) != 44
                    || wide(&record, 16) != 0
                    || wide(&record, 24) != wide(&record, 32)
                {
                    return Err(invalid("invalid ZIP64 footer"));
                }
                let large = Self {
                    count: wide(&record, 32),
                    bytes: wide(&record, 40),
                    start: wide(&record, 48),
                };
                if index.count != u64::from(u16::MAX) && index.count != large.count
                    || index.bytes != u64::from(u32::MAX) && index.bytes != large.bytes
                    || index.start != u64::from(u32::MAX) && index.start != large.start
                {
                    return Err(invalid("ZIP and ZIP64 directory fields disagree"));
                }
                index = large;
            }
        }
        if index.start.checked_add(index.bytes) != Some(pos)
            || index.count > index.bytes / 46
            || index.bytes > limits.index_bytes
            || index.count > limits.entries
        {
            return Err(invalid(format_args!(
                "invalid or excessive ZIP directory at {} ({} entries, {} bytes, limits {limits:?})",
                index.start, index.count, index.bytes
            )));
        }

        // The library follows the declared count. Ensure variable fields
        // cannot take the parser outside the admitted span or hide entries.
        let mut offset = index.start;
        for _ in 0..index.count {
            let mut header = [0; 46];
            read_at(reader, offset, &mut header)?;
            if !header.starts_with(b"PK\x01\x02") || word(&header, 34) != 0 {
                return Err(invalid(format_args!(
                    "bad or split ZIP directory entry at {offset}"
                )));
            }
            let size = 46
                + u64::from(word(&header, 28))
                + u64::from(word(&header, 30))
                + u64::from(word(&header, 32));
            offset = offset
                .checked_add(size)
                .filter(|&end| end <= pos)
                .ok_or_else(|| invalid("central header exceeds ZIP directory"))?;
        }
        if offset != pos {
            return Err(invalid("entry count does not cover ZIP directory"));
        }
        Ok(index)
    }
}
