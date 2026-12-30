//! Seekable .nxrtpackage storage. Opening validates structure only. The caller must
//! keep the backing object immutable and decide whether to trust its publisher.
//! A CRC detects accidental corruption, it does not authenticate the package.

mod index;
#[cfg(test)]
mod tests;
mod writer;

pub use writer::PackageWriter;

/// File offset alignment of each STORE payload, independent of host page size.
pub const PAYLOAD_ALIGNMENT: u16 = 4096;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Display;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use zip::{
    CompressionMethod, ZipArchive, ZipReadOptions,
    read::{ArchiveOffset, Config},
};

use crate::{PackageError, validate_portable_reference};
type Result<T> = std::result::Result<T, PackageError>;

fn invalid(reason: impl Display) -> PackageError {
    PackageError::Invalid(format!(
        "{reason}. Repack as a single-disk .nxrtpackage with regular files"
    ))
}
fn context(field: impl Display, error: impl Display) -> PackageError {
    PackageError::Invalid(format!("ZIP {field}: {error}"))
}

/// Admission budgets. Stored weights have no inflation cost and can exceed 4 GiB.
#[derive(Debug, Copy, Clone)]
pub struct Limits {
    pub entries: u64,
    pub index_bytes: u64,
    pub local_header_bytes: u64,
    pub inflated_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            entries: 131_072,
            index_bytes: 64 << 20,
            local_header_bytes: 128 << 20,
            inflated_bytes: 64 << 20,
        }
    }
}

#[derive(Default)]
struct Names(BTreeSet<String>);

fn reserved_device(part: &str) -> bool {
    let stem = part
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    matches!(
        stem.as_str(),
        "AUX" | "PRN" | "CON" | "NUL" | "CONIN$" | "CONOUT$"
    ) || matches!(
        stem.as_bytes(),
        [b'C', b'O', b'M', b'1'..=b'9'] | [b'L', b'P', b'T', b'1'..=b'9']
    )
}

impl Names {
    // Restrict the initial profile to portable ASCII so normalization needs
    // no filesystem access and cannot vary with the host's Unicode tables.
    fn insert(&mut self, name: &str) -> Result<()> {
        validate_portable_reference(Path::new(name))?;
        if !name.is_ascii()
            || name.len() > 4096
            || name.split('/').any(|part| {
                part.is_empty()
                    || reserved_device(part)
                    || part.ends_with(['.', ' '])
                    || part.contains(['<', '>', '"', '|', '?', '*'])
            })
        {
            return Err(invalid(format_args!("non-portable ZIP member {name:?}")));
        }
        let key = name.to_ascii_lowercase();
        let prefix = format!("{key}/");
        if key
            .match_indices('/')
            .any(|(at, _)| self.0.contains(&key[..at]))
            || self
                .0
                .range(prefix.clone()..)
                .next()
                .is_some_and(|next| next.starts_with(&prefix))
            || !self.0.insert(key)
        {
            return Err(invalid(format_args!("colliding ZIP member {name:?}")));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Member {
    index: usize,
    stored_at: Option<u64>,
    size: u64,
}

/// A structural index tied to one seekable source. No extraction or path lookup.
pub struct PackageArchive<R> {
    zip: ZipArchive<R>,
    members: BTreeMap<String, Member>,
    // Share one parsed root while graph selections are live. Raw member
    // readers should never keep a manifest alive on their own.
    pub(super) manifest: std::sync::Weak<crate::Manifest>,
}

fn directory<R: Read + Seek>(
    mut reader: R,
    limits: Limits,
) -> Result<(ZipArchive<R>, index::Index)> {
    let index = index::Index::admit(&mut reader, limits)?;
    let config = Config {
        archive_offset: ArchiveOffset::Known(0),
    };
    let zip = ZipArchive::with_config(config, reader).map_err(|e| context("directory", e))?;
    if zip.len() as u64 != index.count
        || zip.has_duplicate_names()
        || zip.central_directory_start() != index.start
    {
        return Err(invalid("duplicate names or inconsistent ZIP directory"));
    }
    Ok((zip, index))
}

// Preserve absolute ZIP offsets without allocating or synthesizing missing bytes.
struct Tail<'a> {
    bytes: &'a [u8],
    total: u64,
    position: u64,
}

impl Seek for Tail<'_> {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.position = match from {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(n) => self.total.checked_add_signed(n),
            SeekFrom::Current(n) => self.position.checked_add_signed(n),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.position)
    }
}

impl Read for Tail<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.position >= self.total || out.is_empty() {
            return Ok(0);
        }
        let remaining = self.total - self.position;
        if remaining > self.bytes.len() as u64 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "ZIP directory exceeds preview window",
            ));
        }
        let n = (&self.bytes[self.bytes.len() - remaining as usize..]).read(out)?;
        self.position += n as u64;
        Ok(n)
    }
}

/// Unauthenticated directory hints only. No member, local header, manifest or CRC
/// has been verified. Never use these names to open files or authorize execution.
#[derive(Debug)]
pub struct DirectoryPreview {
    pub entries: usize,
    pub declared_bytes: u64,
    pub has_manifest: bool,
    names: BTreeSet<String>,
}

impl DirectoryPreview {
    pub fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// Supply the exact final bytes of an object with the stated total length.
    pub fn from_tail(bytes: &[u8], total: u64, limits: Limits) -> Result<Self> {
        if bytes.len() as u64 > total {
            return Err(invalid("tail longer than archive"));
        }
        let (zip, _) = directory(
            Tail {
                bytes,
                total,
                position: 0,
            },
            limits,
        )?;
        let mut unique = Names::default();
        let mut names = BTreeSet::new();
        let mut declared_bytes = 0u64;
        for i in 0..zip.len() {
            let entry = zip.by_index_data(i).map_err(|e| context(i, e))?;
            let name = entry.name().map_err(|e| context(i, e))?.into_owned();
            unique.insert(&name)?;
            if name.as_bytes() != entry.name_raw() || !entry.is_file() {
                return Err(invalid("expected regular ZIP member names"));
            }
            names.insert(name);
            declared_bytes = declared_bytes
                .checked_add(entry.size())
                .ok_or_else(|| invalid("member sizes overflow"))?;
        }
        Ok(Self {
            entries: zip.len(),
            declared_bytes,
            has_manifest: names.contains(crate::MANIFEST_FILE),
            names,
        })
    }
}

impl<R: Read + Seek> PackageArchive<R> {
    pub fn open(reader: R, limits: Limits) -> Result<Self> {
        let (mut zip, index) = directory(reader, limits)?;
        let mut names = Names::default();
        let mut members = BTreeMap::new();
        let mut spans = Vec::new();
        let mut headers = limits.local_header_bytes;
        let mut inflated = limits.inflated_bytes;
        for i in 0..zip.len() {
            let entry = zip.by_index_data(i).map_err(|e| context(i, e))?;
            let name = entry.name().map_err(|e| context(i, e))?.into_owned();
            names.insert(&name)?;
            let mode = entry.unix_mode().unwrap_or_default() & 0o170000;
            if name.as_bytes() != entry.name_raw()
                || !entry.is_file()
                || !matches!(mode, 0 | 0o100000)
            {
                return Err(invalid(format_args!(
                    "aliased or special ZIP member {name:?}"
                )));
            }
            let size = entry.size();
            let compressed = entry.compressed_size();
            let stored = match entry.compression() {
                CompressionMethod::Stored if size == compressed => true,
                CompressionMethod::Deflated => {
                    inflated = inflated.checked_sub(size).ok_or_else(|| {
                        invalid(format_args!(
                            "ZIP member {name:?} exceeds total DEFLATE budget of {} bytes",
                            limits.inflated_bytes
                        ))
                    })?;
                    false
                }
                method => {
                    return Err(invalid(format_args!(
                        "unsupported ZIP method or inconsistent size for {name:?} ({method:?})"
                    )));
                }
            };
            let flags = entry.flags().as_u16();
            let allowed = if stored { 0x800 } else { 0x806 };
            if flags & !allowed != 0 {
                return Err(invalid(format_args!(
                    "unsupported ZIP flags {flags:#x} for {name:?}"
                )));
            }
            let start = entry.header_start();
            if start >= index.start {
                return Err(invalid(format_args!(
                    "local header inside directory for {name:?}"
                )));
            }
            let options = ZipReadOptions::new().enforce_header_consistency(true);
            let file = zip
                .by_index_with_options(i, options)
                .map_err(|e| context(&name, e))?;
            let data = file
                .data_start()
                .ok_or_else(|| invalid(format_args!("missing ZIP data offset for {name:?}")))?;
            headers = data
                .checked_sub(start)
                .and_then(|n| headers.checked_sub(n))
                .ok_or_else(|| {
                    invalid(format_args!(
                        "ZIP local headers exceed {} bytes at {name:?}",
                        limits.local_header_bytes
                    ))
                })?;
            let end = data
                .checked_add(compressed)
                .filter(|&end| end <= index.start)
                .ok_or_else(|| {
                    invalid(format_args!(
                        "ZIP member {name:?} exceeds payload area at {data}+{compressed}"
                    ))
                })?;
            spans.push((start, end, i));
            members.insert(
                name,
                Member {
                    index: i,
                    stored_at: stored.then_some(data),
                    size,
                },
            );
        }
        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(invalid(format_args!(
                    "overlapping ZIP members {} and {}",
                    pair[0].2, pair[1].2
                )));
            }
        }
        Ok(Self {
            zip,
            members,
            manifest: Default::default(),
        })
    }

    pub(super) fn shared_manifest(&self, limit: u64) -> Option<std::sync::Arc<crate::Manifest>> {
        let manifest = self.manifest.upgrade()?;
        // On a tighter limit let the regular reader report the size error.
        (self.members.get(crate::MANIFEST_FILE)?.size <= limit).then_some(manifest)
    }

    /// Paths and logical lengths in bytes, in stable order.
    pub fn members(&self) -> impl Iterator<Item = (&str, u64)> {
        self.members.iter().map(|(name, m)| (name.as_str(), m.size))
    }

    fn member(&self, name: &str) -> Result<Member> {
        self.members
            .get(name)
            .copied()
            .ok_or_else(|| context(name, "member not found, check the package reference"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.members.contains_key(name)
    }

    /// The stored interval for a complete member. This checks structure only.
    pub fn stored_range_unverified_full(&self, name: &str) -> Result<Range<u64>> {
        self.stored_range_unverified(name, 0..self.member(name)?.size)
    }

    /// Translate a logical byte range to the same backing object. Does not verify content.
    pub fn stored_range_unverified(&self, name: &str, range: Range<u64>) -> Result<Range<u64>> {
        let m = self.member(name)?;
        let base = m.stored_at.ok_or_else(|| {
            context(
                name,
                "use a bounded full read for DEFLATE, or repack with STORE",
            )
        })?;
        if range.start > range.end || range.end > m.size {
            return Err(context(
                name,
                format_args!("requested range {range:?} outside 0..{}", m.size),
            ));
        }
        // Opening proved that base + size is within the archive.
        Ok(base + range.start..base + range.end)
    }

    /// Read only the requested STORE bytes. For untrusted input first verify
    /// the entire member or authenticate the range independently.
    pub fn read_range_unverified(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or_else(|| context(name, "range overflows u64"))?;
        self.stored_range_unverified(name, offset..end)?;
        let m = self.member(name)?;
        let mut reader = self
            .zip
            .by_index_seek(m.index)
            .map_err(|e| context(name, e))?;
        reader
            .seek(SeekFrom::Start(offset))
            .and_then(|_| reader.read_exact(out))
            .map_err(|e| context(format_args!("{name} bytes {offset}..{end}"), e))
    }

    /// Decode one small member, checking the declared size and ZIP CRC at EOF.
    pub fn read(&mut self, name: &str, limit: u64) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        self.copy(name, limit, &mut bytes)?;
        Ok(bytes)
    }

    /// Stream one bounded member through CRC verification. The sink can
    /// contain unverified bytes until this returns successfully. Discard it
    /// on any error and authenticate executable content separately.
    pub fn copy(&mut self, name: &str, limit: u64, out: impl Write) -> Result<u64> {
        let member = self.member(name)?;
        if member.size > limit {
            return Err(context(
                name,
                format_args!("{} bytes exceed read limit {limit}", member.size),
            ));
        }
        Self::copy_checked(&mut self.zip, name, member, out)?;
        Ok(member.size)
    }

    fn copy_checked(
        zip: &mut ZipArchive<R>,
        name: &str,
        m: Member,
        mut out: impl Write,
    ) -> Result<()> {
        let mut file = zip.by_index(m.index).map_err(|e| context(name, e))?;
        let n =
            io::copy(&mut file.by_ref().take(m.size), &mut out).map_err(|e| context(name, e))?;
        // Poll EOF for the CRC without ever forwarding a byte past the cap.
        if file.read(&mut [0]).map_err(|e| context(name, e))? != 0 {
            return Err(context(
                name,
                format_args!("decoded more than {} declared bytes", m.size),
            ));
        }
        if n != m.size {
            return Err(context(
                name,
                format_args!("decoded {n} bytes, expected {}", m.size),
            ));
        }
        Ok(())
    }

    /// Stream one member through the ZIP CRC checker without retaining its content.
    pub fn verify(&mut self, name: &str) -> Result<()> {
        let m = self.member(name)?;
        Self::copy_checked(&mut self.zip, name, m, io::sink())
    }

    pub fn verify_all(&mut self) -> Result<()> {
        for (name, &m) in &self.members {
            Self::copy_checked(&mut self.zip, name, m, io::sink())?;
        }
        Ok(())
    }
}
