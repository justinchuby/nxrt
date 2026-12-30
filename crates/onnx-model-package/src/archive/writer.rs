use super::{CompressionMethod, Names, Read, Result, Seek, Write, context, io};
use zip::{ZipWriter, write::SimpleFileOptions};

/// Stream a deterministic STORE archive to a new, empty sink. Supply files in
/// lexical path order. Only publish the returned sink after finish succeeds.
pub struct PackageWriter<W: Write + Seek> {
    zip: ZipWriter<W>,
    names: Names,
    last: Option<String>,
}

impl<W: Write + Seek> PackageWriter<W> {
    pub fn new(sink: W) -> Self {
        Self {
            zip: ZipWriter::new(sink),
            names: Names::default(),
            last: None,
        }
    }

    /// Consume the writer so a failed member cannot be finalized by the caller.
    pub fn add_file(self, name: &str, length: u64, source: impl Read) -> Result<Self> {
        self.add_checked(name, length, source, &mut [] as &mut [io::Empty])
    }

    fn add_checked(
        mut self,
        name: &str,
        length: u64,
        source: impl Read,
        peers: &mut [impl Read],
    ) -> Result<Self> {
        if self
            .last
            .as_deref()
            .is_some_and(|previous| previous >= name)
        {
            return Err(context(
                name,
                "write members in strictly increasing path order",
            ));
        }
        self.names.insert(name)?;
        let options = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored)
            .last_modified_time(zip::DateTime::default())
            .unix_permissions(0o644)
            .large_file(length >= u64::from(u32::MAX))
            .with_alignment(super::PAYLOAD_ALIGNMENT);
        self.zip
            .start_file(name, options)
            .map_err(|e| context(name, e))?;
        let mut source = source.take(length.saturating_add(1));
        let n = if peers.is_empty() {
            io::copy(&mut source, &mut self.zip)
        } else {
            copy_equal(&mut source, peers, &mut self.zip)
        }
        .map_err(|e| context(name, e))?;
        if n != length {
            return Err(context(
                name,
                format_args!("source length {n} differs from declared {length} bytes"),
            ));
        }
        self.last = Some(name.to_owned());
        Ok(self)
    }

    pub fn finish(self) -> Result<W> {
        self.zip
            .finish()
            .map_err(|e| context("finalizing directory", e))
    }
}

// The host chooses a shared path. Prove equality in the same pass that
// writes the member, even if the path looks like a content digest.
fn copy_equal(
    mut source: impl Read,
    peers: &mut [impl Read],
    mut sink: impl Write,
) -> io::Result<u64> {
    let mut bytes = [0; 8192];
    let mut check = [0; 8192];
    let mut copied = 0;
    loop {
        let n = match source.read(&mut bytes) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        for peer in &mut *peers {
            let mut part = peer.take(n.max(1) as u64);
            let mut out = &mut check[..];
            let m = io::copy(&mut part, &mut out)?;
            if m != n as u64 || check[..n] != bytes[..n] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "different prepared payloads cannot share a member, use distinct paths",
                ));
            }
        }
        if n == 0 {
            return Ok(copied);
        }
        sink.write_all(&bytes[..n])?;
        copied += n as u64;
    }
}

impl<R: Read + Seek> super::PackageArchive<R> {
    pub(crate) fn write_prepared<W: Write + Seek, S: Read>(
        &mut self,
        mut sink: W,
        manifest: &[u8],
        mut additions: super::BTreeMap<String, (u64, Vec<S>)>,
    ) -> Result<W> {
        if sink
            .seek(io::SeekFrom::End(0))
            .map_err(|e| context("output", e))?
            != 0
        {
            return Err(context(
                "output",
                "supply a new empty destination for the repacked archive",
            ));
        }
        // Detect aliases even when the incoming ZIP has different casing.
        let mut entries = super::BTreeMap::new();
        let mut check = Names::default();
        for key in self.members.keys() {
            check.insert(key)?;
            entries.insert(key.as_str(), None);
        }
        for (key, (length, sources)) in &mut additions {
            if let Some(existing) = self.members.get(key) {
                if existing.size != *length || key == crate::MANIFEST_FILE {
                    return Err(context(
                        key,
                        "cannot reuse this member, use a distinct prepared path",
                    ));
                }
            } else {
                check.insert(key)?;
            }
            entries.insert(key.as_str(), Some((*length, sources)));
        }
        drop(check);
        let mut writer = PackageWriter::new(sink);
        for (key, addition) in entries {
            writer = if key == crate::MANIFEST_FILE {
                writer.add_file(key, manifest.len() as u64, manifest)?
            } else if let Some(member) = self.members.get(key) {
                let source = self
                    .zip
                    .by_index(member.index)
                    .map_err(|e| context(key, e))?;
                let peers = addition.map_or(&mut [][..], |(_, sources)| sources.as_mut_slice());
                writer.add_checked(key, member.size, source, peers)?
            } else {
                let (length, readers) = addition.expect("new member has readers");
                let (source, peers) = readers.split_first_mut().expect("one reader per export");
                writer.add_checked(key, length, source, peers)?
            };
        }
        writer.finish()
    }
}
