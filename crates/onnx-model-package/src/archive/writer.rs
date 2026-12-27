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
    pub fn add_file(mut self, name: &str, length: u64, source: impl Read) -> Result<Self> {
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
            .with_alignment(4096);
        self.zip
            .start_file(name, options)
            .map_err(|e| context(name, e))?;
        let n = io::copy(&mut source.take(length.saturating_add(1)), &mut self.zip)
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

impl<R: Read + Seek> super::PackageArchive<R> {
    pub(crate) fn write_prepared<W: Write + Seek>(
        &mut self,
        mut sink: W,
        manifest: &[u8],
        name: &str,
        payload: &[u8],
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
        let mut names = self.members.keys().map(String::as_str).collect::<Vec<_>>();
        let mut check = Names::default();
        check.insert(name)?;
        for key in &names {
            check.insert(key)?;
        }
        drop(check);
        names.insert(names.partition_point(|&key| key < name), name);
        let mut writer = PackageWriter::new(sink);
        for key in names {
            writer = if key == crate::MANIFEST_FILE {
                writer.add_file(key, manifest.len() as u64, manifest)?
            } else if key == name {
                writer.add_file(key, payload.len() as u64, payload)?
            } else {
                let member = self.members[key];
                let source = self
                    .zip
                    .by_index(member.index)
                    .map_err(|e| context(key, e))?;
                writer.add_file(key, member.size, source)?
            };
        }
        writer.finish()
    }
}
