//! One publication boundary for workflow directory packing and direct imports.
use anyhow::{Context, Result, ensure};
use onnx_model_package::archive::{Limits, PackageArchive, PackageWriter};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};

pub(crate) type Writer<'a> = PackageWriter<&'a mut File>;

pub(crate) fn add_path<'a>(writer: Writer<'a>, name: &str, path: &Path) -> Result<Writer<'a>> {
    let source =
        File::open(path).with_context(|| format!("open package input {}", path.display()))?;
    let info = source.metadata()?;
    ensure!(
        info.is_file(),
        "expected a regular file at {}",
        path.display()
    );
    Ok(writer.add_file(name, info.len(), source)?)
}

/// Never expose a partial archive or replace an existing destination.
/// Check the finished index without a second full scan of the weight bytes.
pub(crate) fn publish(path: &Path, write: impl FnOnce(Writer<'_>) -> Result<()>) -> Result<()> {
    ensure!(
        nxrt_loader::archive::is_archive_path(path),
        "choose an output ending in .nxrtpackage"
    );
    ensure!(
        !path.try_exists()?,
        "{} already exists, choose an unused package name",
        path.display()
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .with_context(|| format!("stage archive under {}", parent.display()))?;
    write(PackageWriter::new(tmp.as_file_mut()))?;
    tmp.as_file().sync_all()?;
    {
        let index = PackageArchive::open(tmp.as_file_mut(), Limits::default())?;
        for (name, _) in index.members() {
            let range = index.stored_range_unverified_full(name)?;
            ensure!(
                range
                    .start
                    .is_multiple_of(u64::from(onnx_model_package::archive::PAYLOAD_ALIGNMENT)),
                "unaligned ZIP payload for {name}, check the package writer"
            );
        }
    }
    tmp.persist_noclobber(path).with_context(|| {
        format!(
            "publish {}, choose an unused package filename",
            path.display()
        )
    })?;
    Ok(())
}

/// Pack a stable, dedicated workflow tree. Imported single-variant wrappers
/// are projected to the workflow root expected by PipelineAssets.
pub fn pack_directory(source: &Path, destination: &Path) -> Result<()> {
    use onnx_model_package::{ComponentReference, ModelPackage};
    ensure!(
        source.symlink_metadata()?.is_dir(),
        "select a regular package directory: {}",
        source.display()
    );
    let mut root = source.to_owned();
    if nxrt_metadata::parser::find_metadata_path(source).is_none() {
        ensure!(
            source
                .join("manifest.json")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file()),
            "expected a workflow directory or an imported package with a regular manifest.json"
        );
        let package = ModelPackage::open(source)
            .context("expected a workflow directory or an imported package with manifest.json")?;
        let m = package.manifest();
        let portable = matches!(
            m.components.get("model"),
            Some(ComponentReference::Inline(c)) if c.variants.len() == 1
                && c.variants.get("portable").is_some_and(|v| v.variant_directory == "portable")
        );
        ensure!(
            m.components.len() == 1 && m.shared_assets.is_empty() && portable,
            "select one self-contained workflow directory explicitly for multi-variant or shared-asset packages"
        );
        root = source.join("portable");
        ensure!(
            root.symlink_metadata()?.is_dir(),
            "expected a regular portable directory"
        );
    }
    ensure!(
        nxrt_metadata::METADATA_FILE_NAMES
            .iter()
            .filter(|name| root.join(name).is_file())
            .count()
            == 1,
        "supply exactly one inference metadata document under {}",
        root.display()
    );
    let mut pending = vec![root.clone()];
    let mut files = BTreeMap::<String, PathBuf>::new();
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)
            .with_context(|| format!("list package directory {}", dir.display()))?
        {
            let entry = entry?;
            let kind = entry.file_type()?;
            let path = entry.path();
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            ensure!(
                kind.is_file(),
                "remove links and special files from the package: {}",
                path.display()
            );
            let name = path
                .strip_prefix(&root)?
                .to_str()
                .context("use portable UTF-8 package member names")?
                .replace(std::path::MAIN_SEPARATOR, "/");
            files.insert(name, path);
            ensure!(
                files.len() as u64 <= Limits::default().entries,
                "too many files for one package, split the workflow tree"
            );
        }
    }
    publish(destination, |mut writer| {
        for (name, path) in files {
            writer = add_path(writer, &name, &path)?;
        }
        writer.finish()?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_members_and_failed_publications() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("source");
        fs::create_dir_all(input.join("assets")).unwrap();
        fs::write(input.join("assets/tokenizer.json"), b"asset").unwrap();
        let path = temp.path().join("workflow.nxrtpackage");
        assert!(pack_directory(&input, &path).is_err());
        fs::write(input.join("inference_metadata.json"), b"{}").unwrap();
        fs::write(input.join("é"), b"bad").unwrap();
        assert!(pack_directory(&input, &path).is_err());
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 1);
        fs::remove_file(input.join("é")).unwrap();
        #[cfg(unix)]
        {
            let link = input.join("pointer");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            assert!(pack_directory(&input, &path).is_err());
            fs::remove_file(link).unwrap();
        }
        pack_directory(&input, &path).unwrap();
        let mut z = PackageArchive::open(File::open(&path).unwrap(), Limits::default()).unwrap();
        assert_eq!(z.read("assets/tokenizer.json", 5).unwrap(), b"asset");
    }
}
