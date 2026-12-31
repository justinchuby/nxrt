//! Bind portable names by component identity and reopen the entire selected
//! program set through one source and one external-weight mapping scope.
use super::{ModelFormat, WeightExport, publish};
use anyhow::{Context, Result, bail, ensure};
use nxrt_loader::{Model, OnnxLoadLimits, PackageGraphs, PackageMembers, PackageRoot, WeightStore};
use nxrt_metadata::program::{resolve::ResolvedPackage, *};
use nxrt_mobius::{
    assembly::{ModelArtifact, ModelAssembly},
    component::ComponentArtifact,
};
use onnx_model_package::{ModelPackage, SelectionRequest};
use std::{fs, io::Read, path::Path};

pub type Product = ModelArtifact<WeightStore, ResolvedPackage>;
const PROPERTY: &str = "nxrt.inference_metadata";

pub fn write(
    product: &Product,
    path: &Path,
    format: ModelFormat,
    mode: WeightExport,
) -> Result<()> {
    let checked = product
        .metadata()
        .context("publication needs an assembled program")?
        .declaration();
    let models = product
        .components()
        .map(|(k, c)| {
            (
                k,
                Model::new(c.component().graph()).with_weights(c.weights()),
            )
        })
        .collect::<NamesByRef<_>>();
    let paths = models
        .keys()
        .enumerate()
        .map(|(i, &k)| (k.to_owned(), format!("graph-{i}.{}", format.extension())))
        .collect::<Names<_>>();
    let document = checked.relocated(&paths, Limits::default())?;
    let json = serde_json::to_string_pretty(document.document())?;
    ensure!(
        json.len() <= Limits::default().source_bytes,
        "serialized inference document exceeds the portable limit, reduce the declaration"
    );
    let primary = paths
        .get(product.primary_id())
        .context("assembly lost its primary graph, bind all components")?;
    publish(
        path,
        primary,
        &json,
        paths.iter().map(|(k, v)| (v.as_str(), &models[k.as_str()])),
        product
            .assets()
            .iter()
            .map(|(k, v)| (k.as_str(), &v[..]))
            .collect(),
        mode,
    )
}
type NamesByRef<'a, T> = std::collections::BTreeMap<&'a str, T>;

fn compare(a: &Document, b: &Document, left: &str, right: &str) -> Result<()> {
    if a == b {
        return Ok(());
    }
    fn difference(a: &serde_json::Value, b: &serde_json::Value) -> String {
        match (a, b) {
            (serde_json::Value::Object(x), serde_json::Value::Object(y)) => {
                for key in x.keys().chain(y.keys()) {
                    if x.get(key) != y.get(key) {
                        return format!(".{key}{}", difference(&a[key], &b[key]));
                    }
                }
            }
            (serde_json::Value::Array(x), serde_json::Value::Array(y)) => {
                for i in 0..x.len().max(y.len()) {
                    if x.get(i) != y.get(i) {
                        return format!("[{i}]{}", difference(&a[i], &b[i]));
                    }
                }
            }
            _ => {}
        }
        String::new()
    }
    bail!(
        "conflicting inference declarations at {left} and {right}, reconcile document{}",
        difference(&serde_json::to_value(a)?, &serde_json::to_value(b)?)
    )
}

fn read_file(path: &Path, max: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let file =
        fs::File::open(path).with_context(|| format!("open package member {}", path.display()))?;
    ensure!(
        file.metadata()?.is_file(),
        "{} must be a regular package member",
        path.display()
    );
    file.take((max as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max,
        "{} exceeds {max} bytes, reduce the member or increase its limit",
        path.display()
    );
    Ok(bytes)
}

fn embedded(
    props: &[(String, String)],
    path: &Path,
    limits: Limits,
) -> Result<Option<CheckedDocument>> {
    let mut found = None;
    for (_, text) in props.iter().filter(|(k, _)| k == PROPERTY) {
        ensure!(
            found.is_none(),
            "duplicate {PROPERTY} in {}, keep one declaration",
            path.display()
        );
        found =
            Some(parse(text, limits).with_context(|| format!("{}:{PROPERTY}", path.display()))?);
    }
    Ok(found)
}

/// Open a directory, a flat workflow archive or a loose graph. Select a
/// graph explicitly where the container supplies no primary identity.
/// The entry point is always selected independently of that graph.
pub fn open(path: &Path, primary: &str, limits: Limits, onnx: &OnnxLoadLimits) -> Result<Product> {
    open_with_assets(path, primary, limits, onnx, &[], 0)
}

/// Contracts select the assets they need. Read all requested resources
/// from the graph source and retain the actual bytes for the binding.
pub fn open_with_assets(
    path: &Path,
    primary: &str,
    limits: Limits,
    onnx: &OnnxLoadLimits,
    assets: &[&str],
    mut remaining: usize,
) -> Result<Product> {
    let path = path.canonicalize()?;
    let mut selected = None;
    let mut declaration = None;
    let mut loose = None;
    let archive = if path.is_file() && nxrt_loader::archive::is_archive_path(&path) {
        Some(std::sync::Arc::new(nxrt_loader::archive::Members::open(
            &path,
        )?))
    } else {
        None
    };
    let root = if archive.is_some() {
        path.clone()
    } else if path.is_file() {
        loose = Some(path.clone());
        path.parent()
            .context("loose model needs a parent")?
            .to_path_buf()
    } else if path.join("manifest.json").try_exists()? {
        let package = ModelPackage::open_bounded(&path, onnx.text_bytes.get() as u64)?;
        let index = package.select_index(
            package.manifest().model_component_name()?,
            &SelectionRequest::default(),
        )?;
        selected = Some(index.model_path()?);
        let file = index
            .inference_metadata_path()?
            .context("manifest needs an explicit inference_metadata path")?;
        declaration = Some(file.clone());
        file.parent()
            .context("missing metadata directory")?
            .to_path_buf()
    } else {
        path.clone()
    };
    let mut doc: Option<(String, CheckedDocument)> = None;
    let mut accept = |name: String, checked: CheckedDocument| -> Result<()> {
        if let Some((prior, existing)) = &doc {
            compare(existing.document(), checked.document(), prior, &name)?
        } else {
            doc = Some((name, checked))
        }
        Ok(())
    };
    for name in nxrt_metadata::METADATA_FILE_NAMES {
        let source = root.join(name);
        let data = if let Some(a) = &archive {
            if !a.contains(name)? {
                continue;
            }
            a.read(Path::new(name), limits.source_bytes as u64)?
        } else {
            if !source.try_exists()? {
                continue;
            }
            let actual = source.canonicalize()?;
            ensure!(
                actual.starts_with(&root),
                "sidecar {} escapes the package",
                source.display()
            );
            if declaration.as_ref() == Some(&actual) {
                declaration = None;
            }
            read_file(&actual, limits.source_bytes)?
        };
        accept(
            source.display().to_string(),
            parse(std::str::from_utf8(&data)?, limits)?,
        )?;
    }
    if let Some(file) = declaration {
        accept(
            file.display().to_string(),
            parse(
                std::str::from_utf8(&read_file(&file, limits.source_bytes)?)?,
                limits,
            )?,
        )?;
    }
    let scope = match &archive {
        Some(source) => PackageRoot::Members {
            label: root.as_path().into(),
            source: source.clone(),
        },
        None => PackageRoot::Directory(root.as_path().into()),
    };
    let mut graphs = PackageGraphs::new(scope, None);
    let mut first = None;
    if let Some(file) = loose {
        let mut props = vec![];
        let pair = graphs.source_with_properties(&file, &[], onnx, PROPERTY, &mut props)?;
        if let Some(checked) = embedded(&props, &file, limits)? {
            accept(file.display().to_string(), checked)?;
        }
        selected = Some(file);
        first = Some(pair);
    }
    let (origin, checked) =
        doc.context("supply an inference sidecar or an embedded declaration")?;
    let Some(Component::Graph { graph, .. }) = checked.document().components.get(primary) else {
        bail!("select a declared primary graph component, got {primary}")
    };
    if let Some(file) = selected {
        ensure!(
            root.join(graph) == file,
            "primary component {primary} points to {graph}, expected {}",
            file.display()
        )
    }
    let mut load = |key: &str, name: &str| -> Result<_> {
        let file = root.join(name);
        let mut props = vec![];
        let graph = graphs
            .source_with_properties(&file, &[], onnx, PROPERTY, &mut props)
            .with_context(|| format!("components.{key}: load {name}"))?;
        if let Some(other) = embedded(&props, &file, limits)? {
            compare(
                checked.document(),
                other.document(),
                &origin,
                &format!("{}:{PROPERTY}", file.display()),
            )?;
        }
        Ok(graph)
    };
    let (g, w) = match first {
        Some(pair) => pair,
        None => load(primary, graph)?,
    };
    let mut assembly = ModelAssembly::new(primary, ComponentArtifact::from_graph(g), w);
    for (key, c) in &checked.document().components {
        if key != primary
            && let Component::Graph { graph, .. } = c
        {
            let (g, w) = load(key, graph)?;
            assembly = assembly.component(key, ComponentArtifact::from_graph(g), w)?;
        }
    }
    for &name in assets {
        ensure!(
            nxrt_metadata::schema::is_package_artifact_path(name),
            "invalid asset {name:?}, select a package-relative member"
        );
        let data = if let Some(source) = &archive {
            source.read(Path::new(name), remaining as u64)?
        } else {
            let file = root
                .join(name)
                .canonicalize()
                .with_context(|| format!("resolve required asset {name}"))?;
            ensure!(
                file.starts_with(&root),
                "asset {name} escapes its declaration directory"
            );
            read_file(&file, remaining)?
        };
        remaining = remaining
            .checked_sub(data.len())
            .context("asset budget exceeded, increase the admitted byte limit")?;
        assembly = assembly.asset(name, data.into())?;
    }
    Ok(assembly.finish_program(checked)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Graph, Node, NodeId};
    use nxrt_mobius::assembly::program::direct_program;
    use std::sync::Arc;

    fn graph(size: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = g.create_named_value("x", DataType::Float32, vec![size.into()]);
        let y = g.create_named_value("y", DataType::Float32, vec![size.into()]);
        g.add_input(x);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        g.add_output(y);
        g
    }

    fn fixture() -> Result<Product> {
        let main = graph(3);
        let peer = graph(4);
        let mut doc = direct_program("predict", "z", "core.onnx", &main)?;
        let side = direct_program("inspect", "a", "aux.onnx", &peer)?;
        doc.programs.extend(side.programs);
        doc.components.extend(side.components);
        let weights = Arc::new(WeightStore::new());
        Ok(
            ModelAssembly::new("z", ComponentArtifact::from_graph(main), weights.clone())
                .component("a", ComponentArtifact::from_graph(peer), weights)?
                .asset("assets/item.txt", vec![7u8].into())?
                .finish_program(doc.check(Limits::default())?)?,
        )
    }

    fn read(path: &Path, key: &str) -> Result<Product> {
        open(path, key, Limits::default(), &OnnxLoadLimits::default())
    }

    #[test]
    fn reopen_all_peers_independently_of_sort_order() -> Result<()> {
        let product = fixture()?;
        let temp = tempfile::tempdir()?;
        for (name, format) in [
            ("model", ModelFormat::Binary),
            ("model.nxrtpackage", ModelFormat::Binary),
            ("text", ModelFormat::TextProto),
        ] {
            let path = temp.path().join(name);
            write(&product, &path, format, WeightExport::External)?;
            let load = |name: &str, bytes| {
                open_with_assets(
                    &path,
                    "z",
                    Limits::default(),
                    &OnnxLoadLimits::default(),
                    &[name],
                    bytes,
                )
            };
            let actual = load("assets/item.txt", 1)?;
            assert_eq!(&actual.assets()["assets/item.txt"][..], &[7]);
            assert!(load("assets/item.txt", 0).is_err());
            assert!(load("../escaped", 1).is_err());
            assert!(load("missing", 1).is_err());
            assert_eq!(actual.primary_id(), "z");
            let resolved = actual.metadata().unwrap();
            assert_eq!(
                resolved.declaration().document().default.as_deref(),
                Some("predict")
            );
            for entry in ["predict", "inspect"] {
                assert_eq!(
                    resolved.program(entry)?.types,
                    product.metadata().unwrap().program(entry)?.types
                );
            }
            assert!(write(&product, &path, format, WeightExport::External).is_err());
        }
        let dir = temp.path().join("model");
        assert_eq!(fs::read(dir.join("portable/assets/item.txt"))?, [7]);
        assert!(read(&dir, "a").is_err());
        fs::remove_file(dir.join("portable/graph-0.onnx"))?;
        assert!(read(&dir, "z").is_err());
        Ok(())
    }
    #[test]
    fn embedded_and_sidecar_must_agree_before_loading() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("single.onnx");
        let graph = graph(3);
        let mut doc = direct_program("predict", "z", "single.onnx", &graph)?;
        let mut meta = nxrt_loader::ModelMetadata::default();
        meta.metadata_props
            .push((PROPERTY.into(), serde_json::to_string(&doc)?));
        nxrt_loader::write_model(&Model::new(&graph).with_metadata(meta), &path)?;
        read(&path, "z")?;
        let side = tmp.path().join("inference_metadata.json");
        fs::write(&side, serde_json::to_string_pretty(&doc)?)?;
        read(&path, "z")?;
        doc.default = None;
        fs::write(side, serde_json::to_string(&doc)?)?;
        let error = read(&path, "z").err().unwrap();
        let message = format!("{error:#}");
        assert!(
            message.contains("default")
                && message.contains("single.onnx")
                && message.contains("inference_metadata.json"),
            "{message}"
        );
        Ok(())
    }
}
