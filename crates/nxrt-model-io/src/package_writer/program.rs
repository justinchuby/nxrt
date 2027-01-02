//! Bind portable names by component identity and reopen the entire selected
//! program set through one source and one external-weight mapping scope.
use super::{ModelFormat, WeightExport, publish};
use anyhow::{Context, Result, bail, ensure};
use nxrt_loader::{
    KeyedWeightFile, Model, OnnxLoadLimits, PackageGraphs, PackageMembers, PackageRoot, WeightStore,
};
use nxrt_metadata::program::{
    resolve::{EmptyEnvironment, Environment, ResolvedPackage},
    *,
};
use nxrt_mobius::{
    assembly::{ModelArtifact, ModelAssembly},
    component::ComponentArtifact,
};
use onnx_model_package::{ModelPackage, SelectionRequest};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

pub type Product = ModelArtifact<WeightStore, ResolvedPackage>;
const PROPERTY: &str = "nxrt.inference_metadata";

/// Write one external-weight ONNX file with the exact relocated declaration.
/// Return those same bytes to callers publishing a sidecar.
pub fn write_loose(product: &Product, path: &Path, mode: WeightExport) -> Result<String> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("choose a UTF-8 graph filename")?;
    ensure!(
        product.assets().is_empty(),
        "a loose graph cannot carry auxiliary assets, write a package"
    );
    let primary = product
        .primary_id()
        .context("loose ONNX export requires a graph")?;
    let graph = product
        .single()
        .context("multiple graphs require a package, select a directory or archive")?;
    let doc = product
        .metadata()
        .context("supply a checked inference declaration")?
        .declaration();
    let json = doc.single_graph_json(primary, name)?;
    let mut model = Model::new(graph.component().graph()).with_weights(graph.weights());
    model
        .metadata
        .metadata_props
        .push((PROPERTY.into(), json.clone()));
    super::write_external_graph(path, &model, mode)?;
    Ok(json)
}

/// Bind only the declared, admitted template bytes. Never search the filesystem
/// for tokenizer configuration or substitute a default conversation format.
pub fn generation_template(
    chat: &generation::Chat,
    assets: &Names<nxrt_ir::TensorBytes>,
) -> Result<crate::ChatTemplate> {
    let load = |path: &str| -> Result<crate::ChatTemplate> {
        let bytes = assets
            .get(path)
            .with_context(|| format!("include chat template {path}"))?;
        let source = std::str::from_utf8(bytes.as_slice())
            .with_context(|| format!("use UTF-8 for {path}"))?;
        ensure!(
            !source.trim().is_empty(),
            "provide a nonempty chat template in {path}"
        );
        let template = crate::ChatTemplate::from_source_with_special_tokens(
            source,
            chat.bos_token.clone(),
            chat.eos_token.clone(),
        );
        template
            .validate_source()
            .with_context(|| format!("check chat template {path}"))?;
        Ok(template)
    };
    let mut template = load(&chat.template)?;
    if let Some(path) = &chat.tool_template {
        template = template.with_tool_source(load(path)?.source());
    }
    Ok(template)
}

pub fn validate_embedding_tokenizer(
    tokenizer: &crate::Tokenizer,
    rows: usize,
) -> anyhow::Result<()> {
    ensure!(
        tokenizer
            .maximum_token_id()
            .is_some_and(|id| u64::from(id) < rows as u64),
        "encoder tokenizer maximum token ID {:?} exceeds embedding rows {rows}",
        tokenizer.maximum_token_id()
    );
    Ok(())
}

/// Load exactly the local tokenizer named by the tool interface.
pub fn tool_tokenizer(product: &Product, binding: &ToolBinding) -> Result<crate::Tokenizer> {
    let path = &binding.tokenizer;
    let bytes = product
        .assets()
        .get(path)
        .with_context(|| format!("include tool tokenizer {path}"))?;
    Ok(crate::Tokenizer::from_json_bytes(bytes.as_slice(), path)?)
}

/// Read the bound tokenizer and check each authored template before export or execution.
pub fn decision_set_tokenizer(
    product: &Product,
    binding: &DecisionSetBinding,
) -> Result<crate::Tokenizer> {
    let [asset] = binding.tokenizer.artifacts.as_slice() else {
        bail!("provide one decision tokenizer")
    };
    ensure!(
        asset.format == nxrt_metadata::TokenizerArtifactFormat::HuggingFaceJson,
        "provide a standalone tokenizer JSON"
    );
    let path = &asset.location;
    let bytes = product
        .assets()
        .get(path)
        .with_context(|| format!("include decision tokenizer {path}"))?;
    let tokenizer = crate::Tokenizer::from_json_bytes(bytes.as_slice(), path)?;

    let recipe = &binding
        .policy
        .set
        .as_ref()
        .context("provide a decision set")?
        .recipe;
    for piece in [
        &recipe.shared,
        &recipe.question,
        &recipe.option,
        &recipe.answer,
    ] {
        if let nxrt_metadata::DecisionPieceText::Rendered { template } = piece {
            crate::ChatTemplate::from_source(template).validate_source()?;
        }
    }
    Ok(tokenizer)
}

/// Validate the exact prompt and label vocabulary before publishing or running a text head.
pub fn decision_tokenizer(
    product: &Product,
    binding: &text_decision::TextDecision,
) -> Result<crate::Tokenizer> {
    crate::ChatTemplate::from_source(&binding.policy.prompt_template).validate_source()?;
    let path = &binding.tokenizer;
    let source = product
        .assets()
        .get(path)
        .with_context(|| format!("include decision tokenizer {path}"))?;
    let tokenizer = crate::Tokenizer::from_json_bytes(source.as_slice(), path)?;
    validate_embedding_tokenizer(&tokenizer, binding.input_vocab.get())?;
    Ok(tokenizer)
}

/// Resolve the same tokenizer before publication and application preparation.
pub fn embedding_tokenizer(
    product: &Product,
    binding: &embedding::Embedding,
) -> Result<crate::Tokenizer> {
    let path = &binding.tokenizer;
    let source = product
        .assets()
        .get(path)
        .with_context(|| format!("include embedding tokenizer {path}"))?;
    let tokenizer = crate::Tokenizer::from_json_bytes(source.as_slice(), path)?;
    validate_embedding_tokenizer(&tokenizer, binding.input_vocab)?;
    Ok(tokenizer)
}

/// Resolve the actual vocabulary before publishing or preparing a decoder.
/// Padded output columns are allowed. Every stop ID must be selectable.
pub fn generation_tokenizer(
    product: &Product,
    binding: &generation::Generation,
) -> Result<crate::Tokenizer> {
    let path = &binding.tokenizer;
    let source = product
        .assets()
        .get(path)
        .with_context(|| format!("include tokenizer {path}"))?;
    let tokenizer = crate::Tokenizer::from_json_bytes(source.as_slice(), path)?;
    validate_generation_tokenizer(&tokenizer, binding)?;
    Ok(tokenizer)
}

/// Check every binding independently, even if several share a tokenizer.
pub fn validate_generation_tokenizer(
    tokenizer: &crate::Tokenizer,
    binding: &generation::Generation,
) -> Result<()> {
    let path = &binding.tokenizer;
    let ids = tokenizer.token_id_inventory();
    ensure!(
        ids.ids()
            .first()
            .is_some_and(|&id| (id as usize) < binding.vocab_size),
        "tokenizer {path} has no defined output IDs within vocab_size"
    );
    ensure!(
        ids.ids()
            .last()
            .is_none_or(|&id| (id as usize) < binding.input_rows()),
        "tokenizer {path} contains an ID outside {} input embedding rows",
        binding.input_rows()
    );
    for &id in &binding.stop_ids {
        ensure!(
            ids.contains(id) && (id as usize) < binding.vocab_size,
            "stop_ids: token {id} is missing from tokenizer {path} or outside vocab_size"
        );
    }
    Ok(())
}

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
    for (key, view) in &checked.document().interfaces {
        if view.contract.as_deref() == Some(TOOLS) {
            let binding = serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
            tool_tokenizer(product, &binding)
                .with_context(|| format!("interfaces.{key}: validate tool tokenizer"))?;
        }
        if view.contract.as_deref() == Some(DECISION_SET) {
            let binding = serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
            decision_set_tokenizer(product, &binding).with_context(|| {
                format!("interfaces.{key}: validate decision set tokenizer and recipe")
            })?;
        }
        if view.contract.as_deref() == Some(text_decision::CONTRACT) {
            let binding = serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
            decision_tokenizer(product, &binding).with_context(|| {
                format!("interfaces.{key}: validate decision tokenizer and prompt")
            })?;
        }
        if view.contract.as_deref() == Some(embedding::CONTRACT) {
            let binding = serde_json::from_value(serde_json::to_value(&view.parameters)?)?;
            embedding_tokenizer(product, &binding)
                .with_context(|| format!("interfaces.{key}: validate embedding tokenizer"))?;
        }
        if view.contract.as_deref() == Some(generation::CONTRACT) {
            let binding = generation::Generation::decode(view)?;
            if let Some(chat) = &binding.chat {
                generation_template(chat, product.assets())
                    .with_context(|| format!("interfaces.{key}: validate chat template"))?;
            }
            generation_tokenizer(product, &binding)
                .with_context(|| format!("interfaces.{key}: validate generation tokenizer"))?;
        }
    }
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
        .get(
            product
                .primary_id()
                .context("package export requires a primary graph")?,
        )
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
    open_with_assets(path, primary, limits, onnx, &[], onnx.text_bytes.get())
}

/// Contracts select the assets they need. Read all requested resources
/// from the graph source and retain the actual bytes for the binding.
pub fn open_with_assets(
    path: &Path,
    primary: &str,
    limits: Limits,
    onnx: &OnnxLoadLimits,
    assets: &[&str],
    remaining: usize,
) -> Result<Product> {
    Source::read(path, limits, onnx, None)?.load(
        Some(primary),
        assets,
        remaining,
        None,
        &EmptyEnvironment,
    )
}

/// Resolve the graph by the selected manifest or loose file, or by unique
/// identity in a flat package. A default entry is never a graph selector.
pub fn open_unambiguous(path: &Path, limits: Limits, onnx: &OnnxLoadLimits) -> Result<Product> {
    Source::read(path, limits, onnx, None)?.load(
        None,
        &[],
        onnx.text_bytes.get(),
        None,
        &EmptyEnvironment,
    )
}

/// A bounded declaration inspection. A pinned archive stays open until
/// preparation. As for directory imports, installed files must stay immutable.
pub struct Inspection(Source);

impl Inspection {
    /// Discover a program sidecar without opening graph or weight payloads.
    /// Loose files with embedded properties use open_unambiguous instead.
    pub fn discover(path: &Path, limits: Limits, onnx: &OnnxLoadLimits) -> Result<Option<Self>> {
        Self::discover_with_selection(path, limits, onnx, &SelectionRequest::default())
    }

    /// Inspect only the selected variant, without opening sibling graphs.
    pub fn discover_with_selection(
        path: &Path,
        limits: Limits,
        onnx: &OnnxLoadLimits,
        selection: &SelectionRequest,
    ) -> Result<Option<Self>> {
        if !path.is_dir() && !nxrt_loader::archive::is_archive_path(path) {
            return Ok(None);
        }
        let source = Source::read(path, limits, onnx, Some(selection))?;
        ensure!(
            source.doc.is_none() || selection.variant.is_none() || source.selected.is_some(),
            "a program variant requires a package manifest"
        );
        Ok(source.doc.is_some().then_some(Self(source)))
    }

    pub fn declaration(&self) -> &CheckedDocument {
        &self.0.doc.as_ref().expect("discovery requires a sidecar").1
    }

    /// Supply all keyed containers for a graph by component identity.
    /// Paths must resolve inside the selected directory. They are opened
    /// during preparation under the same admission as ONNX external data.
    pub fn bind_weights(&mut self, component: &str, files: Vec<KeyedWeightFile>) -> Result<()> {
        ensure!(
            self.0.archive.is_none(),
            "components.{component}: keyed weights require a directory, use ONNX external data in archives"
        );
        ensure!(
            matches!(
                self.declaration().document().components.get(component),
                Some(Component::Graph { .. })
            ),
            "components.{component}: select a declared graph component for keyed weights"
        );
        ensure!(
            !files.is_empty(),
            "components.{component}: supply at least one keyed weight file"
        );
        ensure!(
            !self.0.weights.contains_key(component),
            "components.{component}: duplicate weight binding, supply all files together"
        );
        self.0.weights.insert(component.to_owned(), files);
        Ok(())
    }

    /// Use the same selected files, limits and declaration. Admit physical
    /// mappings through the caller's resource owner before opening any graph.
    pub fn prepare(
        self,
        primary: Option<&str>,
        assets: &[&str],
        asset_bytes: usize,
        admission: Option<Arc<dyn nxrt_loader::ExternalMappingAdmission>>,
    ) -> Result<Product> {
        self.prepare_in(primary, assets, asset_bytes, admission, &EmptyEnvironment)
    }
    /// Use the execution host's capability snapshot during final binding.
    pub fn prepare_in(
        self,
        primary: Option<&str>,
        assets: &[&str],
        asset_bytes: usize,
        admission: Option<Arc<dyn nxrt_loader::ExternalMappingAdmission>>,
        environment: &dyn Environment,
    ) -> Result<Product> {
        // A flat program set has no distinguished graph. The assembly's
        // storage anchor only affects a future manifest, never entry selection.
        // Preserve any explicit manifest selection and verify every sibling.
        let anchor = if primary.is_none() && self.0.selected.is_none() {
            self.declaration()
                .document()
                .components
                .iter()
                .filter_map(|(key, c)| match c {
                    Component::Graph { graph, .. } => Some((graph, key)),
                    _ => None,
                })
                .min()
                .map(|(_, key)| key.clone())
        } else {
            None
        };
        self.0.load(
            primary.or(anchor.as_deref()),
            assets,
            asset_bytes,
            admission,
            environment,
        )
    }
}

struct Source {
    weights: Names<Vec<KeyedWeightFile>>,
    root: PathBuf,
    archive: Option<Arc<nxrt_loader::archive::Members>>,
    selected: Option<PathBuf>,
    loose: Option<PathBuf>,
    limits: Limits,
    onnx: OnnxLoadLimits,
    doc: Option<(String, CheckedDocument)>,
}

fn accept(
    doc: &mut Option<(String, CheckedDocument)>,
    name: String,
    checked: CheckedDocument,
) -> Result<()> {
    if let Some((prior, existing)) = doc {
        compare(existing.document(), checked.document(), prior, &name)?;
    } else {
        *doc = Some((name, checked));
    }
    Ok(())
}

impl Source {
    fn read(
        path: &Path,
        limits: Limits,
        onnx: &OnnxLoadLimits,
        selection: Option<&SelectionRequest>,
    ) -> Result<Self> {
        let discover = selection.is_some();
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
        } else if path.join("manifest.json").try_exists()?
            && (!discover
                || onnx_model_package::recognizes_directory_manifest(
                    &path,
                    &read_file(&path.join("manifest.json"), onnx.text_bytes.get())?,
                ))
        {
            let package = ModelPackage::open_bounded(&path, onnx.text_bytes.get() as u64)?;
            let index = package.select_index(
                package.manifest().model_component_name()?,
                selection.unwrap_or(&SelectionRequest::default()),
            )?;
            if discover && index.inference_metadata_path()?.is_none() {
                return Ok(Self {
                    weights: Names::new(),
                    root: path,
                    archive,
                    selected,
                    loose,
                    limits,
                    onnx: *onnx,
                    doc: None,
                });
            }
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
        let mut other = None;
        let mut sidecar = |file: &Path, data: &[u8]| -> Result<()> {
            let source = std::str::from_utf8(data)?;
            let parsed = if discover {
                nxrt_metadata::program::discover(source, limits)
            } else {
                parse(source, limits).map(Some)
            };
            let Some(checked) =
                parsed.with_context(|| format!("read program declaration {}", file.display()))?
            else {
                other = Some(file.to_owned());
                return Ok(());
            };
            accept(&mut doc, file.display().to_string(), checked)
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
            sidecar(&source, &data)?;
        }
        if let Some(file) = declaration {
            sidecar(&file, &read_file(&file, limits.source_bytes)?)?;
        }
        if let Some(file) = other {
            ensure!(
                doc.is_none(),
                "conflicting metadata revisions at {}, keep one consistent declaration",
                file.display()
            );
        }
        Ok(Self {
            weights: Names::new(),
            root,
            archive,
            selected,
            loose,
            limits,
            onnx: *onnx,
            doc,
        })
    }
    fn load(
        self,
        primary: Option<&str>,
        assets: &[&str],
        mut remaining: usize,
        admission: Option<Arc<dyn nxrt_loader::ExternalMappingAdmission>>,
        environment: &dyn Environment,
    ) -> Result<Product> {
        let Self {
            weights,
            root,
            archive,
            mut selected,
            loose,
            limits,
            onnx,
            mut doc,
        } = self;
        let onnx = &onnx;
        let scope = match &archive {
            Some(source) => PackageRoot::Members {
                label: root.as_path().into(),
                source: source.clone(),
            },
            None => PackageRoot::Directory(root.as_path().into()),
        };
        let mut graphs = PackageGraphs::new(scope, admission);
        let mut first = None;
        if let Some(file) = loose {
            let mut props = vec![];
            let pair = graphs.source_with_properties(&file, &[], onnx, PROPERTY, &mut props)?;
            if let Some(checked) = embedded(&props, &file, limits)? {
                accept(&mut doc, file.display().to_string(), checked)?;
            }
            selected = Some(file);
            first = Some(pair);
        }
        let (origin, checked) =
            doc.context("supply an inference sidecar or an embedded declaration")?;
        let primary = match primary {
            Some(key) => Some(key),
            None => {
                let mut candidates =
                    checked
                        .document()
                        .components
                        .iter()
                        .filter_map(|(key, c)| match c {
                            Component::Graph { graph, .. }
                                if selected
                                    .as_ref()
                                    .is_none_or(|file| root.join(graph) == *file) =>
                            {
                                Some(key.as_str())
                            }
                            _ => None,
                        });
                let key = candidates.next();
                ensure!(
                    key.is_some() || selected.is_none(),
                    "no graph matches the selected artifact, check the component paths"
                );
                ensure!(
                    candidates.next().is_none(),
                    "multiple graphs match this package, select a primary component explicitly with program::open"
                );
                key
            }
        };
        let mut load = |key: &str, name: &str| -> Result<_> {
            let file = root.join(name);
            let files = weights.get(key).map_or(&[][..], Vec::as_slice);
            let mut props = vec![];
            let graph = graphs
                .source_with_properties(&file, files, onnx, PROPERTY, &mut props)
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
        let mut assembly = if let Some(primary) = primary {
            let Some(Component::Graph { graph, .. }) = checked.document().components.get(primary)
            else {
                bail!("select a declared primary graph component, got {primary}")
            };
            if let Some(file) = selected {
                ensure!(
                    root.join(graph) == file,
                    "primary component {primary} points to {graph}, expected {}",
                    file.display()
                );
            }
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
            assembly
        } else {
            ModelAssembly::graphless()
        };
        // One read and one charge per package member, including explicit
        // requests shared with a contract on another public entry.
        let mut names = checked
            .assets()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect::<std::collections::BTreeMap<_, _>>();
        for &name in assets {
            names.entry(name).or_insert("explicit asset");
        }
        for (name, field) in names {
            ensure!(
                nxrt_metadata::schema::is_package_artifact_path(name),
                "invalid asset {name:?}, select a package-relative member"
            );
            let data = if let Some(source) = &archive {
                source
                    .read(Path::new(name), remaining as u64)
                    .with_context(|| {
                        format!("{field}: supply asset {name:?} within the package byte budget")
                    })?
            } else {
                let file = root.join(name).canonicalize().with_context(|| {
                    format!("{field}: resolve required asset {name}, include it in this package")
                })?;
                ensure!(
                    file.starts_with(&root),
                    "asset {name} escapes its declaration directory"
                );
                read_file(&file, remaining).with_context(|| {
                    format!("{field}: read asset {name:?} within the package byte budget")
                })?
            };
            remaining = remaining
                .checked_sub(data.len())
                .context("asset budget exceeded, increase the admitted byte limit")?;
            assembly = assembly.asset(name, data.into())?;
        }
        Ok(assembly.finish_program_in(checked, environment)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Graph, Node, NodeId};
    use nxrt_mobius::assembly::program::direct_program;
    use std::sync::Arc;

    #[test]
    fn graphless_program_preserves_admission_and_selection() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path();
        let sidecar = path.join("inference_metadata.json");
        let mut doc = serde_json::json!({"schema_version":"v3","programs":{"echo":{
            "inputs":{"x":{"dtype":"int64","shape":[1]}},
            "outputs":{"y":{"dtype":"int64","shape":[1]}},
            "body":[{"emit":{"output":"y","value":"x"}}]
        }}});
        fs::write(&sidecar, serde_json::to_vec(&doc)?)?;
        fs::write(path.join("note.txt"), b"abc")?;
        let inspect = || {
            Inspection::discover(path, Limits::default(), &Default::default())?
                .context("missing graphless declaration")
        };
        assert!(inspect()?.prepare(Some("absent"), &[], 0, None).is_err());
        assert!(inspect()?.prepare(None, &["note.txt"], 2, None).is_err());
        let product = inspect()?.prepare(None, &["note.txt"], 3, None)?;
        assert_eq!(product.primary_id(), None);
        assert_eq!(product.components().count(), 0);
        assert!(product.single().is_none());
        assert!(product.component("echo").is_none());
        assert_eq!(product.assets()["note.txt"].len(), 3);
        let bare = inspect()?.prepare(None, &[], 0, None)?;
        assert!(write_loose(&bare, &path.join("empty.onnx"), WeightExport::External).is_err());
        assert!(
            write(
                &bare,
                &path.join("empty.nxrtpackage"),
                ModelFormat::Binary,
                WeightExport::External
            )
            .is_err()
        );
        doc["components"] = serde_json::json!({"missing":{"graph":"missing.onnx"}});
        fs::write(sidecar, serde_json::to_vec(&doc)?)?;
        assert!(inspect()?.prepare(None, &[], 0, None).is_err());
        Ok(())
    }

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

    #[test]
    fn infer_one_identity_across_loose_and_flat_forms() -> Result<()> {
        let g = graph(3);
        let doc = direct_program("run", "unique", "before.onnx", &g)?;
        let product = ModelAssembly::new(
            "unique",
            ComponentArtifact::from_graph(g),
            Arc::new(WeightStore::new()),
        )
        .finish_program(doc.check(Limits::default())?)?;
        let root = tempfile::tempdir()?;
        for name in [
            "different.onnx",
            "different.onnx.json",
            "different.onnx.textproto",
            "archive.nxrtpackage",
        ] {
            let path = root.path().join(name);
            if name.ends_with(".nxrtpackage") {
                write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
            } else {
                let json = write_loose(&product, &path, WeightExport::External)?;
                assert!(json.contains(name));
                assert!(!json.contains("before.onnx"));
            }
            let loaded = open_unambiguous(&path, Limits::default(), &Default::default())?;
            assert_eq!(loaded.primary_id(), Some("unique"));
            loaded.metadata().unwrap().program("run")?;
        }
        let many = fixture()?;
        assert!(
            write_loose(
                &many,
                &root.path().join("cannot.onnx"),
                WeightExport::External
            )
            .is_err()
        );
        assert!(!root.path().join("cannot.onnx").exists());
        Ok(())
    }

    #[test]
    fn discovery_respects_variant_and_ignores_application_manifest() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let manifest = tmp.path().join("manifest.json");
        let limits = OnnxLoadLimits::default();
        fs::write(&manifest, r#"{"application":"fixture"}"#)?;
        assert!(Inspection::discover(tmp.path(), Limits::default(), &limits)?.is_none());
        let small = tmp.path().join("small");
        fs::create_dir(&small)?;
        fs::write(small.join("core.onnx"), b"defer graph parsing")?;
        fs::write(
            small.join("program.json"),
            serde_json::to_vec(fixture()?.metadata().unwrap().declaration().document())?,
        )?;
        let variant = |dir: &str| serde_json::json!({"variant_directory":dir,"executor_info":{"nxrt":{"model_file":"core.onnx","inference_metadata":"program.json"}}});
        fs::write(
            &manifest,
            serde_json::to_vec(&serde_json::json!({
                "schema_version":"1.0","components":{"model":{"component_name":"model","variants":{
                    "large":variant("missing"),"small":variant("small")
                }}}
            }))?,
        )?;
        let inspect = |key: &str| {
            Inspection::discover_with_selection(
                tmp.path(),
                Limits::default(),
                &limits,
                &SelectionRequest {
                    variant: Some(key.into()),
                    ..Default::default()
                },
            )
        };
        assert!(
            inspect("small")?
                .unwrap()
                .declaration()
                .document()
                .programs
                .contains_key("inspect")
        );
        assert!(inspect("large").is_err());
        Ok(())
    }

    #[test]
    fn discovery_defers_graph_io_and_retains_archive_identity() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let archive = tmp.path().join("source.nxrtpackage");
        let product = fixture()?;
        write(
            &product,
            &archive,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        let inspect =
            |path: &Path| Inspection::discover(path, Limits::default(), &OnnxLoadLimits::default());
        let mut pinned = inspect(&archive)?.unwrap();
        let error = pinned
            .bind_weights("z", vec![KeyedWeightFile::safetensors("unbound")])
            .unwrap_err();
        assert!(error.to_string().contains("require a directory"));
        fs::rename(&archive, tmp.path().join("moved.nxrtpackage"))?;
        assert!(
            pinned
                .declaration()
                .document()
                .programs
                .contains_key("inspect")
        );
        let reopened = pinned.prepare(Some("z"), &["assets/item.txt"], 1, None)?;
        assert_eq!(&reopened.assets()["assets/item.txt"][..], &[7]);
        let sidecar = tmp.path().join("inference_metadata.json");
        fs::write(
            &sidecar,
            serde_json::to_vec(product.metadata().unwrap().declaration().document())?,
        )?;
        let loose = inspect(tmp.path())?.unwrap();
        assert!(loose.prepare(Some("z"), &[], 0, None).is_err());
        fs::write(&sidecar, r#"{"schema_version":"v3","programs":{}}"#)?;
        assert!(inspect(tmp.path()).is_err());
        Ok(())
    }

    fn read(path: &Path, key: &str) -> Result<Product> {
        open(path, key, Limits::default(), &OnnxLoadLimits::default())
    }

    #[test]
    fn declared_resources_are_bound_once_across_peers() -> Result<()> {
        let model = graph(3);
        let mut doc = direct_program("predict", "core", "core.onnx", &model)?;
        doc.programs
            .insert("other".into(), doc.programs["predict"].clone());
        for id in ["first", "second"] {
            let parameters = serde_json::from_value(serde_json::json!({
                "tokenizer":{"algorithm":"bpe","vocab_size":3,"artifacts":[{"location":"assets/shared.json","format":"hugging_face_json"}]}
            }))?;
            doc.components.insert(
                id.into(),
                Component::Host {
                    host: "onnx-genai.token-policy@1.0".into(),
                    parameters,
                    slots: Names::new(),
                },
            );
        }
        let checked = doc.check(Limits::default())?;
        assert_eq!(checked.assets().len(), 1);
        let build = || {
            ModelAssembly::new(
                "core",
                ComponentArtifact::from_graph(model.clone()),
                Arc::new(WeightStore::new()),
            )
        };
        let err = build().finish_program(checked.clone()).err().unwrap();
        assert!(err.to_string().contains("assets/shared.json"));
        let product = build()
            .asset("assets/shared.json", b"{}".to_vec().into())?
            .finish_program(checked)?;
        let tmp = tempfile::tempdir()?;
        for file in ["directory", "flat.nxrtpackage"] {
            let path = tmp.path().join(file);
            write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
            let moved = tmp.path().join(format!("moved-{file}"));
            fs::rename(path, &moved)?;
            let loaded = read(&moved, "core")?;
            assert_eq!(&loaded.assets()["assets/shared.json"][..], b"{}");
            let open_explicit = |bytes| {
                open_with_assets(
                    &moved,
                    "core",
                    Limits::default(),
                    &Default::default(),
                    &["assets/shared.json"],
                    bytes,
                )
            };
            assert_eq!(open_explicit(2)?.assets().len(), 1);
            assert!(open_explicit(1).is_err());
        }
        let dir = tmp.path().join("moved-directory");
        fs::remove_file(dir.join("portable/assets/shared.json"))?;
        let err = read(&dir, "core").err().unwrap();
        assert!(format!("{err:#}").contains("components.first.parameters.tokenizer"));
        Ok(())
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
            let inferred = open_unambiguous(&path, Limits::default(), &OnnxLoadLimits::default());
            if name.ends_with(".nxrtpackage") {
                assert!(
                    inferred
                        .err()
                        .unwrap()
                        .to_string()
                        .contains("multiple graphs")
                );
            } else {
                assert_eq!(inferred?.primary_id(), Some("z"));
            }
            let actual = load("assets/item.txt", 1)?;
            assert_eq!(&actual.assets()["assets/item.txt"][..], &[7]);
            assert!(load("assets/item.txt", 0).is_err());
            assert!(load("../escaped", 1).is_err());
            assert!(load("missing", 1).is_err());
            assert_eq!(actual.primary_id(), Some("z"));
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
        assert_eq!(
            open_unambiguous(&path, Limits::default(), &Default::default())?.primary_id(),
            Some("z")
        );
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
