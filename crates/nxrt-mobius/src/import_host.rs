//! Optional, app-local dispatch for trusted Rust model authoring adapters.
//! Sources are caller-owned bytes. This API is not a native-code sandbox.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    error::Error,
    num::NonZeroU32,
    sync::atomic::{AtomicBool, Ordering},
};

use nxrt_ir::{
    Attribute, GraphAttribute, TARGET_ONNX_OPSET, TensorData, WeightRef,
    graph_rewrite::InitializerResolver, is_default_domain,
};
use nxrt_metadata::extensions::{
    ExtensionConsumerSupport, ExtensionId, ExtensionSurface, admit_exact,
};
use nxrt_shape_inference::InferenceRegistry;

use crate::{
    assembly::{ModelArtifact, ModelAssembly},
    builder::Limits,
};

pub const API_VERSION: u32 = 1;
pub type AdapterError = Box<dyn Error + Send + Sync>;
type Result<T> = std::result::Result<T, HostError>;
type Registry<T> = BTreeMap<&'static str, (Descriptor, T)>;

/// One version of an input convention or factory specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schema {
    pub id: &'static str,
    pub revision: NonZeroU32,
}

/// Exact identity of required runtime semantics, separate from adapter identity.
#[derive(Clone, Copy, Debug)]
pub struct RequiredSemantic {
    pub id: ExtensionId,
    pub surface: ExtensionSurface,
}

#[derive(Clone, Copy, Debug)]
pub struct Descriptor {
    pub id: &'static str,
    pub api: u32,
    pub implementation: &'static str,
    pub input: Schema,
    pub required_semantics: &'static [RequiredSemantic],
}

#[derive(Clone, Copy, Debug)]
pub struct HostLimits {
    pub source_bytes: usize,
    pub probe_bytes: usize,
    pub spec_bytes: usize,
    /// Aggregate nodes and inline constant payloads across the output graphs.
    /// The byte limit counts packed tensor data and raw string element bytes,
    /// including the equivalent scalar/list forms of ONNX `Constant`. It does
    /// not count ordinary operator options, graph structure, or external weights.
    pub graph: Limits,
    pub asset_bytes: usize,
    /// Encoded JSON bytes of the assembled typed metadata, if present.
    pub metadata_bytes: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error("{0}")]
    Rejected(String),
    #[error("model import cancelled; start a new import when ready")]
    Cancelled,
    #[error(
        "adapter {id:?} failed; inspect the cause and supply a matching source or spec: {source}"
    )]
    Adapter {
        id: &'static str,
        #[source]
        source: AdapterError,
    },
    #[error(transparent)]
    Assembly(#[from] crate::MobiusError),
    #[error(transparent)]
    Semantic(#[from] Box<nxrt_metadata::extensions::ExtensionAdmissionError>),
}

pub enum Selection<'a> {
    Explicit(&'a str),
    Auto,
}

/// Produced only after matching the implementation's exact input schema.
pub struct ValidatedInput<'a> {
    schema: Schema,
    bytes: &'a [u8],
}

impl<'a> ValidatedInput<'a> {
    pub fn schema(&self) -> Schema {
        self.schema
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

pub trait SourceImporter<W: InitializerResolver>: Send + Sync {
    fn descriptor(&self) -> Descriptor;

    /// Inspect at most the host's read-only header limit. Do not parse payloads.
    fn probe(&self, header: &[u8]) -> bool;

    /// Explicit selection skips `probe`, not validation. Always validate the
    /// admitted source, including its header, in this method.
    fn import(
        &self,
        source: ValidatedInput<'_>,
        context: &mut ImportContext<'_, W>,
    ) -> std::result::Result<ModelAssembly<W>, AdapterError>;
}

pub trait ModelFactory<W: InitializerResolver>: Send + Sync {
    fn descriptor(&self) -> Descriptor;

    /// Decode the concrete spec only after the host matches the schema/revision.
    fn build(
        &self,
        spec: ValidatedInput<'_>,
        context: &BuildContext<'_>,
    ) -> std::result::Result<ModelAssembly<W>, AdapterError>;
}

/// Selected identities, revisions and caller-declared semantic options. Use
/// with the source identity in import caches; this does not encode source bytes.
pub struct Provenance {
    pub importer: Descriptor,
    pub factories: Vec<Descriptor>,
    pub semantic_options: Vec<u8>,
}

pub struct Imported<W> {
    pub artifact: ModelArtifact<W>,
    pub provenance: Provenance,
}

pub struct ImportHost<W> {
    limits: HostLimits,
    importers: Registry<Box<dyn SourceImporter<W>>>,
    factories: Registry<Box<dyn ModelFactory<W>>>,
}

pub struct BuildContext<'a> {
    limits: HostLimits,
    semantic_options: &'a [u8],
    cancelled: &'a AtomicBool,
}

impl BuildContext<'_> {
    pub fn limits(&self) -> HostLimits {
        self.limits
    }

    pub fn semantic_options(&self) -> &[u8] {
        self.semantic_options
    }

    pub fn check_cancelled(&self) -> Result<()> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(HostError::Cancelled);
        }
        Ok(())
    }
}

pub struct ImportContext<'a, W> {
    host: &'a ImportHost<W>,
    build: BuildContext<'a>,
    used: Vec<Descriptor>,
}

impl<W: InitializerResolver> ImportContext<'_, W> {
    pub fn build_context(&self) -> &BuildContext<'_> {
        &self.build
    }

    pub fn build_model(
        &mut self,
        id: &str,
        schema: Schema,
        bytes: &[u8],
    ) -> Result<ModelAssembly<W>> {
        let (assembly, descriptor) = self.host.dispatch_factory(id, schema, bytes, &self.build)?;
        self.used.push(descriptor);
        Ok(assembly)
    }
}

impl<W: InitializerResolver> ImportHost<W> {
    pub fn new(limits: HostLimits) -> Self {
        Self {
            limits,
            importers: BTreeMap::new(),
            factories: BTreeMap::new(),
        }
    }

    pub fn register_importer(&mut self, importer: impl SourceImporter<W> + 'static) -> Result<()> {
        let descriptor = importer.descriptor();
        let importer: Box<dyn SourceImporter<W>> = Box::new(importer);
        register(&mut self.importers, descriptor, importer)
    }

    pub fn register_factory(&mut self, factory: impl ModelFactory<W> + 'static) -> Result<()> {
        let descriptor = factory.descriptor();
        let factory: Box<dyn ModelFactory<W>> = Box::new(factory);
        register(&mut self.factories, descriptor, factory)
    }

    /// Select a model factory independently of any source importer.
    pub fn build_model(
        &self,
        id: &str,
        schema: Schema,
        spec: &[u8],
        semantic_options: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<(ModelArtifact<W>, Descriptor)> {
        let build = self.build_context(semantic_options, cancelled)?;
        let (assembly, descriptor) = self.dispatch_factory(id, schema, spec, &build)?;
        Ok((finish(assembly, &build)?, descriptor))
    }

    fn build_context<'a>(
        &self,
        semantic_options: &'a [u8],
        cancelled: &'a AtomicBool,
    ) -> Result<BuildContext<'a>> {
        let build = BuildContext {
            limits: self.limits,
            semantic_options,
            cancelled,
        };
        build.check_cancelled()?;
        check_size(
            "semantic options",
            semantic_options.len(),
            self.limits.spec_bytes,
        )?;
        Ok(build)
    }

    fn dispatch_factory(
        &self,
        id: &str,
        schema: Schema,
        bytes: &[u8],
        build: &BuildContext<'_>,
    ) -> Result<(ModelAssembly<W>, Descriptor)> {
        build.check_cancelled()?;
        check_size("factory spec", bytes.len(), self.limits.spec_bytes)?;
        let (descriptor, factory) = self.factories.get(id).ok_or_else(|| {
            reject(format!(
                "model factory {id:?} is not registered; select a linked factory"
            ))
        })?;
        let spec = admit_input(*descriptor, schema, bytes)?;
        let assembly = factory
            .build(spec, build)
            .map_err(|source| HostError::Adapter {
                id: descriptor.id,
                source,
            })?;
        build.check_cancelled()?;
        Ok((assembly, *descriptor))
    }

    /// A shared borrow freezes registration for this import. On any failure
    /// the provisional assembly and its owners are dropped.
    pub fn import(
        &self,
        bytes: &[u8],
        schema: Schema,
        selection: Selection<'_>,
        semantic_options: &[u8],
        cancelled: &AtomicBool,
    ) -> Result<Imported<W>> {
        let build = self.build_context(semantic_options, cancelled)?;
        check_size("source", bytes.len(), self.limits.source_bytes)?;
        let (descriptor, importer) = match selection {
            Selection::Explicit(id) => self.importers.get(id).ok_or_else(|| {
                reject(format!(
                    "source importer {id:?} is not registered; select a linked importer"
                ))
            })?,
            Selection::Auto => {
                let mut claims = Vec::new();
                let mut compatible = false;
                let header = &bytes[..bytes.len().min(self.limits.probe_bytes)];
                for entry in self.importers.values() {
                    build.check_cancelled()?;
                    if entry.0.input != schema {
                        continue;
                    }
                    compatible = true;
                    if entry.1.probe(header) {
                        claims.push(entry);
                    }
                }
                match claims.as_slice() {
                    [entry] => *entry,
                    [] if !compatible => {
                        return Err(reject(format!(
                            "no importer registered for schema {} revision {}; register a matching adapter or select the correct source schema",
                            schema.id, schema.revision
                        )));
                    }
                    [] => {
                        return Err(reject(
                            "no importer claimed the bounded source header; select the correct importer explicitly",
                        ));
                    }
                    _ => {
                        return Err(reject(format!(
                            "ambiguous source header claimed by {:?}; select one importer explicitly",
                            claims
                                .iter()
                                .map(|(descriptor, _)| descriptor.id)
                                .collect::<Vec<_>>()
                        )));
                    }
                }
            }
        };
        build.check_cancelled()?;
        let source = admit_input(*descriptor, schema, bytes)?;
        let mut context = ImportContext {
            host: self,
            build,
            used: Vec::new(),
        };
        let assembly =
            importer
                .import(source, &mut context)
                .map_err(|source| HostError::Adapter {
                    id: descriptor.id,
                    source,
                })?;
        Ok(Imported {
            artifact: finish(assembly, &context.build)?,
            provenance: Provenance {
                importer: *descriptor,
                factories: context.used,
                semantic_options: semantic_options.to_vec(),
            },
        })
    }
}

fn finish<W: InitializerResolver>(
    assembly: ModelAssembly<W>,
    context: &BuildContext<'_>,
) -> Result<ModelArtifact<W>> {
    context.check_cancelled()?;
    let artifact = assembly.finish()?;
    check_artifact(&artifact, context.limits)?;
    context.check_cancelled()?;
    Ok(artifact)
}

fn reject(detail: impl Into<String>) -> HostError {
    HostError::Rejected(detail.into())
}

fn check_size(label: &str, actual: usize, max: usize) -> Result<()> {
    if actual > max {
        return Err(reject(format!(
            "{label} size {actual} exceeds import limit {max}; reduce the input or raise the host limit"
        )));
    }
    Ok(())
}

fn tensor_payload_chunks(tensor: &TensorData) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(tensor.data.len()).chain(tensor.strings.iter().map(Vec::len))
}

fn check_artifact<W>(artifact: &ModelArtifact<W>, limits: HostLimits) -> Result<()> {
    let standard = InferenceRegistry::default_registry();
    let mut pending = artifact
        .components()
        .map(|(_, component)| (component.component().graph(), None))
        .collect::<Vec<_>>();
    let mut nodes = 0usize;
    let mut inline = 0usize;
    let max_inline = limits.graph.max_inline_bytes;
    let mut charge_inline = |bytes: usize| -> Result<()> {
        inline = inline
            .checked_add(bytes)
            .filter(|&total| total <= max_inline)
            .ok_or_else(|| {
                reject(format!(
                    "aggregate inline constant bytes exceed import limit {max_inline}; reduce the constant payload or raise the host limit"
                ))
            })?;
        Ok(())
    };
    let assets = artifact
        .assets()
        .values()
        .fold(0usize, |total, bytes| total.saturating_add(bytes.len()));
    check_size("asset bytes", assets, limits.asset_bytes)?;
    if let Some(metadata) = artifact.metadata() {
        crate::metadata::check_json_size(metadata, limits.metadata_bytes)
            .map_err(|error| reject(format!("metadata bytes: {error}")))?;
    }
    while let Some((graph, inherited_opset)) = pending.pop() {
        let opset = graph.opset_import("").or(inherited_opset);
        nodes = nodes.saturating_add(graph.nodes().len());
        check_size("aggregate graph nodes", nodes, limits.graph.max_nodes)?;
        if !graph.sparse_initializers().is_empty() || !graph.model_functions.is_empty() {
            return Err(reject(
                "portable import host v1 does not account for sparse initializers or model-local functions; lower them before host admission or use direct assembly",
            ));
        }
        for weight in graph.initializers().values() {
            if let WeightRef::Inline(tensor) = weight {
                tensor_payload_chunks(tensor).try_for_each(&mut charge_inline)?;
            }
        }
        pending.extend(graph.subgraphs().values().map(|body| (body, opset)));
        for node in graph.nodes().values() {
            let version = node.local_opset().or(opset);
            if !is_default_domain(node.domain())
                || !version.is_some_and(|version| {
                    version <= TARGET_ONNX_OPSET
                        && standard.get("", &node.op_type, version).is_some()
                })
            {
                return Err(reject(format!(
                    "graph {:?} node {:?} emits {:?}::{:?} at opset {version:?}, outside the portable host's standard ONNX operator set; decompose it to recognized default-domain ONNX operators or use direct assembly with an appropriate consumer",
                    graph.name,
                    node.name,
                    node.domain(),
                    node.op_type
                )));
            }
            for (name, attribute) in &node.attributes {
                match attribute {
                    // Indexed bodies replace the inline fallbacks at the same locations.
                    Attribute::Graph(body) => {
                        if graph
                            .subgraph(node.id(), &GraphAttribute::single(name.as_str()))
                            .is_none()
                        {
                            pending.push((body.as_ref(), opset));
                        }
                    }
                    Attribute::Graphs(bodies) => {
                        for (index, body) in bodies.iter().enumerate() {
                            if graph
                                .subgraph(node.id(), &GraphAttribute::element(name.as_str(), index))
                                .is_none()
                            {
                                pending.push((body, opset));
                            }
                        }
                    }
                    Attribute::Tensor(tensor) => {
                        tensor_payload_chunks(tensor).try_for_each(&mut charge_inline)?;
                    }
                    Attribute::Tensors(tensors) => {
                        tensors
                            .iter()
                            .flat_map(tensor_payload_chunks)
                            .try_for_each(&mut charge_inline)?;
                    }
                    Attribute::SparseTensor(_) | Attribute::SparseTensors(_) => {
                        return Err(reject(
                            "portable import host v1 does not account for sparse constant attributes; lower them before host admission or use direct assembly",
                        ));
                    }
                    _ if node.op_type == "Constant" => match (name.as_str(), attribute) {
                        ("value_int", Attribute::Int(value)) => charge_inline(size_of_val(value))?,
                        ("value_float", Attribute::Float(value)) => {
                            charge_inline(size_of_val(value))?;
                        }
                        ("value_ints", Attribute::Ints(values)) => {
                            charge_inline(size_of_val(values.as_slice()))?;
                        }
                        ("value_floats", Attribute::Floats(values)) => {
                            charge_inline(size_of_val(values.as_slice()))?;
                        }
                        ("value_string", Attribute::String(value)) => charge_inline(value.len())?,
                        ("value_strings", Attribute::Strings(values)) => {
                            values
                                .iter()
                                .map(Vec::len)
                                .try_for_each(&mut charge_inline)?;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn register<T>(entries: &mut Registry<T>, descriptor: Descriptor, implementation: T) -> Result<()> {
    let qualified = |id: &str| {
        id.contains('.')
            && id.split('.').all(|segment| {
                !segment.is_empty()
                    && segment
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            })
    };
    if descriptor.api != API_VERSION {
        return Err(reject(format!(
            "adapter {:?} requires import API {}, but the host implements {API_VERSION}; use a compatible adapter",
            descriptor.id, descriptor.api
        )));
    }
    if !qualified(descriptor.id)
        || !qualified(descriptor.input.id)
        || descriptor.implementation.is_empty()
    {
        return Err(reject(format!(
            "invalid descriptor for {:?}; supply qualified lowercase adapter/schema IDs and an implementation version",
            descriptor.id
        )));
    }
    let Entry::Vacant(entry) = entries.entry(descriptor.id) else {
        return Err(reject(format!(
            "duplicate adapter ID {:?}; register one implementation for this ID",
            descriptor.id
        )));
    };
    entry.insert((descriptor, implementation));
    Ok(())
}

fn admit_input(descriptor: Descriptor, schema: Schema, bytes: &[u8]) -> Result<ValidatedInput<'_>> {
    if descriptor.input != schema {
        return Err(reject(format!(
            "adapter {:?} accepts schema {} revision {}, not {} revision {}; select the matching input convention and revision",
            descriptor.id,
            descriptor.input.id,
            descriptor.input.revision,
            schema.id,
            schema.revision
        )));
    }
    for requirement in descriptor.required_semantics {
        admit_exact(
            requirement.surface,
            requirement.id.identity,
            requirement.id.version,
            descriptor.id,
            ExtensionConsumerSupport::Unsupported {
                scope: "portable import host",
                reason: "adapter registration does not supply a runtime semantic implementation",
                guidance: "use a fully portable expansion or a consumer that implements the typed requirement",
            },
            "use a fully portable expansion or a consumer that implements the typed requirement",
        )?;
    }
    Ok(ValidatedInput { schema, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::ComponentArtifact;
    use nxrt_ir::{DataType, Dim, Graph, Node, NodeId, Shape};
    use nxrt_loader::WeightStore;
    use std::sync::Arc;

    fn constant_graph(name: &str, attr: Attribute, dtype: DataType, shape: Shape) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import("", TARGET_ONNX_OPSET);
        let output = graph.create_named_value("constant", dtype, shape);
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![output]);
        node.attributes.insert(name.into(), attr);
        graph.insert_node(node);
        graph.set_outputs(vec![output]);
        graph
    }

    fn string_tensor(strings: Vec<Vec<u8>>) -> TensorData {
        TensorData {
            name: None,
            dtype: DataType::String,
            dims: vec![strings.len()],
            data: Vec::new().into(),
            strings: strings.into(),
        }
    }

    fn assert_inline_limit(graph: Graph, max_nodes: usize, bytes: usize) {
        let artifact = ModelAssembly::new(
            "model",
            ComponentArtifact::from_graph(graph),
            Arc::new(WeightStore::new()),
        )
        .finish()
        .unwrap();
        let mut limits = HostLimits {
            source_bytes: 0,
            probe_bytes: 0,
            spec_bytes: 0,
            graph: Limits {
                max_nodes,
                max_inline_bytes: bytes,
            },
            asset_bytes: 0,
            metadata_bytes: 0,
        };
        check_artifact(&artifact, limits).unwrap();
        limits.graph.max_inline_bytes -= 1;
        let error = check_artifact(&artifact, limits).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("aggregate inline constant bytes"),
            "{error}"
        );
    }

    #[test]
    fn budgets_tensor_and_alternate_constant_payloads() {
        use Attribute::*;
        use DataType::{Float32, Int64};
        let string = DataType::String;
        let one = vec![Dim::Static(1)];
        let two = vec![Dim::Static(2)];
        for (name, attr, dtype, shape, bytes) in [
            (
                "value",
                Tensor(string_tensor(vec![b"a".to_vec(), b"\xc3\xa9".to_vec()])),
                string,
                two.clone(),
                3,
            ),
            ("value_string", String(b"cat".to_vec()), string, vec![], 3),
            (
                "value_strings",
                Strings(vec![b"a".to_vec(), b"bc".to_vec()]),
                string,
                two.clone(),
                3,
            ),
            ("value_int", Int(1), Int64, vec![], 8),
            ("value_float", Float(1.0), Float32, vec![], 4),
            ("value_ints", Ints(vec![1, 2]), Int64, two.clone(), 16),
            ("value_floats", Floats(vec![1.0, 2.0]), Float32, two, 8),
        ] {
            let mut graph = constant_graph(name, attr, dtype, shape);
            let initializer = graph.create_named_value("initializer", string, one.clone());
            graph.set_initializer(
                initializer,
                WeightRef::Inline(Arc::new(string_tensor(vec![b"hi".to_vec()]))),
            );
            let output = graph.create_named_value("joined", string, one.clone());
            let mut node = Node::new(NodeId(0), "Concat", vec![Some(initializer)], vec![output]);
            node.attributes.insert("axis".into(), Int(0));
            graph.insert_node(node);
            graph.add_output(output);
            assert_inline_limit(graph, 2, bytes + 2);
        }
    }

    #[test]
    fn budgets_indexed_bodies_once_and_keeps_unindexed_fallbacks() {
        let branch = |value: &[u8]| {
            constant_graph(
                "value_string",
                Attribute::String(value.to_vec()),
                DataType::String,
                vec![],
            )
        };
        let mut graph = Graph::new();
        graph.set_opset_import("", TARGET_ONNX_OPSET);
        let cond = graph.create_named_value("cond", DataType::Bool, vec![]);
        let output = graph.create_named_value("result", DataType::String, vec![]);
        graph.set_inputs(vec![cond]);
        let mut node = Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]);
        node.attributes.insert(
            "then_branch".into(),
            Attribute::Graph(Box::new(branch(b"stale"))),
        );
        node.attributes.insert(
            "else_branch".into(),
            Attribute::Graph(Box::new(branch(b"de"))),
        );
        let node = graph.insert_node(node);
        graph.set_subgraph(node, "then_branch", branch(b"abc"));
        graph.set_outputs(vec![output]);
        assert_inline_limit(graph, 3, 5);
    }
}
