//! # `onnx-torch-importer`
//!
//! Pure, safe Rust importer for PyTorch 2.15 PT2 archives (`.pt2`) directly into
//! [`nxrt_ir::Graph`], [`nxrt_loader::WeightStore`], and optional
//! [`nxrt_metadata::program::CheckedDocument`], without depending on an execution
//! runtime, Python, or `libtorch`.
//!
//! ## Pipeline
//!
//! 1. **PT2 Archive Reader** ([`archive`]): Opens `.pt2` ZIP containers, detects root prefix,
//!    verifies `archive_format == "pt2"`, respects `byteorder` (`little`/`big`), parses weight
//!    and constant `PayloadConfig` manifests, materializes strided / offset raw tensors, and
//!    fails closed on pickled or custom/opaque payloads.
//! 2. **ExportedProgram Schema** ([`schema`]): Typed `serde::Deserialize` mirror of PyTorch's
//!    `torch/_export/serde/schema.py` (schema v8.x).
//! 3. **Signature & Stateful I/O Analysis** ([`signature`]): Maps parameters, buffers, and tensor
//!    constants to initializers; promotes mutated buffers and mutated parameters to paired
//!    `(state_input, state_output)` graph ports where each `state_input` is **both** a graph
//!    input and an overridable initializer, exported with ONNX IR 14 by default.
//! 4. **ATen / Prims / SymOps Lowering** ([`ops`], [`builder`], [`promotion`]): Lowers
//!    PyTorch operators directly onto ONNX opset 29 (and `pkg.torch.aten` opset 1 with portable
//!    model-local `FunctionProto` fallbacks for matrix decompositions) with PyTorch dtype
//!    promotion semantics, collecting all unsupported ops across the graph in one actionable
//!    diagnostic.
//! 5. **Shape Inference & Optimization**: Runs `nxrt-shape-inference`
//!    (`native_runtime_registry`, `MergePolicy::Permissive`) and optional `ConstantFolding` +
//!    `DeadNodeElimination` via `nxrt-optimizer`.
//! 6. **Model Assembly**: Bind the final signature and the original initializer
//!    owner. Stateful programs (or programs explicitly requesting metadata)
//!    supply their canonical workflow declaration to Mobius for finalization.

#![forbid(unsafe_code)]

pub mod archive;
pub mod builder;
pub mod error;
pub mod metadata;
pub mod ops;
pub mod promotion;
pub mod schema;
pub mod signature;

use std::collections::BTreeMap;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::Arc;

use nxrt_ir::graph_rewrite::PassContext;
use nxrt_ir::{Graph, TensorData, WeightRef};
use nxrt_loader::{Model, ModelMetadata, WeightStore, write_model};
use nxrt_metadata::program::CheckedDocument;
use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
use nxrt_optimizer::{default_passes, run_passes, standard_fusion_passes};
use nxrt_shape_inference::{InferenceRegistry, MergePolicy};

pub mod extensions;

/// Default ONNX IR version emitted by `onnx-torch-importer` (IR version 14).
pub const DEFAULT_IMPORT_IR_VERSION: i64 = nxrt_loader::DEFAULT_IR_VERSION;

/// Single target ONNX `ai.onnx` opset version emitted by `onnx-torch-importer` (opset 29).
pub const DEFAULT_IMPORT_OPSET_VERSION: u64 = nxrt_ir::TARGET_ONNX_OPSET;

pub use archive::{ArchiveInfo, ByteOrder, Pt2Archive};
pub use error::{ImportError, Result, UnsupportedOp};
pub use metadata::StateHint;
pub use signature::{
    PortDescriptor, ProgramSignature, StatePortPair, StateSourceKind, UserOutputSlot,
};

/// Controls when [`ImportedProgram::inference_metadata`] is synthesized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetadataPolicy {
    /// Emit `CheckedDocument` automatically whenever the imported program has stateful I/O.
    #[default]
    Auto,
    /// Always emit `CheckedDocument`, even for stateless models.
    Always,
    /// Never emit `CheckedDocument`.
    Never,
}

/// Configuration options for [`import_pt2`] and [`import_pt2_bytes`].
#[derive(Debug, Clone)]
pub struct ImportOptions {
    /// Specific model name to import from a multi-model `.pt2` archive (`models/<name>.json`).
    /// When `None`, selects the sole model or `"model"`.
    pub model_name: Option<String>,
    /// Run `nxrt-shape-inference` after lowering (default: `true`).
    pub run_shape_inference: bool,
    /// Run `ConstantFolding` + `DeadNodeElimination` (and [`Self::fuse_standard_ops`] when
    /// enabled) after shape inference (default: `true`).
    pub optimize: bool,
    /// When [`Self::optimize`] is `true`, also run `StandardOpFusion` (`RotaryEmbedding`,
    /// `LinearAttention`, `RMSNormalization`, `LayerNormalization`, `Attention`, `Gelu`, `Swish`, `SwiGLU`, `GeGLU`)
    /// so imported graphs and converted `.onnx` files emit fused opset-29 standard operators
    /// directly (default: `true`).
    pub fuse_standard_ops: bool,
    /// When to synthesize [`CheckedDocument`] (default: [`MetadataPolicy::Auto`]).
    pub metadata_policy: MetadataPolicy,
    /// Optional ONNX artifact path recorded inside synthesized `CheckedDocument`
    /// (defaults to `<model_name>.onnx`).
    pub artifact_name: Option<String>,
    /// Optional per-state metadata hints keyed by PyTorch FQN or state port name.
    pub state_hints: BTreeMap<String, StateHint>,
    /// Opt in to zero-copy memory-mapped weight loading for on-disk uncompressed (`STORED`),
    /// little-endian, contiguous, zero-offset `.pt2` entries (`WeightRef::External`).
    ///
    /// Default is `false` so `import_pt2` produces self-contained owned inline weights that remain
    /// valid even if the `.pt2` file is deleted or modified after import. When `true`, callers
    /// must keep the backing `.pt2` file unchanged on disk for the lifetime of the imported
    /// `WeightStore` and any session built from it.
    pub zero_copy_mmap: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            model_name: None,
            run_shape_inference: true,
            optimize: true,
            fuse_standard_ops: true,
            metadata_policy: MetadataPolicy::Auto,
            artifact_name: None,
            state_hints: BTreeMap::new(),
            zero_copy_mmap: false,
        }
    }
}

type Product = nxrt_mobius::assembly::ModelArtifact<
    WeightStore,
    nxrt_metadata::program::resolve::ResolvedPackage,
>;
type Component = nxrt_mobius::assembly::ModelComponent<WeightStore>;

enum Artifact {
    Bare(Box<Component>),
    Checked(Box<Product>),
}

/// Result of importing a PyTorch `.pt2` archive into ONNX IR.
pub struct ImportedProgram {
    /// Selected model name from `models/<model_name>.json`.
    pub model_name: String,
    artifact: Artifact,
    /// Public user inputs/outputs and stateful I/O summary.
    pub signature: ProgramSignature,
    /// Paired `(state_input, state_output)` ports for mutated buffers, parameters, and user inputs.
    pub stateful_io: Vec<StatePortPair>,
}

impl ImportedProgram {
    fn component(&self) -> &Component {
        match &self.artifact {
            Artifact::Bare(component) => component,
            Artifact::Checked(product) => product
                .single()
                .expect("PT2 assembly retains its single graph"),
        }
    }
    pub fn graph(&self) -> &Graph {
        self.component().component().graph()
    }
    pub fn weights(&self) -> &Arc<WeightStore> {
        self.component().weights()
    }

    /// Borrow the immutable product for direct execution or publication.
    pub fn product(&self) -> Option<&Product> {
        match &self.artifact {
            Artifact::Bare(_) => None,
            Artifact::Checked(product) => Some(product),
        }
    }
    pub fn inference_metadata(&self) -> Option<&CheckedDocument> {
        self.product()?
            .metadata()
            .map(|resolved| resolved.declaration())
    }

    /// Move the checked graph and its original owner, without reassembly.
    pub fn into_product(self) -> Result<Product> {
        match self.artifact {
            Artifact::Checked(product) => Ok(*product),
            Artifact::Bare(_) => Err(ImportError::MetadataSynthesis(
                "package needs a declaration, select MetadataPolicy::Always".into(),
            )),
        }
    }

    /// Detach the graph for editing or a graph-only session. This consumes
    /// the proof so an edited graph must be assembled again before publication.
    pub fn into_graph(self) -> (Graph, Arc<WeightStore>) {
        let component = match self.artifact {
            Artifact::Bare(c) => *c,
            Artifact::Checked(product) => {
                product
                    .into_single()
                    .expect("PT2 product has one graph and no side assets")
                    .0
            }
        };
        let (artifact, weights) = component.into_parts();
        (artifact.into_parts().0, weights)
    }

    pub fn metadata_json(&self) -> Result<Option<String>> {
        self.inference_metadata()
            .map(|doc| serde_json::to_string_pretty(doc.document()))
            .transpose()
            .map_err(|e| ImportError::Encode(format!("serialize program declaration: {e}")))
    }
    pub fn to_onnx_model(&self) -> Result<Model<'_>> {
        Ok(self.model(self.metadata_json()?))
    }
    fn model(&self, json: Option<String>) -> Model<'_> {
        let mut meta = ModelMetadata {
            ir_version: self.graph().ir_version.unwrap_or(DEFAULT_IMPORT_IR_VERSION),
            producer_name: "onnx-torch-importer".to_string(),
            producer_version: env!("CARGO_PKG_VERSION").to_string(),
            graph_name: self.model_name.clone(),
            ..ModelMetadata::default()
        };
        if let Some(json) = json {
            meta.metadata_props
                .push(("nxrt.inference_metadata".to_string(), json));
        }
        Model::new(self.graph())
            .with_metadata(meta)
            .with_weights(self.weights())
    }

    /// Bind the declaration to the destination exactly once. Return the
    /// embedded bytes for a matching optional sidecar, or None for bare export.
    pub fn write_onnx(&self, path: impl AsRef<Path>) -> Result<Option<String>> {
        let path = path.as_ref();
        let json = if let Some(product) = self.product() {
            let name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
                ImportError::Encode(format!("use a UTF-8 artifact name for {}", path.display()))
            })?;
            let doc = product
                .metadata()
                .expect("checked PT2 product")
                .declaration();
            Some(
                doc.single_graph_json(
                    product.primary_id().ok_or_else(|| {
                        ImportError::Encode("ONNX export requires a primary graph".into())
                    })?,
                    name,
                )
                .map_err(|e| ImportError::Encode(e.to_string()))?,
            )
        } else {
            None
        };
        let model = self.model(json);
        write_model(&model, path)
            .map_err(|e| ImportError::Encode(format!("write {}: {e}", path.display())))?;
        Ok(model
            .metadata
            .metadata_props
            .into_iter()
            .find_map(|(key, json)| (key == "nxrt.inference_metadata").then_some(json)))
    }

    /// Access the initial default tensors attached as ONNX IR >= 4 overridable initializers
    /// on every stateful input port.
    pub fn initial_state_tensors(&self) -> Vec<(&StatePortPair, Option<&Arc<TensorData>>)> {
        self.stateful_io
            .iter()
            .map(|pair| {
                let tensor =
                    self.graph()
                        .initializer(pair.input_value)
                        .and_then(|wref| match wref {
                            WeightRef::Inline(td) => Some(td),
                            _ => None,
                        });
                (pair, tensor)
            })
            .collect()
    }
}

/// List all model names (`models/<name>.json`) contained in a `.pt2` file on disk.
pub fn list_pt2_models(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let archive = Pt2Archive::open(path)?;
    Ok(archive.model_names().to_vec())
}

/// List all model names (`models/<name>.json`) contained in an in-memory `.pt2` byte slice.
pub fn list_pt2_models_bytes(bytes: &[u8]) -> Result<Vec<String>> {
    let archive = Pt2Archive::from_bytes(bytes)?;
    Ok(archive.model_names().to_vec())
}

/// Import a `.pt2` archive from disk into ONNX IR (and optional `CheckedDocument`).
pub fn import_pt2(path: impl AsRef<Path>, options: &ImportOptions) -> Result<ImportedProgram> {
    let path_ref = path.as_ref();
    if options.zero_copy_mmap {
        let mut weights = WeightStore::new();
        weights
            .map_external(path_ref)
            .map_err(|err| ImportError::InvalidArchive {
                reason: format!(
                    "failed to memory-map `.pt2` archive '{}' for zero-copy import: {err}",
                    path_ref.display()
                ),
                suggestion: "Ensure the `.pt2` file exists and is readable on disk, or set `ImportOptions::zero_copy_mmap = false`.".to_string(),
            })?;
        // Parse the ZIP container directly from the exact immutable mmap backing held by
        // `WeightStore`, avoiding any second open or pathname TOCTOU race.
        let retained = weights.retained_external_mappings().next().ok_or_else(|| {
            ImportError::InvalidArchive {
                reason: format!(
                    "WeightStore did not retain an external mapping for '{}'",
                    path_ref.display()
                ),
                suggestion: "Retry with `ImportOptions::zero_copy_mmap = false`.".to_string(),
            }
        })?;
        let mut archive = Pt2Archive::from_mapped_bytes(path_ref, retained.bytes())?;
        return import_from_archive(&mut archive, options, weights, true, None);
    }
    let mut archive = Pt2Archive::open(path_ref)?;
    import_from_archive(&mut archive, options, WeightStore::new(), false, None)
}

/// Import a `.pt2` archive from in-memory bytes into ONNX IR (and optional `CheckedDocument`).
pub fn import_pt2_bytes(bytes: &[u8], options: &ImportOptions) -> Result<ImportedProgram> {
    let mut archive = Pt2Archive::from_bytes(bytes)?;
    import_from_archive(&mut archive, options, WeightStore::new(), false, None)
}

fn import_from_archive<R: Read + Seek>(
    archive: &mut Pt2Archive<R>,
    options: &ImportOptions,
    weights: WeightStore,
    zero_copy_mmap: bool,
    lowerings: Option<extensions::SelectedLowerings<'_>>,
) -> Result<ImportedProgram> {
    let model_name = archive.resolve_model_name(options.model_name.as_deref())?;
    let ep = archive.load_exported_program(&model_name)?;
    let weights_cfg = archive.load_weights_config(&model_name)?;
    let constants_cfg = archive.load_constants_config(&model_name)?;

    let mut graph = Graph::new();
    graph.name = model_name.clone();

    let mut prepared = signature::analyze_and_prepare(
        &mut graph,
        &ep,
        archive,
        &weights_cfg,
        &constants_cfg,
        weights,
        zero_copy_mmap,
    )?;

    {
        let mut builder = builder::IrBuilder::new(&mut graph);
        ops::lower_fx_graph(
            &mut builder,
            &mut prepared,
            &ep.graph_module.graph,
            lowerings,
        )?;
        signature::finalize_outputs(
            &mut builder,
            &mut prepared,
            &ep.graph_module.graph.tensor_values,
        )?;
    }
    ops::linalg::reconcile_linalg_functions(&mut graph);

    // Stage 5: Shape inference & device-independent optimization.
    if options.run_shape_inference {
        let registry = InferenceRegistry::native_runtime_registry();
        let opsets = graph.opset_imports().clone();
        registry
            .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
            .map_err(|err| ImportError::ShapeInference(format!("{err}")))?;
    }

    if options.optimize {
        let passes = if options.fuse_standard_ops {
            standard_fusion_passes()
        } else {
            default_passes()
        };
        run_passes(&mut graph, &passes, &PassContext::new())
            .map_err(|err| ImportError::Optimization(format!("{err}")))?;
        // Reconcile model-local FunctionProtos after DCE/optimization so a dead complex linalg
        // call removed by DCE never strips the portable fallback from a surviving real call.
        ops::linalg::reconcile_linalg_functions(&mut graph);
        if options.run_shape_inference {
            let registry = InferenceRegistry::native_runtime_registry();
            let opsets = graph.opset_imports().clone();
            registry
                .infer_graph(&mut graph, &opsets, MergePolicy::Permissive)
                .map_err(|err| ImportError::ShapeInference(format!("{err}")))?;
        }
    }

    let mut sig = prepared.signature;
    sig.bind_final_graph(&graph)?;

    // Stage 6: Synthesize CheckedDocument when stateful or explicitly requested.
    let should_emit_metadata = match options.metadata_policy {
        MetadataPolicy::Always => true,
        MetadataPolicy::Never => false,
        MetadataPolicy::Auto => !sig.state_pairs.is_empty(),
    };

    let declaration = if should_emit_metadata {
        let artifact_name = options
            .artifact_name
            .clone()
            .unwrap_or_else(|| format!("{model_name}.onnx"));
        Some(metadata::declare_inference_metadata(
            &model_name,
            &artifact_name,
            &graph,
            &sig,
            &options.state_hints,
        )?)
    } else {
        None
    };
    let assembly_error =
        |error: nxrt_mobius::MobiusError| ImportError::MetadataSynthesis(error.to_string());
    let assembly = ModelAssembly::new(
        signature::sanitize_ident(&model_name),
        ComponentArtifact::from_graph(graph),
        Arc::new(prepared.weights),
    );
    let artifact = match declaration {
        Some(doc) => Artifact::Checked(Box::new(
            assembly.finish_program(doc).map_err(assembly_error)?,
        )),
        None => Artifact::Bare(Box::new(
            assembly
                .finish()
                .and_then(|m| m.into_single())
                .map_err(assembly_error)?
                .0,
        )),
    };
    let stateful_io = sig.state_pairs.clone();
    Ok(ImportedProgram {
        model_name,
        artifact,
        signature: sig,
        stateful_io,
    })
}
