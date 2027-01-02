//! Bind logical inputs to a package and execute its admitted workflow.
//! Package-owned transforms can reuse their request-local staging buffers
//! between invocations. The workflow retains its own Loop and Carry semantics.
mod canvas;
pub mod classification;
pub mod decoder;
mod discovery;
mod execution;
pub use execution::Execution;
pub mod embedding;
pub mod entailment;
pub mod foreground;
pub mod promptable_segmentation;
pub mod seeded_normal;
pub mod semantic_segmentation;
pub mod video_caption;
pub mod voice;
pub use discovery::{
    Availability, Descriptor, FiniteModel, InspectedModel, Interface, PreviewModel,
    PublicationModel, Selection, SpeechInterface, TensorModel,
};
mod finite;
pub(crate) mod generation;
pub use finite::TensorEntry;
pub(crate) use finite::{finite_driver_id, finite_interface};
pub use generation::{
    GeneratedTokens, GenerationView, TextGenerator, TokenEvent, TokenPrompt, TokenRendering,
    TokenStream,
};
pub use nxrt_model_io::{ChatMessage, TemplateLimits};
mod forecast;
mod grid;
pub use forecast::{ForecastLimits, GridForecast};
mod preview;
pub use preview::{NoInput, Preview, PreviewOutcome, Revision};
mod registry;
mod runner;
mod tensor_map;
pub use registry::{TensorContract, TensorExecutor, TensorRegistry};
pub use runner::{StreamRequest, StreamRun, StreamRunner};
pub use tensor_map::{StreamOutcome, TensorMap, TensorPacket};
pub mod speculation;
pub mod synthesis;
pub mod text;
pub mod tools;
pub mod transport;
mod upload;
mod upload_run;
use crate::{
    Engine, EngineConfig, GeneratePrompt, GenerateRequest, PipelineGenerateRequest,
    managed::PreparedWorkflowPackage, pipeline::PipelineTensors,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::DataType;
pub use nxrt_metadata::application::{ApplicationIo, Binding, Input, ScalarKind};
use nxrt_metadata::application::{ApplicationProgram, Transform, Usage};
use nxrt_model_io::Value;
pub use nxrt_session::Tensor;
use std::{collections::BTreeMap, path::Path, sync::Arc};
pub use upload::TensorUpload;
pub use upload_run::{TensorChunk, UploadRequest, UploadResult};

pub type Fields = BTreeMap<String, Tensor>;
pub enum Argument {
    Tensor(Tensor),
    Fields(Fields),
    Count(u64),
    Flag(bool),
    Names(Vec<String>),
}
pub type Inputs = BTreeMap<String, Argument>;

/// A prepared engine with package-defined input bindings. Each call to [Self::run]
/// starts a fresh workflow invocation.
pub struct ApplicationModel {
    backend: Backend,
}

enum Backend {
    Workflow {
        engine: Box<Engine>,
        io: ApplicationIo,
        program: Option<Box<ApplicationProgram>>,
    },
    Program(Box<ProgramOwner>),
}

enum PublicPlan {
    Grid(Box<forecast::ForecastPlan>),
    Tensor {
        entry: TensorEntry,
        io: ApplicationIo,
    },
}

struct ProgramOwner {
    runtime: crate::pipeline::program::ProgramRuntime,
    plan: PublicPlan,
    generation: generation::GenerationAssets,
    prompts: BTreeMap<String, nxrt_ir::TensorBytes>,
    scope: crate::ProcessorAllocationScope,
    resources: Arc<crate::EngineResources>,
}

impl ProgramOwner {
    fn authorize(&self, target: &TensorEntry) -> Result<()> {
        let PublicPlan::Tensor { entry, .. } = &self.plan else {
            bail!("use open_tensors to call a grid program directly")
        };
        match (entry, target) {
            (TensorEntry::Program(selected), TensorEntry::Program(key))
            | (TensorEntry::Projection(selected), TensorEntry::Projection(key))
                if selected == key =>
            {
                Ok(())
            }
            (TensorEntry::Program(selected), TensorEntry::Projection(key))
                if self.runtime.package().projection(key)?.0.program.as_ref() == Some(selected) =>
            {
                Ok(())
            }
            _ => bail!("call the selected program or an authorized projection of it"),
        }
    }

    fn finite_budget(&self) -> crate::pipeline::program::Budget {
        finite_budget(&self.resources)
    }
}

pub(crate) fn finite_budget(
    resources: &crate::EngineResources,
) -> crate::pipeline::program::Budget {
    crate::pipeline::program::Budget {
        instructions: 65536,
        events: 0,
        bytes: usize::try_from(resources.snapshot().resolved_limits.host_ram_bytes)
            .unwrap_or(usize::MAX),
    }
}

pub(crate) fn feedback_dtype(
    name: &str,
    dtype: nxrt_metadata::program::Dtype,
) -> Result<nxrt_ir::DataType> {
    use nxrt_ir::DataType;
    use nxrt_metadata::program::Dtype;
    Ok(match dtype {
        Dtype::Float32 => DataType::Float32,
        Dtype::Float16 => DataType::Float16,
        Dtype::Bfloat16 => DataType::BFloat16,
        Dtype::Int64 => DataType::Int64,
        Dtype::Int8 => DataType::Int8,
        Dtype::Uint8 => DataType::Uint8,
        _ => bail!("{name}: unsupported feedback dtype {dtype:?}"),
    })
}
/// Pin provider choices with the declaration that was inspected. Live
/// revocation is still checked when preparing and invoking the selected step.
struct ProgramInspection {
    package: nxrt_model_io::program::Inspection,
    steps: crate::pipeline::program::StepBindings,
}
impl ProgramInspection {
    fn new(package: nxrt_model_io::program::Inspection, config: &EngineConfig) -> Self {
        let steps = config
            .workflow_steps
            .resolve(package.declaration())
            .configure(config.disabled_workflow_drivers.clone());
        Self { package, steps }
    }
    fn declaration(&self) -> &nxrt_metadata::program::CheckedDocument {
        self.package.declaration()
    }
}

/// Bound package assets before any graph session is constructed.
struct ProgramAssembly {
    product: nxrt_model_io::program::Product,
    options: crate::managed::ManagedLoadOptions,
    resources: crate::EngineResources,
    steps: crate::pipeline::program::StepBindings,
}

/// Frozen inputs to worker creation. New workers share immutable weights,
/// resource authority and provider choices, never mutable graph sessions.
struct ProgramWorkers {
    product: nxrt_model_io::program::Product,
    target: TensorEntry,
    resources: Arc<crate::EngineResources>,
    steps: crate::pipeline::program::StepBindings,
    weights: nxrt_session::SharedWeightGroup,
    limits: nxrt_loader::OnnxLoadLimits,
    capacity: std::num::NonZeroUsize,
}

impl ProgramWorkers {
    fn new(assembly: ProgramAssembly, target: TensorEntry) -> Self {
        Self {
            product: assembly.product,
            target,
            resources: Arc::new(assembly.resources),
            steps: assembly.steps,
            weights: nxrt_session::SharedWeightGroup::new("application program workers"),
            limits: assembly.options.limits,
            capacity: assembly.options.capacity,
        }
    }

    fn build(&self) -> Result<TensorModel> {
        let mut options = crate::managed::ManagedLoadOptions::native_worker(
            &self.resources,
            self.limits,
            self.capacity,
        )?;
        options.resources = options.resources.weight_sharing_group(&self.weights);
        let steps = self.steps.for_worker(&options.scope);
        ApplicationModel::bind_product(
            &self.product,
            options,
            self.resources.clone(),
            Some(self.target.clone()),
            steps,
        )
        .map(TensorModel)
    }
}

impl ProgramAssembly {
    fn tensors(self, target: TensorEntry) -> Result<TensorModel> {
        ApplicationModel::bind_product(
            &self.product,
            self.options,
            self.resources,
            Some(target),
            self.steps,
        )
        .map(TensorModel)
    }
}

fn validate_drivers(config: &EngineConfig) -> Result<()> {
    for driver in &config.disabled_workflow_drivers {
        nxrt_metadata::program::validate_contract(driver)
            .with_context(|| format!("invalid disabled workflow driver {driver:?}"))?;
    }
    Ok(())
}

impl ApplicationModel {
    /// Open the root workflow. For an initially empty KV history, set
    /// `EngineConfig::context_limit` if the package does not bound the history.
    /// Each `run` starts a fresh invocation, including its private state.
    pub fn open(path: &Path, config: EngineConfig) -> Result<Self> {
        if let Some(inspection) = nxrt_model_io::program::Inspection::discover(
            path,
            Default::default(),
            &config.onnx_load_limits,
        )? {
            return Self::prepare_program(inspection, config, None);
        }
        let engine = match PreparedWorkflowPackage::discover(path, None, &config)? {
            Some(package) => package.into_application_engine()?,
            None => Engine::from_dir(path, config)?,
        };
        if let Some((name, output)) = engine.package_workflow().and_then(|w| {
            w.outputs.iter().find(|(_, o)| {
                !matches!(o.family, nxrt_metadata::WorkflowOutputFamily::Materialized)
            })
        }) {
            bail!(
                "outputs.{name}.family is {:?}, select nxrt.publications to preserve ordered records instead of requesting one result",
                output.family
            );
        }
        let program = engine
            .metadata()
            .preprocessing
            .as_ref()
            .and_then(|p| p.application.clone());
        Self::bind(engine, program)
    }

    /// Run a named public program or its direct tensor projection, independently
    /// of the default entry and optional application drivers.
    pub fn open_tensors(path: &Path, config: EngineConfig, entry: TensorEntry) -> Result<Self> {
        let inspection = nxrt_model_io::program::Inspection::discover(
            path,
            Default::default(),
            &config.onnx_load_limits,
        )?
        .context("supply a directory or archive with a v3 program declaration")?;
        Self::prepare_program(inspection, config, Some(entry))
    }

    /// Bind a selected entry from the same inspection used for discovery.
    pub fn prepare_program(
        inspection: nxrt_model_io::program::Inspection,
        config: EngineConfig,
        selected: Option<TensorEntry>,
    ) -> Result<Self> {
        let assembly =
            Self::assemble_program(ProgramInspection::new(inspection, &config), config, vec![])?;
        Self::bind_product(
            &assembly.product,
            assembly.options,
            assembly.resources,
            selected,
            assembly.steps,
        )
    }

    fn assemble_program(
        inspection: ProgramInspection,
        config: EngineConfig,
        adapters: Vec<nxrt_metadata::program::Interface>,
    ) -> Result<ProgramAssembly> {
        validate_drivers(&config)?;
        let (options, resources) =
            crate::managed::ManagedLoadOptions::for_host(&config, std::num::NonZeroUsize::MIN)?;
        let ProgramInspection {
            package: inspection,
            mut steps,
        } = inspection;
        steps.adapters = adapters;
        steps = steps.placed(config.host_placement, &options.scope);
        let product = inspection.prepare_in(
            None,
            &[],
            config.onnx_load_limits.text_bytes.get(),
            options.mapping_admission.clone(),
            &steps,
        )?;
        Ok(ProgramAssembly {
            product,
            options,
            resources,
            steps,
        })
    }

    /// Bind an in-memory checked assembly without publishing or reparsing it.
    /// The caller owns admission for source weight mappings. Execution uses
    /// the configured host governor just as it does for reopened packages.
    pub fn from_product(
        product: &nxrt_model_io::program::Product,
        config: EngineConfig,
        selected: Option<TensorEntry>,
    ) -> Result<Self> {
        validate_drivers(&config)?;
        let (options, resources) =
            crate::managed::ManagedLoadOptions::for_host(&config, std::num::NonZeroUsize::MIN)?;
        let steps = config
            .workflow_steps
            .resolve(
                product
                    .metadata()
                    .context("package needs a checked declaration")?
                    .declaration(),
            )
            .configure(config.disabled_workflow_drivers)
            .placed(config.host_placement, &options.scope);
        Self::bind_product(product, options, resources, selected, steps)
    }

    fn bind_product(
        product: &nxrt_model_io::program::Product,
        options: crate::managed::ManagedLoadOptions,
        resources: impl Into<Arc<crate::EngineResources>>,
        selected: Option<TensorEntry>,
        steps: crate::pipeline::program::StepBindings,
    ) -> Result<Self> {
        let metadata = product
            .metadata()
            .context("package needs a checked declaration")?;
        let doc = metadata.declaration().document();
        let (entry, grid) = if let Some(entry) = selected {
            (entry, None)
        } else {
            let entry = doc
                .default
                .clone()
                .context("select a named entry with open_tensors or declare a default program")?;
            let mut grids = doc.interfaces.iter().filter(|(_, v)| {
                steps.enabled(nxrt_metadata::application::REGULAR_GRID)
                    && v.contract.as_deref() == Some(nxrt_metadata::application::REGULAR_GRID)
                    && v.program == doc.default
            });
            let grid = grids.next().map(|(key, _)| key.clone());
            ensure!(
                grids.next().is_none(),
                "multiple grid interfaces match the default program, select one with GridForecast::bind"
            );
            (TensorEntry::Program(entry), grid)
        };
        let refreshed;
        let selected = match &entry {
            TensorEntry::Program(name) => name,
            TensorEntry::Projection(key) => {
                refreshed = steps.refresh(metadata)?;
                refreshed
                    .as_ref()
                    .unwrap_or(metadata)
                    .projection(key)?
                    .0
                    .program
                    .as_ref()
                    .context("select a direct projection of one program")?
            }
        };
        let with_generation = steps.enabled(nxrt_metadata::program::generation::CONTRACT);
        let mut prompts = BTreeMap::new();
        if steps.enabled(nxrt_metadata::program::prompts::CONTRACT) {
            for (key, view) in &doc.interfaces {
                if view.program.as_ref() == Some(selected)
                    && let Ok((binding, _)) =
                        nxrt_metadata::program::prompts::PromptRows::bind(view, &doc.programs)
                    && let Some(bytes) = product.assets().get(&binding.tokenizer)
                {
                    prompts.insert(key.clone(), bytes.clone());
                }
            }
        }
        let runtime = steps.prepare(
            product,
            &[selected],
            &options.resources,
            &Default::default(),
            Default::default(),
            options.allocator,
        )?;

        let generation =
            if with_generation && grid.is_none() && matches!(entry, TensorEntry::Program(_)) {
                generation::GenerationAssets::for_program(product, doc, selected)
            } else {
                Default::default()
            };
        let plan = if let Some(name) = grid {
            PublicPlan::Grid(Box::new(forecast::ForecastPlan::bind(&runtime, &name)?))
        } else {
            let io = finite::describe(&entry, &runtime)?;
            PublicPlan::Tensor { entry, io }
        };
        Ok(Self {
            backend: Backend::Program(Box::new(ProgramOwner {
                runtime,
                plan,
                generation,
                prompts,
                scope: options.scope,
                resources: resources.into(),
            })),
        })
    }

    fn bind(engine: Engine, program: Option<ApplicationProgram>) -> Result<Self> {
        let workflow = engine
            .package_workflow()
            .context("expected a package with a workflow")?;
        let io = interface(workflow, program.as_ref())?;
        Ok(Self {
            backend: Backend::Workflow {
                engine: Box::new(engine),
                io,
                program: program.map(Box::new),
            },
        })
    }
    pub fn io(&self) -> &ApplicationIo {
        match &self.backend {
            Backend::Workflow { io, .. } => io,
            Backend::Program(owner) => match &owner.plan {
                PublicPlan::Grid(plan) => plan.io(),
                PublicPlan::Tensor { io, .. } => io,
            },
        }
    }
    pub fn describe_json(&self) -> Result<String> {
        #[derive(serde::Serialize)]
        struct Description<'a> {
            #[serde(flatten)]
            io: &'a ApplicationIo,
            #[serde(skip_serializing_if = "Option::is_none")]
            transform: Option<&'a Transform>,
        }
        Ok(serde_json::to_string(&Description {
            io: self.io(),
            transform: match &self.backend {
                Backend::Workflow { program, .. } => program.as_ref().map(|p| &p.transform),
                Backend::Program(owner) => match &owner.plan {
                    PublicPlan::Grid(plan) => Some(plan.transform()),
                    PublicPlan::Tensor { .. } => None,
                },
            },
        })?)
    }
    /// Explicit Host routes committed for the selected V3 graph sessions.
    /// Components using the default session provider order have no named route.
    pub fn program_providers(&self) -> Result<BTreeMap<String, String>> {
        let Backend::Program(owner) = &self.backend else {
            bail!("open a V3 tensor program to inspect its component routes")
        };
        Ok(owner.runtime.component_providers())
    }

    /// Call the selected tensor entry or one of its direct projections.
    /// A model prepared for a projection stays restricted to that projection.
    pub fn call(
        &mut self,
        target: &TensorEntry,
        inputs: BTreeMap<String, Tensor>,
        budget: crate::pipeline::program::Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<crate::pipeline::program::Committed> {
        let Backend::Program(owner) = &mut self.backend else {
            bail!("select a v3 tensor program")
        };
        owner.authorize(target)?;
        match target {
            TensorEntry::Program(key) => owner.runtime.run(key, inputs, budget, cancelled),
            TensorEntry::Projection(key) => owner.runtime.project(key, inputs, budget, cancelled),
        }
    }
    /// Execute the selected program with ordered, rollback-capable delivery.
    /// The caller supplies a unique transaction and lineage. After a successful
    /// begin, cancellation or sink refusal aborts every stream in this call.
    pub fn call_revising(
        &mut self,
        inputs: BTreeMap<String, Tensor>,
        budget: crate::pipeline::program::Budget,
        cancelled: &dyn Fn() -> bool,
        id: crate::pipeline::program::RevisionId,
        sink: &mut dyn crate::pipeline::program::RevisionSink,
    ) -> Result<crate::pipeline::program::Committed> {
        let Backend::Program(owner) = &mut self.backend else {
            bail!("select a v3 revision program")
        };
        let PublicPlan::Tensor {
            entry: TensorEntry::Program(key),
            ..
        } = &owner.plan
        else {
            bail!("select a public revision program directly")
        };
        owner
            .runtime
            .run_revising(key, inputs, budget, cancelled, id, sink)
    }

    /// Resolve delivery only for the selected tensor program.
    pub fn audio(&self, key: &str) -> Result<crate::pipeline::ProgramAudio> {
        let Backend::Program(owner) = &self.backend else {
            bail!("select a V3 tensor program for audio delivery")
        };
        let audio = owner.runtime.audio(key)?;
        owner.authorize(&TensorEntry::Program(audio.program().to_owned()))?;
        Ok(audio)
    }

    /// Encode a committed waveform using the program's resource limit.
    pub fn render_audio(&mut self, key: &str, args: Inputs) -> Result<crate::EncodedAudio> {
        let audio = self.audio(key)?;
        ensure!(
            audio.format().delivery == nxrt_metadata::MediaDelivery::Buffered,
            "interfaces.{key}: select buffered audio"
        );
        let Backend::Program(owner) = &self.backend else {
            bail!("select a V3 tensor program for audio delivery")
        };
        let budget = owner.finite_budget();
        let fields = self.run(args)?;
        let name = &audio.format().output;
        audio.encode_buffered(
            fields
                .get(name)
                .with_context(|| format!("interfaces.{key}: program omitted waveform {name}"))?,
            budget.bytes,
        )
    }

    pub fn run(&mut self, args: Inputs) -> Result<Fields> {
        let (engine, io, program) = match &mut self.backend {
            Backend::Workflow {
                engine,
                io,
                program,
            } => (engine, io, program),
            Backend::Program(owner) => {
                let step = owner.finite_budget();
                return match &owner.plan {
                    PublicPlan::Tensor { entry, io } => {
                        finite::run(&mut owner.runtime, entry, io, args, step)
                    }
                    PublicPlan::Grid(plan) => plan.run(
                        &mut owner.runtime,
                        args,
                        ForecastLimits {
                            steps: 4096,
                            rows: 4096,
                            output_bytes: step.bytes,
                            step,
                        },
                        &|| false,
                    ),
                };
            }
        };
        validate_args(io, &args)?;
        match program {
            None => run_tensors(engine, io, args),
            Some(program) => {
                let bound = BoundInputs::new(program, &args)?;
                let steps = bound.count(Usage::Iterations)?;
                match &program.transform {
                    Transform::RegularGrid(spec) => {
                        let adapter = grid::bind(spec, &bound, steps, None)?;
                        iterate(engine, steps, adapter)
                    }
                }
            }
        }
    }
}

fn validate_args(io: &ApplicationIo, args: &Inputs) -> Result<()> {
    for name in args.keys() {
        ensure!(
            io.inputs.contains_key(name),
            "unknown application input {name:?}, inspect ApplicationModel::io()"
        );
    }
    for group in &io.exactly_one {
        ensure!(
            group.iter().filter(|n| args.contains_key(*n)).count() == 1,
            "supply exactly one input from {group:?}"
        );
    }
    for group in &io.at_most_one {
        ensure!(
            group.iter().filter(|n| args.contains_key(*n)).count() <= 1,
            "supply at most one input from {group:?}"
        );
    }
    Ok(())
}

fn interface(
    workflow: &nxrt_metadata::WorkflowSpec,
    program: Option<&ApplicationProgram>,
) -> Result<ApplicationIo> {
    match program {
        Some(p) => {
            p.validate_workflow(workflow).map_err(anyhow::Error::msg)?;
            p.io()
        }
        None => ApplicationIo::workflow(workflow),
    }
    .map_err(anyhow::Error::msg)
}

fn request() -> PipelineGenerateRequest {
    PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(Vec::new())))
}

fn validate_minimum(name: &str, t: &Tensor, minimum: Option<i64>) -> Result<()> {
    if let Some(min) = minimum {
        ensure!(
            t.dtype == DataType::Int64
                && t.shape.is_empty()
                && t.to_vec_i64().first().is_some_and(|v| v >= &min),
            "{name:?} requires an int64 scalar >= {min}"
        );
    }
    Ok(())
}

fn tensor_request(io: &ApplicationIo, mut args: Inputs) -> Result<PipelineGenerateRequest> {
    let mut q = request();
    for (name, input) in &io.inputs {
        let Input::Tensor {
            required, minimum, ..
        } = input
        else {
            bail!("expected workflow tensor {name}")
        };
        let Some(arg) = args.remove(name) else {
            ensure!(!required, "missing required application input {name:?}");
            continue;
        };
        let Argument::Tensor(t) = arg else {
            bail!("expected tensor for {name:?}")
        };
        validate_minimum(name, &t, *minimum)?;
        q = q.with_input(
            name,
            crate::pipeline::native_tensor_to_value("application", name, t)?,
        );
    }
    Ok(q)
}

fn run_tensors(engine: &mut Engine, io: &ApplicationIo, args: Inputs) -> Result<Fields> {
    engine
        .run_pipeline(tensor_request(io, args)?)?
        .into_iter()
        .map(|(name, value)| {
            let shape = value
                .shape()
                .iter()
                .map(|&n| usize::try_from(n))
                .collect::<Result<Vec<_>, _>>()?;
            Ok((
                name,
                Tensor::from_raw(value.dtype(), shape, value.as_raw_bytes()?)?,
            ))
        })
        .collect()
}

struct BoundInputs<'a>(BTreeMap<Usage, (&'a str, &'a Binding, Option<&'a Argument>)>);
impl<'a> BoundInputs<'a> {
    fn new(p: &'a ApplicationProgram, args: &'a Inputs) -> Result<Self> {
        let mut bound = BTreeMap::new();
        for (name, b) in &p.inputs {
            let arg = args.get(name);
            let valid = match (b, arg) {
                (Binding::Fields, Some(Argument::Fields(_))) => true,
                (Binding::Fields, None) => bail!("missing required input {name:?}"),
                (_, None) => true,
                (Binding::ExternalFeatures, Some(Argument::Fields(_)))
                | (Binding::RandomSamples | Binding::FirstTimestamp, Some(Argument::Tensor(_)))
                | (
                    Binding::Iterations { .. } | Binding::Replicas { .. } | Binding::Seed { .. },
                    Some(Argument::Count(_)),
                )
                | (Binding::FinalOnly { .. }, Some(Argument::Flag(_)))
                | (Binding::OutputSelection, Some(Argument::Names(_))) => true,
                _ => false,
            };
            ensure!(
                valid,
                "wrong type for {name:?} ({:?}), inspect ApplicationModel::io()",
                b.usage()
            );
            bound.insert(b.usage(), (name.as_str(), b, arg));
        }
        Ok(Self(bound))
    }
    fn count(&self, role: Usage) -> Result<usize> {
        let (name, b, arg) = self.0[&role];
        let n = if let Some(Argument::Count(n)) = arg {
            Some(usize::try_from(*n)?)
        } else {
            None
        };
        b.count(name, n).map_err(anyhow::Error::msg)
    }
}

struct InputBuffer {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}
impl InputBuffer {
    fn new(shape: Vec<usize>) -> Result<Self> {
        let size = shape
            .iter()
            .try_fold(4usize, |n, &d| n.checked_mul(d))
            .context("input size overflow")?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size)?;
        bytes.resize(size, 0);
        Ok(Self { shape, bytes })
    }
}

trait Iteration {
    fn prepare(&mut self, index: usize) -> Result<Vec<(&str, &mut InputBuffer)>>;
    fn consume(&mut self, index: usize, outputs: PipelineTensors) -> Result<()>;
    fn finish(self) -> Fields;
}

#[expect(
    clippy::arc_with_non_send_sync,
    reason = "Value aliases share a thread-local workflow input owner"
)]
fn iterate(engine: &mut Engine, steps: usize, mut adapter: impl Iteration) -> Result<Fields> {
    for i in 0..steps {
        let mut q = request();
        let mut owners = Vec::new();
        for (name, input) in adapter.prepare(i)? {
            let shape = input
                .shape
                .iter()
                .map(|&n| i64::try_from(n))
                .collect::<Result<Vec<_>, _>>()?;
            let owner = Arc::new(Value::from_raw_bytes(
                std::mem::take(&mut input.bytes),
                &shape,
                DataType::Float32,
            )?);
            q = q.with_input(name, Value::alias_from_shared_owner(owner.clone(), &shape)?);
            owners.push((input, owner));
        }
        let results = engine
            .run_pipeline(q)
            .with_context(|| format!("workflow iteration {}", i + 1))?;
        for (input, owner) in owners {
            if i + 1 == steps {
                break;
            }
            // Only reclaim exclusive storage. A retained output alias must
            // never observe subsequent writes to the same buffer.
            input.bytes = match Arc::try_unwrap(owner) {
                Ok(v) => v.into_raw_bytes()?,
                Err(v) => v.to_raw_bytes()?,
            };
        }
        adapter.consume(i, results)?;
    }
    Ok(adapter.finish())
}
