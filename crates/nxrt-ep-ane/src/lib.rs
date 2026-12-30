//! Synchronous, host-bound Apple Neural Engine graph plugin.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[cfg(feature = "fusion-ablation")]
pub mod fusion;

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    TensorMut, TensorView, tensor::host,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Graph, Node, Shape, TensorLayout};
mod dynamic;
mod feedback;
pub use feedback::{AneFeedback, AneFeedbackState, PendingAneFeedback};
mod lower;
mod replicas;
pub use replicas::{AneProgramCache, AneReplicas, Invocation};
mod specialize;

nxrt_ep_plugin::export_ep_factories!(|| Box::<AneExecutionProvider>::default());

fn has_explicit_state_ports(kernel: &dyn Kernel) -> bool {
    let kernel = kernel.as_any();
    kernel.is::<Partition>() || kernel.is::<dynamic::Dynamic>()
}

/// Report the actual compiled kernels' state inventory. ANE programs keep
/// staging surfaces but expose model state through explicit graph ports.
///
/// # Safety
/// Output pointers must satisfy `nxrt_semantic_state.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out_api: *mut *const nxrt_ep_plugin::semantic_state::SemanticStateApi,
    error: *mut std::ffi::c_char,
    capacity: usize,
) -> i32 {
    use nxrt_ep_plugin::semantic_state::{SemanticStateApi, query_plan};
    unsafe extern "C" fn query(
        info: *const nxrt_ep_plugin::nxrt_api::OrtNodeComputeInfo,
        kind: *mut u32,
        error: *mut std::ffi::c_char,
        capacity: usize,
    ) -> i32 {
        // SAFETY: the ABI supplies live compute info from this image and
        // writable output slots. Dynamic caches hold compiled partitions,
        // immutable constants and scratch surfaces. Neither kernel retains
        // semantic state between invocations.
        unsafe {
            query_plan(info, kind, error, capacity, |plan| {
                if !plan.entries.is_empty()
                    && plan
                        .entries
                        .iter()
                        .all(|e| has_explicit_state_ports(e.kernel.as_ref()))
                {
                    Ok(())
                } else {
                    Err(
                        "ANE cannot certify an unknown kernel. Use a compiled ANE partition with explicit state ports",
                    )
                }
            })
        }
    }
    static API: SemanticStateApi = SemanticStateApi::new(query);
    unsafe { API.publish(version, out_api, error, capacity) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ProgramPolicy {
    #[default]
    Independent,
    RequireCached,
    ShareLoaded,
}

/// The host owns boundary tensors. Independent feedback instances may
/// share loaded code while keeping request bindings and surfaces private.
#[derive(Clone, Default)]
pub struct AneExecutionProvider {
    allow_fp16_compute: bool,
    normalization: specialize::Normalization,
    program_policy: ProgramPolicy,
    feedback_funding: Option<nxrt_ep_api::resources::ResourceFunding>,
}

fn error(message: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ANE: {message}"))
}

fn probe() -> Result<()> {
    engine_count().map(drop)
}

/// Physical engines reported by AppleNeuralEngine. Dispatch placement is
/// managed by macOS, so these are concurrency slots, not device ordinals.
pub fn engine_count() -> Result<std::num::NonZeroUsize> {
    let device = ane::DeviceInfo::current().map_err(|e| {
        error(format!(
            "cannot query AppleNeuralEngine.framework ({e}); check macOS private API access"
        ))
    })?;
    if !device.has_ane || device.engine_count == 0 {
        return Err(error("no Neural Engine detected; select a host EP"));
    }
    Ok(std::num::NonZeroUsize::new(device.engine_count as usize).expect("validated engine count"))
}

const HOST_ONLY: &str = "ANE graph kernels require caller-provided host tensors; use the host allocator for partition I/O";

impl ExecutionProvider for AneExecutionProvider {
    fn fixed_bundle_compiler(&self) -> Option<&dyn nxrt_ep_api::state_region::FixedBundleCompiler> {
        Some(self)
    }

    fn name(&self) -> &str {
        "ane"
    }
    // The plugin ABI describes addressability of boundary memory.
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn plugin_session_option_keys(&self) -> &'static [&'static str] {
        &[
            "allow_fp16_compute",
            "allow_fp16_group_norm",
            "stabilize_rms",
            "stabilize_short_norm",
            "stabilize_attention",
            "require_cached_model",
            "share_loaded_program",
        ]
    }
    fn initialize(&mut self, config: &EpConfig) -> Result<()> {
        let flag = |key: &str| match config.options.get(key).map(String::as_str) {
            None | Some("0") => Ok(false),
            Some("1") => Ok(true),
            Some(value) => Err(error(format!("set ep.ane.{key} to 0 or 1, got {value:?}"))),
        };
        let settings = Self {
            allow_fp16_compute: flag("allow_fp16_compute")?,
            normalization: specialize::Normalization {
                stabilize_rms: flag("stabilize_rms")?,
                row_norm: match config
                    .options
                    .get("stabilize_short_norm")
                    .map(String::as_str)
                {
                    None | Some("0") => specialize::RowNorm::Native,
                    Some("1") => specialize::RowNorm::Short,
                    Some("extended") => specialize::RowNorm::Extended,
                    Some(value) => {
                        return Err(error(format!(
                            "set ep.ane.stabilize_short_norm to 0, 1 or extended, got {value:?}"
                        )));
                    }
                },
                stabilize_attention: flag("stabilize_attention")?,
                group: specialize::GroupNorm::parse(
                    config
                        .options
                        .get("allow_fp16_group_norm")
                        .map(String::as_str),
                )?,
            },
            program_policy: match (flag("require_cached_model")?, flag("share_loaded_program")?) {
                (false, false) => ProgramPolicy::Independent,
                (true, false) => ProgramPolicy::RequireCached,
                (false, true) => ProgramPolicy::ShareLoaded,
                (true, true) => {
                    return Err(error(
                        "ep.ane.require_cached_model and ep.ane.share_loaded_program cannot both be enabled",
                    ));
                }
            },
            feedback_funding: self.feedback_funding.clone(),
        };
        if !settings.allow_fp16_compute {
            let policy = &settings.normalization;
            for (key, enabled) in [
                ("stabilize_attention", policy.stabilize_attention),
                (
                    "stabilize_short_norm",
                    policy.row_norm != specialize::RowNorm::Native,
                ),
                ("stabilize_rms", policy.stabilize_rms),
                (
                    "allow_fp16_group_norm",
                    policy.group != specialize::GroupNorm::Strict,
                ),
            ] {
                if enabled {
                    return Err(error(format!(
                        "ep.ane.{key} requires ep.ane.allow_fp16_compute=1"
                    )));
                }
            }
        }
        probe()?;
        *self = settings;
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }
    fn supports_op(
        &self,
        _: &Node,
        _: u64,
        _: &[Shape],
        _: &[DataType],
        _: &[TensorLayout],
    ) -> KernelMatch {
        KernelMatch::unsupported("ANE requires a closed static FP16 partition")
    }
    fn get_kernel(&self, node: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
        Err(error(format!(
            "{} requires graph compilation; submit a static FP16 partition",
            node.op_type
        )))
    }
    fn borrow_partition_initializers(&self, g: &Graph) -> bool {
        self.allow_fp16_compute
            && !g.outputs().is_empty()
            && g.inputs()
                .iter()
                .all(|&v| g.value(v).tensor_shape().is_some())
            && (g
                .outputs()
                .iter()
                .all(|&v| g.value(v).dtype() == DataType::Float32)
                || specialize::mixed_ports(g))
    }
    fn admits_whole_partition(
        &self,
        g: &Graph,
        weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
    ) -> bool {
        current_opset(g).is_ok_and(|g| self.partition_plan(&g, weights, false).is_ok())
            && probe().is_ok()
    }
    fn compile_claimed_partition(
        &self,
        g: &Graph,
        weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
    ) -> Result<Option<Box<dyn Kernel>>> {
        probe()?;
        let g = &*current_opset(g)?;
        if self.borrow_partition_initializers(g) && dynamic::needed(g) {
            self.partition_plan(g, weights, false)?;
            return Ok(Some(Box::new(dynamic::Dynamic::new(g, weights, self))));
        }
        let (plan, dtype) = self.partition_plan(g, weights, true)?;
        Ok(Some(Box::new(compile(
            g,
            &plan,
            dtype,
            self.program_policy,
        )?)))
    }
    fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
        Err(error(HOST_ONLY))
    }
    fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
        Err(error(HOST_ONLY))
    }
    fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
        Err(error(HOST_ONLY))
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

impl AneExecutionProvider {
    fn partition_plan(
        &self,
        g: &Graph,
        weights: &nxrt_ep_api::provider::PartitionWeights<'_>,
        materialize: bool,
    ) -> Result<(lower::Plan, DataType)> {
        let (plan, dtype) = if self.borrow_partition_initializers(g) {
            let probe;
            let graph = if dynamic::needed(g) {
                probe = dynamic::probe_shape(g)?;
                &probe
            } else {
                g
            };
            (
                self.normalization
                    .partition_plan(graph, weights, materialize)?,
                g.value(g.outputs()[0]).dtype(),
            )
        } else {
            (lower::plan(g, materialize)?, DataType::Float16)
        };
        validate_targets(&plan)?;
        Ok((plan, dtype))
    }

    /// Explicit FP16 compute with FP32 ports, BOOL masks and optional INT64
    /// feeds explicitly cast to FP32 or BOOL. Specializes a symbolic
    /// leading batch to one and validates that contract on every invocation.
    pub fn compile_fp32_with_fp16_compute(&self, g: &Graph) -> Result<Box<dyn Kernel>> {
        probe()?;
        let g = &*current_opset(g)?;
        Ok(Box::new(compile(
            g,
            &self.normalization.plan(g)?,
            DataType::Float32,
            self.program_policy,
        )?))
    }
}

/// Lowering implements only the current standard ONNX revision, so each
/// partition is converted privately before it is planned.
fn current_opset(g: &Graph) -> Result<std::borrow::Cow<'_, Graph>> {
    nxrt_ep_ops::optimize::current_opset(g, "ane")
        .map(nxrt_ep_ops::optimize::CurrentOpset::into_graph)
        .map_err(|e| error(e.to_string()))
}

fn validate_targets(plan: &lower::Plan) -> Result<()> {
    // Identity edges can collapse distinct ONNX values onto one MIL
    // tensor. Separate destination surfaces need distinct computed targets.
    let mut seen = std::collections::HashSet::new();
    for (i, &target) in plan.outputs.iter().enumerate() {
        if plan.inputs.contains_key(&target) || !seen.insert(target) {
            return Err(error(format!(
                "ANE output {i} aliases an input or another output after lowering. Bind distinct computed results or use host feedback"
            )));
        }
    }
    Ok(())
}

fn surface_dtype(dtype: DataType) -> ane::DataType {
    if dtype == DataType::Float32 {
        ane::DataType::Float32
    } else {
        ane::DataType::Float16
    }
}

fn compile_program(
    g: &Graph,
    plan: &lower::Plan,
    dtype: DataType,
    program_policy: ProgramPolicy,
) -> Result<ane::Executable> {
    let surface_dtype = surface_dtype(dtype);
    let descriptor = ane::CompilationDescriptor {
        output_types: Some(vec![surface_dtype; plan.outputs.len()]),
        require_cached_model: program_policy == ProgramPolicy::RequireCached,
        share_loaded_program: program_policy == ProgramPolicy::ShareLoaded,
        ..Default::default()
    };
    let program = plan
        .graph
        .compile(&plan.outputs, &[], Some(&descriptor))
        .map_err(|e| {
            let hint = if descriptor.require_cached_model {
                "warm this partition with ep.ane.require_cached_model=0 on the same host"
            } else {
                "verify ANE access and supported shapes"
            };
            error(format!(
                "preparing {} nodes for {} outputs failed. {e}. {hint}",
                g.num_nodes(),
                plan.outputs.len()
            ))
        })?;
    Ok(program)
}

fn compile(
    g: &Graph,
    plan: &lower::Plan,
    dtype: DataType,
    program_policy: ProgramPolicy,
) -> Result<Partition> {
    let program = compile_program(g, plan, dtype, program_policy)?;
    let feeds = partition_feeds(g, plan, dtype, &program)?
        .into_iter()
        .map(|binding| {
            let feed = Feed::new(binding.into());
            feed.surface()?;
            Ok(feed)
        })
        .collect::<Result<Vec<_>>>()?;
    let outputs: Vec<_> = plan
        .outputs
        .iter()
        .map(|&t| {
            program
                .output(t)
                .and_then(|s| Ok(s.allocate()?))
                .map_err(|e| error(format!("output IOSurface {:?}: {e}", t.shape())))
        })
        .collect::<Result<_>>()?;
    Ok(Partition {
        dtype,
        program,
        feeds,
        restore_nan: (0..g.outputs().len()).map(|o| restore_nan(g, o)).collect(),
        output_shapes: plan.output_shapes.clone(),
        outputs,
        arity: g.inputs().len(),
    })
}

fn restore_nan(g: &Graph, output: usize) -> bool {
    g.value(g.outputs()[output])
        .producer()
        .is_some_and(|node| lower::needs_nan_restore(g.node(node)))
}

fn partition_feeds(
    g: &Graph,
    plan: &lower::Plan,
    dtype: DataType,
    program: &ane::Executable,
) -> Result<Vec<FeedSpec>> {
    let mut feeds = Vec::new();
    for &tensor in program.feed_tensors() {
        let &(index, ref transform) = plan
            .inputs
            .get(&tensor)
            .ok_or_else(|| error("unbound ANE input; check partition input order"))?;
        let spec = program
            .input(tensor)
            .map_err(|e| error(format!("input {index} layout {:?}: {e}", tensor.shape())))?;
        let feed = FeedSpec {
            transform: transform.clone(),
            tensor,
            dtype: g.value(g.inputs()[index]).dtype(),
            index,
            shape: if dtype == DataType::Float32
                || g.value(g.inputs()[index]).dtype() != DataType::Float16
            {
                specialize::dims(g, g.inputs()[index])?
            } else {
                tensor.shape().to_vec()
            },
            spec: spec.clone(),
        };
        feeds.push(feed);
    }
    Ok(feeds)
}

struct FeedSpec {
    tensor: ane::Tensor,
    transform: Option<specialize::Transform>,
    dtype: DataType,
    shape: Vec<usize>,
    index: usize,
    spec: ane::TensorSpec,
}

struct Feed {
    binding: std::sync::Arc<FeedSpec>,
    // A replica borrows the primary surface until its first distinct input.
    buffer: std::cell::OnceCell<ane::TensorData>,
    // A coordinate hit is valid only for this lane's own surface.
    coordinates: Option<Box<CoordinateKey>>,
    // Only trusted session constants can skip reading the source.
    resident: Option<std::cell::Cell<bool>>,
}

fn checked_indices(bytes: &[u8], rows: usize) -> Result<&[[u8; 8]]> {
    let (lanes, tail) = bytes.as_chunks::<8>();
    if !tail.is_empty() {
        return Err(error("expected complete INT64 indices"));
    }
    let bound = rows as i64;
    if let Some(bad) = lanes
        .iter()
        .map(|&lane| i64::from_ne_bytes(lane))
        .find(|v| !(-bound..bound).contains(v))
    {
        return Err(EpError::InvalidTensorData {
            reason: format!("ANE: Gather index {bad} outside [-{rows}, {rows})"),
        });
    }
    Ok(lanes)
}

fn select_row(row: &[[u8; 8]], last: bool, target: Option<i64>) -> usize {
    let score = |lane| {
        let id = i64::from_ne_bytes(lane);
        target.map_or(id, |t| i64::from(id == t))
    };
    let mut best = 0;
    for j in 1..row.len() {
        let v = score(row[j]);
        let prior = score(row[best]);
        if v > prior || (last && v == prior) {
            best = j;
        }
    }
    best
}

// Keep signed row indices exact, including beyond the ANE Gather limit.
// The full table stays in its original mapping. Only selected FP16 rows are widened.
fn copy_embedding_rows(
    dtype: DataType,
    indices: &[u8],
    table: &[u8],
    [rows, width]: [usize; 2],
    dst: &mut [f32],
) -> Result<()> {
    let ids = checked_indices(indices, rows)?;
    if width == 0
        || ids.len().checked_mul(width) != Some(dst.len())
        || !matches!(
            dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        )
        || nxrt_ir::checked_expected_bytes(dtype, &[rows, width]) != Some(table.len())
    {
        return Err(error("embedding table or surface has the wrong size"));
    }
    for (row, &index) in dst.chunks_exact_mut(width).zip(ids) {
        let start = i64::from_ne_bytes(index).rem_euclid(rows as i64) as usize * width;
        if dtype == DataType::Float32 {
            bytemuck::cast_slice_mut::<f32, u8>(row)
                .copy_from_slice(&table[start * 4..(start + width) * 4]);
        } else {
            let values = table.as_chunks::<2>().0;
            for (x, &lane) in row.iter_mut().zip(&values[start..start + width]) {
                *x = if dtype == DataType::BFloat16 {
                    half::bf16::from_ne_bytes(lane).to_f32()
                } else {
                    half::f16::from_ne_bytes(lane).to_f32()
                };
            }
        }
    }
    Ok(())
}

// Map compact surfaces directly. Only padded layouts require a staging row bank.
fn write_features(
    buf: &ane::TensorData,
    fill: impl FnOnce(&mut [f32]) -> Result<()>,
) -> Result<()> {
    if !buf.spec().is_contiguous() {
        let mut tmp = vec![0.; buf.spec().element_count()];
        fill(&mut tmp)?;
        return buf.write(&tmp).map_err(error);
    }
    fill(&mut buf.as_f32_slice_mut().map_err(error)?)
}

// TensorSpec left-pads shapes to four axes and reports byte strides.
// Keep conversion and non-element-aligned layouts on the byte path.
fn surface_strides(buf: &ane::TensorData, dtype: DataType) -> Option<[i64; 4]> {
    if !matches!(dtype, DataType::Float16 | DataType::Float32)
        || surface_dtype(dtype) != buf.data_type()
    {
        return None;
    }
    let width = dtype.byte_size();
    let mut strides = [0; 4];
    for (dst, &step) in strides
        .iter_mut()
        .zip(&buf.spec().strides()[4 - buf.shape().len()..])
    {
        if !step.is_multiple_of(width) {
            return None;
        }
        *dst = i64::try_from(step / width).ok()?;
    }
    Some(strides)
}

fn try_write_strided(v: &TensorView, buf: &ane::TensorData) -> Result<bool> {
    let Some(strides) = surface_strides(buf, v.dtype) else {
        return Ok(false);
    };
    let lock = ane::SurfaceLock::new(buf.surface(), true).map_err(error)?;
    let mut dst = TensorMut::new(
        nxrt_ep_api::DevicePtrMut(lock.base_address().cast()),
        v.dtype,
        buf.shape(),
        &strides[..buf.shape().len()],
        DeviceId::cpu(),
    );
    // SAFETY: the live Host feed supplies initialized elements. The exclusive
    // surface lease covers the validated TensorSpec until copying finishes.
    unsafe { nxrt_ep_api::tensor::host_reshape::copy_shape_only("ANE feed", v, &mut dst) }?;
    lock.unlock().map_err(error)?;
    Ok(true)
}

impl FeedSpec {
    fn validate(&self, present: bool, dtype: DataType, shape: &[usize]) -> Result<()> {
        if !present || dtype != self.dtype || shape != self.shape {
            return Err(error(format!(
                "expected {:?} input {} {:?}, got {:?} {:?} (present={present}); bind the compiled dimensions",
                self.dtype, self.index, self.shape, dtype, shape
            )));
        }
        Ok(())
    }

    fn auxiliary(&self) -> Option<usize> {
        match &self.transform {
            Some(specialize::Transform::Fourier(f)) => f.subtract,
            Some(specialize::Transform::Embedding { table, .. }) => Some(*table),
            _ => None,
        }
    }

    fn write(&self, v: &TensorView, buf: &ane::TensorData, rhs: Option<&TensorView>) -> Result<()> {
        if self.transform.is_none() && !v.is_contiguous() && try_write_strided(v, buf)? {
            return Ok(());
        }
        self.write_dense(&host::dense_bytes(v)?, buf, rhs)
    }

    fn write_dense(
        &self,
        bytes: &[u8],
        buf: &ane::TensorData,
        rhs: Option<&TensorView>,
    ) -> Result<()> {
        let i = self.index;
        if let Some(specialize::Transform::IntegerRatio(divisor)) = self.transform {
            let (lanes, tail) = bytes.as_chunks::<8>();
            if self.dtype != DataType::Int64 || !tail.is_empty() || lanes.len() != 1 {
                return Err(error("expected a scalar INT64 coordinate"));
            }
            return buf
                .write_f32_from(lanes, |&lane| i64::from_ne_bytes(lane) as f32 / divisor)
                .map_err(error);
        }
        if let Some(specialize::Transform::Truncate) = self.transform {
            let (lanes, tail) = bytes.as_chunks::<4>();
            if self.dtype != DataType::Float32 || !tail.is_empty() {
                return Err(error("expected FP32 input for INT64 cast"));
            }
            return buf
                .write_f32_from(lanes, |&lane| {
                    specialize::truncate(f32::from_ne_bytes(lane))
                })
                .map_err(error);
        }
        if let Some(specialize::Transform::PrefixRows(rows, level)) = &self.transform {
            return rows.write(*level, bytes, buf);
        }
        if let Some(specialize::Transform::Coordinates(bank)) = &self.transform {
            return write_features(buf, |dst| bank.write(bytes, dst));
        }
        if let Some(specialize::Transform::Offsets(offset)) = &self.transform {
            return offset.write(bytes, buf);
        }
        if let Some(specialize::Transform::Mask(mask)) = &self.transform {
            if self.dtype != mask.dtype() {
                return Err(error("invalid mask binding"));
            }
            return write_features(buf, |dst| mask.write(bytes, dst));
        }
        if let Some(specialize::Transform::RowSelector { last, target }) = self.transform {
            let [batch, seq] = self.shape[..] else {
                return Err(error("expected matrix row selector"));
            };
            let (ids, tail) = bytes.as_chunks::<8>();
            if self.dtype != DataType::Int64 || !tail.is_empty() || ids.len() != batch * seq {
                return Err(error("expected dense INT64 row selector"));
            }
            let mut indices = Vec::with_capacity(batch);
            for (b, row) in ids.chunks_exact(seq).enumerate() {
                let best = select_row(row, last, target);
                indices.push((b * seq + best) as u16);
            }
            return buf.write_u16_from(&indices, |&v| v).map_err(error);
        }
        if let Some(specialize::Transform::Embedding {
            dtype, rows, width, ..
        }) = self.transform
        {
            let table = rhs.ok_or_else(|| error("missing embedding table"))?;
            if table.dtype != dtype || table.shape != [rows, width] || !table.is_contiguous() {
                return Err(error(
                    "expected a dense embedding matrix matching the compiled type and dimensions",
                ));
            }
            let data = host::dense_bytes(table)?;
            return write_features(buf, |dst| {
                copy_embedding_rows(dtype, bytes, data.as_ref(), [rows, width], dst)
            });
        }
        if let Some(specialize::Transform::Indices(rows)) = self.transform {
            if self.dtype != DataType::Int64 {
                return Err(error("expected INT64 Gather input"));
            }
            let lanes = checked_indices(bytes, rows)?;
            let bound = rows as i64;
            return buf
                .write_u16_from(lanes, |&lane| {
                    let index = i64::from_ne_bytes(lane);
                    (if index < 0 { index + bound } else { index }) as u16
                })
                .map_err(error);
        }
        if self.transform.is_none() {
            match self.dtype {
                DataType::Bool => {
                    return buf
                        .write_f32_from(bytes, |&b| f32::from(b != 0))
                        .map_err(error);
                }
                DataType::Int64 => {
                    let (lanes, tail) = bytes.as_chunks::<8>();
                    if !tail.is_empty() {
                        return Err(error("incomplete INT64 input"));
                    }
                    return buf
                        .write_f32_from(lanes, |&lane| i64::from_ne_bytes(lane) as f32)
                        .map_err(error);
                }
                _ => {}
            }
        }
        if let Some(specialize::Transform::Fourier(transform)) = &self.transform {
            let invalid = || error(format!("input {i} requires one Fourier coordinate per row"));
            let rows = self.tensor.shape()[0];
            let width = self.tensor.shape()[1];
            let rhs = rhs
                .map(|r| {
                    self.validate(!r.is_absent(), r.dtype, r.shape)?;
                    host::dense_bytes(r)
                })
                .transpose()?;
            let stride = self.dtype.byte_size();
            if transform.subtract.is_some() != rhs.is_some()
                || stride == 0
                || bytes.len() != (rows - transform.fixed_features.len() / width) * stride
                || rhs.as_ref().is_some_and(|r| r.len() != bytes.len())
            {
                return Err(invalid());
            }
            let fill = |dst: &mut [f32]| -> Result<()> {
                let (dst, fixed) = dst.split_at_mut(dst.len() - transform.fixed_features.len());
                fixed.copy_from_slice(&transform.fixed_features);
                for (row, (lane, out)) in bytes
                    .chunks_exact(stride)
                    .zip(dst.chunks_exact_mut(width))
                    .enumerate()
                {
                    let mut x = match self.dtype {
                        DataType::Int64 => {
                            i64::from_ne_bytes(lane.try_into().map_err(|_| invalid())?) as f32
                        }
                        DataType::Float32 => {
                            f32::from_ne_bytes(lane.try_into().map_err(|_| invalid())?)
                        }
                        DataType::Bool => f32::from(lane[0] != 0),
                        _ => return Err(invalid()),
                    };
                    if let Some(rhs) = &rhs {
                        x -= f32::from_ne_bytes(
                            rhs[row * stride..(row + 1) * stride]
                                .try_into()
                                .map_err(|_| invalid())?,
                        );
                    }
                    transform.write(x, out);
                }
                Ok(())
            };
            return write_features(buf, fill);
        } else {
            buf.write_bytes(bytes)
                .map_err(|e| error(format!("writing input {i} to IOSurface: {e}")))?;
        }
        Ok(())
    }
}

// Keep the last compact input, never a second copy of the expanded table.
// Do not use pointer identity: callers can update a tensor in place.
#[derive(Default)]
struct CoordinateKey(std::cell::Cell<Vec<u8>>);

impl CoordinateKey {
    fn stage(&self, bytes: &[u8], write: impl FnOnce() -> Result<()>) -> Result<()> {
        let mut last = self.0.take();
        if last.is_empty() || last != bytes {
            // Taking the key before writing also invalidates a partially written surface.
            write()?;
            if bytes.len() > 256 * 1024 {
                return Ok(());
            }
            last.clear();
            last.extend_from_slice(bytes);
        }
        self.0.set(last);
        Ok(())
    }
}

impl Feed {
    fn new(binding: std::sync::Arc<FeedSpec>) -> Self {
        Self {
            coordinates: matches!(
                binding.transform,
                Some(specialize::Transform::Coordinates(_))
            )
            .then(Box::default),
            binding,
            buffer: Default::default(),
            resident: None,
        }
    }

    fn surface(&self) -> Result<&ane::TensorData> {
        if let Some(surface) = self.buffer.get() {
            return Ok(surface);
        }
        let surface = self.binding.spec.allocate().map_err(|e| {
            error(format!(
                "input {} IOSurface {:?}: {e}",
                self.binding.index,
                self.binding.tensor.shape()
            ))
        })?;
        Ok(self.buffer.get_or_init(|| surface))
    }
}

struct Partition {
    dtype: DataType,
    program: ane::Executable,
    feeds: Vec<Feed>,
    outputs: Vec<ane::TensorData>,
    output_shapes: Vec<Vec<usize>>,
    restore_nan: Vec<bool>,
    arity: usize,
}
impl Kernel for Partition {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[nxrt_ep_api::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if inputs.len() != self.arity {
            return Err(error(format!(
                "expected {} ANE input slots, received {}",
                self.arity,
                inputs.len()
            )));
        }
        for feed in &self.feeds {
            let v = &inputs[feed.binding.index];
            feed.binding.validate(v.present, v.dtype, v.shape)?;
            if let Some(i) = feed.binding.auxiliary() {
                let r = &inputs[i];
                if let Some(specialize::Transform::Embedding {
                    dtype, rows, width, ..
                }) = feed.binding.transform
                {
                    if !r.present || r.dtype != dtype || r.shape != [rows, width] {
                        return Err(error("invalid embedding table"));
                    }
                } else {
                    feed.binding.validate(r.present, r.dtype, r.shape)?;
                }
            }
        }
        Ok(Some(self.output_shapes.clone()))
    }

    fn set_constant_inputs(&mut self, flags: &[bool]) {
        for feed in &mut self.feeds {
            feed.resident = flags
                .get(feed.binding.index)
                .copied()
                .unwrap_or(false)
                .then(std::cell::Cell::default)
                .filter(|_| feed.binding.auxiliary().is_none());
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.stage(inputs, outputs, None)?.run()?;
        self.read(outputs)
    }
}
struct Dispatch<'a> {
    program: &'a ane::Executable,
    feeds: Vec<&'a ane::TensorData>,
    outputs: &'a [ane::TensorData],
}
impl Dispatch<'_> {
    fn submit(&self) -> Result<ane::Submission> {
        let bindings: Vec<_> = self.outputs.iter().collect();
        self.program
            .run_async(&self.feeds, Some(&bindings), None)
            .map_err(|e| error(format!("submitting ANE partition: {e}")))
    }
    fn run(&self) -> Result<()> {
        let bindings: Vec<_> = self.outputs.iter().collect();
        self.program
            .run(&self.feeds, Some(&bindings), None)
            .map_err(|e| error(format!("executing partition: {e}")))?;
        Ok(())
    }
}
// The primary lane has already validated and staged these host views.
// Exact strides also allow a secondary lane to skip a repeated dense gather.
fn same_host_view(a: &TensorView, b: &TensorView) -> bool {
    a.device.is_host_accessible()
        && a.device == b.device
        && a.data.0 == b.data.0
        && a.byte_offset == b.byte_offset
        && a.dtype == b.dtype
        && a.shape == b.shape
        && a.strides == b.strides
}

impl Partition {
    fn stage<'a>(
        &'a self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        shared: Option<(&[TensorView], &'a [Feed])>,
    ) -> Result<Dispatch<'a>> {
        if inputs.len() != self.arity || outputs.len() != self.outputs.len() {
            return Err(error(format!(
                "expected {} inputs and {} outputs, got {} and {}",
                self.arity,
                self.outputs.len(),
                inputs.len(),
                outputs.len()
            )));
        }
        for (out, shape) in outputs.iter().zip(&self.output_shapes) {
            validate_output(out, self.dtype, shape)?;
        }
        let mut feeds = Vec::with_capacity(self.feeds.len());
        for (slot, feed) in self.feeds.iter().enumerate() {
            let i = feed.binding.index;
            let v = &inputs[i];
            feed.binding.validate(!v.is_absent(), v.dtype, v.shape)?;
            // A transformed feed may also depend on a subtrahend or table.
            // Share only within this wave, and only when both sources match.
            let auxiliary = feed.binding.auxiliary();
            if let Some((views, first)) = shared
                && same_host_view(v, &views[i])
                && auxiliary.is_none_or(|j| same_host_view(&inputs[j], &views[j]))
                // Replicas share one executable and its feed order.
                && let Some(src) = first.get(slot)
                && std::sync::Arc::ptr_eq(&src.binding, &feed.binding)
                && let Some(surface) = src.buffer.get()
            {
                v.validate()?;
                feeds.push(surface);
                continue;
            }
            let buf = feed.surface()?;
            feeds.push(buf);
            if feed.resident.as_ref().is_some_and(std::cell::Cell::get) {
                continue;
            }
            if let Some(key) = &feed.coordinates {
                let bytes = host::dense_bytes(v)?;
                key.stage(&bytes, || feed.binding.write_dense(&bytes, buf, None))?;
            } else {
                feed.binding.write(v, buf, auxiliary.map(|j| &inputs[j]))?;
            }
            if let Some(loaded) = &feed.resident {
                loaded.set(true);
            }
        }
        Ok(Dispatch {
            program: &self.program,
            feeds,
            outputs: &self.outputs,
        })
    }
    fn read(&self, outputs: &mut [TensorMut]) -> Result<()> {
        for ((out, buffer), restore) in outputs.iter_mut().zip(&self.outputs).zip(&self.restore_nan)
        {
            read_surface(out, buffer, *restore)?;
        }
        Ok(())
    }
}
fn validate_output(out: &TensorMut, dtype: DataType, shape: &[usize]) -> Result<()> {
    if out.is_absent() || out.dtype != dtype || out.shape != shape {
        return Err(error(format!(
            "expected {:?} output {:?}, got {:?} {:?}",
            dtype, shape, out.dtype, out.shape
        )));
    }
    host::validate_host_output("ANE", out)?;
    Ok(())
}

fn read_surface(out: &mut TensorMut, buffer: &ane::TensorData, restore: bool) -> Result<()> {
    let restore = restore && out.dtype == DataType::Float16;
    // All dispatch paths preflight every destination with validate_output.
    // A dense Host destination can receive even a padded surface directly.
    if out.is_contiguous() {
        host::validate_host_output("ANE", out)?;
        let len = out
            .checked_byte_size()
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or_else(|| {
                error(format!(
                    "output {:?} {:?} exceeds Host address limits, reduce the shape",
                    out.dtype, out.shape
                ))
            })?;
        // SAFETY: the validated, nonempty Host view exclusively owns this
        // dense range from its logical origin. Output memory can be uninitialized.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.data_ptr_mut(), len) };
        let bytes = buffer
            .read_bytes_into(dst)
            .map_err(|e| error(format!("reading output IOSurface: {e}")))?;
        if restore {
            restore_probabilities(bytes);
        }
        return Ok(());
    }
    if !restore && let Some(strides) = surface_strides(buffer, out.dtype) {
        let lock = ane::SurfaceLock::new(buffer.surface(), false).map_err(error)?;
        let src = TensorView::new(
            nxrt_ep_api::DevicePtr(lock.base_address().cast()),
            out.dtype,
            buffer.shape(),
            &strides[..buffer.shape().len()],
            DeviceId::cpu(),
        );
        // SAFETY: the read lease protects the completed surface's logical
        // elements. The preflighted Host destination is exclusively writable.
        unsafe { nxrt_ep_api::tensor::host_reshape::copy_shape_only("ANE readback", &src, out) }?;
        return lock.unlock().map_err(error);
    }
    let mut bytes = buffer
        .read_bytes()
        .map_err(|e| error(format!("reading output IOSurface: {e}")))?;
    if restore {
        restore_probabilities(&mut bytes);
    }
    host::write_dense_bytes(out, &bytes)?;
    Ok(())
}

fn restore_probabilities(bytes: &mut [u8]) {
    // Only the FP16 tree lowering reserves a negative probability.
    for lane in bytes.as_chunks_mut::<2>().0 {
        if *lane == half::f16::NEG_ONE.to_ne_bytes() {
            *lane = half::f16::NAN.to_ne_bytes();
        }
    }
}

pub mod prefill;

#[cfg(test)]
mod readback_tests;
