//! Translate a concrete ONNX graph to one primitive Drift executable.

use std::{
    cell::OnceCell,
    collections::{BTreeSet, HashMap},
    sync::{LazyLock, Mutex},
};

use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView, resources::KernelExecutionContext,
};
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
use nxrt_ir::pattern::{MatchSession, Pattern};
use nxrt_ir::{DataType, Graph, Node, NodeId, ValueId, WeightRef, as_static_shape};
use nxrt_optimizer::recognition::{capture_node, capture_value};
use nxrt_optimizer::{
    ConstantFolding, DeadNodeElimination,
    packed_matmul::PackedMatMulFusion,
    quantized_grouped::{
        PackedGroupedSwiGluFusion, QuantizedGroupedFusion, closed_packed_replacement,
    },
};

use crate::{elementwise::NarrowBinaryGeometry, scatter::TensorScatterBounds};

use super::{
    Api, Buffer, Device, Dispatch, Result,
    builder::{Binary, Builder, Executable, Scalar, Tensor, Unary, Value},
    ffi, invalid,
    rewrite::{
        closed_options, compile_pattern, dense_call, no_artifacts_or_overload, structural_options,
    },
    row_binding::{RowBinding, RowIndexCompiler},
};

mod affine_projection;
mod append;
mod flat_swiglu;
mod group;
mod half_attention;
mod prepare;
mod scatter_pairs;
pub(crate) use half_attention::{dense_float_source, dense_float_tiles};
use nxrt_optimizer::selection;
mod admission;
mod fixed;
pub(crate) use fixed::FuseIndex;
pub(crate) use fixed::FuseRotary;
use fixed::Q8KvPair;
#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
pub(in crate::drift) use fixed::check_replay;
pub(super) use fixed::streams as stream_calls;
pub(crate) use fixed::{FuseDense, FuseRounded};
pub(crate) use fixed::{FuseElementsPair, FuseTensorPair};
pub(crate) use fixed::{
    FuseJoint, FuseMixed, FusePacked, FuseProjectionPair, FuseQ8Gate, FuseQ8Pair, FuseRouter,
    FuseSplit,
};
pub(crate) use fixed::{FuseNgram, FuseStreamRms};
pub(super) use fixed::{Ngram, NgramIndex, index_parameter};
pub(crate) use plan::FuseGatedRms;
mod half_causal;
mod half_layer;
mod half_layout;
mod half_projection;
mod half_rms;
mod math29;
mod overlap;
pub(crate) use math29::split::wire::FuseSplitGlu;
mod finite;
pub(crate) mod prefix;
mod row_layer;
mod selected_dot;
mod snake;
mod standalone;
mod transfer;
pub(crate) use admission::*;

pub(crate) fn graph_timer() -> Option<std::time::Instant> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ENABLED
        .get_or_init(|| std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some())
        .then(std::time::Instant::now)
}

type InputBinding = (usize, std::ops::Range<usize>);

struct GraphIndexStatus {
    checked: bool,
    expert_inputs: BTreeSet<(usize, usize, bool)>,
    tensor_scatter_inputs: Vec<(usize, TensorScatterBounds)>,
}

impl GraphIndexStatus {
    // Called after synchronous completion, before publishing checked outputs.
    fn validate(&self, status: &[u8], inputs: &[TensorView]) -> Result<()> {
        if status == 0_f32.to_ne_bytes() {
            return Ok(());
        }
        if status != 1_f32.to_ne_bytes() {
            return Err(invalid("unexpected whole graph index validation status"));
        }
        // Replay direct host operands only on rejection to recover diagnostics.
        for &(slot, groups, skip) in &self.expert_inputs {
            // Internal routes and device-only inputs retain the generic rejection.
            let Some(ids) = inputs
                .get(slot)
                .and_then(|input| nxrt_ep_api::tensor::host::to_dense_i64(input).ok())
            else {
                continue;
            };
            for (index, id) in ids.into_iter().enumerate() {
                crate::grouped_matmul::validate_route(
                    format_args!("ML Drift v5: expert bank input {slot}"),
                    index,
                    id,
                    groups,
                    skip,
                )?;
            }
        }
        for &(slot, bounds) in &self.tensor_scatter_inputs {
            bounds.validate(&inputs[slot])?;
        }
        Err(nxrt_ep_api::EpError::InvalidTensorData {
            reason: "ML Drift v5: whole graph index is outside the selected axis, rotary cache, packed row table, or expert bank, or Range limits disagree with its output shape".into(),
        })
    }
}

#[test]
fn only_completed_index_rejections_keep_the_workspace_reusable() {
    use nxrt_ep_api::EpError;
    let check = GraphIndexStatus {
        checked: true,
        expert_inputs: BTreeSet::new(),
        tensor_scatter_inputs: vec![],
    };
    assert!(check.validate(&0_f32.to_ne_bytes(), &[]).is_ok());
    assert!(matches!(
        check.validate(&1_f32.to_ne_bytes(), &[]),
        Err(EpError::InvalidTensorData { .. })
    ));
    for malformed in [f32::NAN, -1., 2.] {
        assert!(matches!(
            check.validate(&malformed.to_ne_bytes(), &[]),
            Err(EpError::KernelFailed(_))
        ));
    }
}

/// Only immutable, valid indices can narrow the binding. Runtime indices keep
/// the full-bank path, including its device-side validation behavior.
pub(super) fn static_packed_gather_window(
    graph: &Graph,
    bank: ValueId,
    limit: usize,
) -> Option<(std::ops::Range<usize>, usize)> {
    use nxrt_ir::dequantize_packed::Metadata;
    use nxrt_ir::dequantize_packed_gather::row_geometry;
    let mut geometry = None;
    let mut min = usize::MAX;
    let mut max = 0;
    for id in graph.consumers(bank) {
        let node = graph.node(id);
        let metadata = Metadata::from_node(node).ok()?;
        let (rows, elements) = row_geometry(&metadata).ok()?;
        let (block, bytes) = metadata.format().block();
        let row_bytes = elements.checked_div(block)?.checked_mul(bytes)?;
        if row_bytes == 0
            || geometry
                .replace((rows, row_bytes))
                .is_some_and(|prior| prior != (rows, row_bytes))
        {
            return None;
        }
        let indices = node.inputs().get(1).copied().flatten()?;
        if !graph.is_constant_initializer(indices) {
            return None;
        }
        let WeightRef::Inline(data) = graph.initializers().get(&indices)? else {
            return None;
        };
        if data.checked_expected_bytes() != Some(data.data.len()) {
            return None;
        }
        let indices = match data.dtype {
            DataType::Int32 => nxrt_ir::read_vec_le::<i32>(&data.data)
                .ok()?
                .into_iter()
                .map(i64::from)
                .collect(),
            DataType::Int64 => nxrt_ir::read_vec_le::<i64>(&data.data).ok()?,
            _ => return None,
        };
        let row_limit = i64::try_from(rows).ok()?;
        for index in indices {
            let row = if index < 0 {
                row_limit.checked_add(index)?
            } else {
                index
            };
            let row = usize::try_from(row).ok().filter(|&row| row < rows)?;
            min = min.min(row);
            max = max.max(row);
        }
    }
    let (rows, row_bytes) = geometry?;
    if min == usize::MAX {
        return None;
    }
    // Align the beginning to four Metal words and preserve complete rows.
    let align = 16 >> row_bytes.trailing_zeros().min(4);
    let start = min / align * align;
    let end = (max + 1).div_ceil(align).checked_mul(align)?.min(rows);
    let byte_range = start.checked_mul(row_bytes)?..end.checked_mul(row_bytes)?;
    (byte_range.len() <= limit && byte_range.len().is_multiple_of(4)).then_some((byte_range, start))
}

mod analysis;
use analysis::*;

pub(super) fn combine_index_status(
    builder: &mut Builder,
    mut flags: Vec<Value>,
    max_buffers: u32,
) -> Result<Option<Value>> {
    // One output binding is reserved for the group result.
    let group_size = max_buffers.saturating_sub(1).min(16) as usize;
    if group_size < 4 || flags.iter().any(|flag| flag.shape() != [1; 4]) {
        let mut merged = None;
        for flag in flags {
            merged = Some(match merged {
                Some(previous) => builder.binary(Binary::Max, &previous, &flag)?,
                None => flag,
            });
        }
        return Ok(merged);
    }

    while flags.len() > 1 {
        flags = flags
            .chunks(group_size)
            .map(|group| {
                if let [flag] = group {
                    return Ok(flag.clone());
                }
                let names = (0..group.len())
                    .map(|index| {
                        std::ffi::CString::new(format!("flag{index}"))
                            .expect("flag name contains no NUL")
                    })
                    .collect::<Vec<_>>();
                let inputs = names
                    .iter()
                    .map(|name| name.as_c_str())
                    .zip(group)
                    .collect::<Vec<_>>();
                let mut code =
                    String::from("MAIN_FUNCTION($0) { float failed = args.flag0.Read(0, 0, 0).x;");
                for index in 1..group.len() {
                    code.push_str(&format!(
                        "failed = max(failed, args.flag{index}.Read(0, 0, 0).x);"
                    ));
                }
                code.push_str("args.output.Write(ucl::Init<float4>(failed), 0, 0, 0); }");
                let output = Tensor::new([1; 4], Scalar::F32)?;
                // SAFETY: all flags and the result are scalars read or written by one thread.
                let mut values = unsafe {
                    builder.shader(
                        &code,
                        &inputs,
                        &[(c"output", output)],
                        Some([1; 3]),
                        Some([1; 3]),
                    )
                }?;
                Ok(values.remove(0))
            })
            .collect::<Result<Vec<_>>>()?;
    }
    Ok(flags.pop())
}

mod prefix_rewrite;
use prefix_rewrite::*;
pub(super) use prefix_rewrite::{needs_shape_folding, rewrite_packed};
// Select only after matching and before consuming any producer or view.
macro_rules! enabled {
    ($id:ident, $api:ident) => {{
        #[cfg(feature = "fusion-ablation")]
        {
            $api.ablation.propose(crate::fusion::Rules::$id)
        }
        #[cfg(not(feature = "fusion-ablation"))]
        {
            true
        }
    }};
}
macro_rules! committed {
    ($id:ident, $api:ident) => {{
        #[cfg(feature = "fusion-ablation")]
        $api.ablation.changed(crate::fusion::Rules::$id);
    }};
}
// A terminal emission can select one implementation without contracting
// the graph. Its observations are provisional until builder.compile.
macro_rules! dispatch {
    ($id:ident, $api:ident) => {{
        let accepted = enabled!($id, $api);
        if accepted {
            committed!($id, $api);
        }
        accepted
    }};
}
// Admission includes the diagnostic policy. A disabled candidate must
// leave its producers available for the next, smaller lowering.
macro_rules! admit {
    ($id:ident, $api:ident, $selection:expr, $skipped_views:expr, $root:expr, $members:expr $(, $outputs:expr)?) => {{
        let proposal = selection::Candidate::new($root, $members)$(.publish($outputs))?;
        $selection.commit(proposal, &mut $skipped_views, || dispatch!($id, $api))
    }};
}
// Compound kernels can replace an already selected region only through
// an atomic upgrade which rechecks every participant at the new anchor.
macro_rules! upgrade {
    ($id:ident, $api:ident, $selection:expr, $skipped_views:expr, $root:expr, $members:expr $(, $outputs:expr)?) => {{
        let proposal = selection::Candidate::new($root, $members)$(.publish($outputs))?;
        $selection.upgrade(proposal, &mut $skipped_views, || dispatch!($id, $api))
    }};
}

mod bindings;
mod emission;
mod plan;
#[cfg(all(test, feature = "fusion-ablation", target_os = "macos"))]
pub(in crate::drift) mod replay;
#[cfg(all(test, unix, feature = "fusion-ablation"))]
mod spatial_matrix;
#[cfg(test)]
pub(in crate::drift) fn replay_runtime<T>(
    source: Graph,
    compile: impl FnOnce(&Graph) -> Result<T>,
) -> anyhow::Result<T> {
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&source))?;
    drop(source);
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    assert!(graph.nodes().values().all(|n| n.local_opset().is_none()));
    assert!(plan::lowered(&graph, true)?.is_some());
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    let before = plan::DISCOVERIES.with(|n| n.get());
    let executable = compile(&graph)?;
    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
    assert_eq!(plan::DISCOVERIES.with(|n| n.get()), before);
    Ok(executable)
}

fn compile_graph(
    shifted_filters: &dyn Fn(usize) -> bool,
    device: &Device,
    graph: &Graph,
    chunk_limit: usize,
    aliased_outputs: &[bool],
    row_compiler: Option<&RowIndexCompiler>,
) -> Result<(
    Executable,
    GraphIndexStatus,
    Vec<InputBinding>,
    Vec<RowBinding>,
)> {
    let started = graph_timer();
    let operations = graph.nodes().len();
    graph
        .validate()
        .map_err(|errors| invalid(format!("invalid ONNX graph: {errors:?}")))?;
    let device_info = device.info()?;
    let subgroup = device_info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32) != 0;
    // A failed compilation cannot contribute hits or skipped controls to
    // a successful fallback. Stage preparation and dispatches together.
    #[cfg(feature = "fusion-ablation")]
    let stage = Api {
        ablation: device.api().ablation.staged(),
        ..device.api().clone()
    };
    #[cfg(feature = "fusion-ablation")]
    let api = &stage;
    #[cfg(not(feature = "fusion-ablation"))]
    let api = device.api();
    let prepared;
    let plan = if let Some(mut lowered) = plan::lowered(graph, subgroup)? {
        // Reconstruct target limits even when no source discovery runs.
        lowered.layout.configure_attention(&device_info);
        lowered
    } else {
        prepared = prepare::prepare(api, &device_info, subgroup, graph)?;
        plan::discover(
            prepared.as_ref(),
            &device_info,
            subgroup,
            aliased_outputs,
            #[cfg(feature = "fusion-ablation")]
            api,
        )?
    };
    let graph = plan.layout.graph;
    let mut builder = device.builder()?;
    let inputs = bindings::bind(
        &plan.layout,
        &mut builder,
        shifted_filters,
        chunk_limit,
        row_compiler,
    )?;
    let emission::Program {
        revision,
        builder,
        outputs,
        index_status,
        bindings,
        row_bindings,
        resident_initializers,
    } = emission::lower(
        plan,
        inputs,
        builder,
        &device_info,
        chunk_limit,
        #[cfg(feature = "fusion-ablation")]
        api,
    )?;
    drop(revision);
    let compile_started = graph_timer();
    #[cfg(feature = "fusion-ablation")]
    let mut builder = builder;
    #[cfg(feature = "fusion-ablation")]
    let emitted = builder.finish_plan(&outputs);
    let executable = builder.compile(&outputs)?;
    #[cfg(feature = "fusion-ablation")]
    {
        stage.ablation.compiled_partition(emitted.into_iter());
        device.api().ablation.publish(stage.ablation);
    }
    crate::region::record_compiled_region(operations, resident_initializers);
    if let Some((started, compile_started)) = started.zip(compile_started) {
        eprintln!(
            "drift-graph-compile nodes={} inputs={} outputs={} lower_ms={:.3} compile_ms={:.3}",
            graph.nodes().len(),
            bindings.len(),
            outputs.len(),
            (compile_started - started).as_secs_f64() * 1000.0,
            compile_started.elapsed().as_secs_f64() * 1000.0,
        );
    }
    Ok((executable, index_status, bindings, row_bindings))
}

fn bind_value(
    graph: &Graph,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    id: ValueId,
) -> Result<Value> {
    if let Some(value) = values.get(&id) {
        return Ok(value.clone());
    }
    let Some(WeightRef::Inline(data)) = graph
        .initializers()
        .get(&id)
        .filter(|_| graph.is_constant_initializer(id))
    else {
        let value = graph.value(id);
        let source = match (value.producer(), graph.initializers().get(&id)) {
            (Some(producer), _) => format!(
                "produced by {producer:?} ({})",
                graph.node(producer).op_type
            ),
            (None, Some(WeightRef::External { .. })) => {
                "external initializer needs a mapped input".into()
            }
            (None, Some(WeightRef::Unresolved { .. })) => "initializer has no bound payload".into(),
            (None, Some(WeightRef::Inline(_))) => {
                "initializer is an overridable graph input".into()
            }
            (None, None) if graph.inputs().contains(&id) => {
                "graph input has no Drift storage".into()
            }
            (None, None) => "no producer or initializer".into(),
        };
        return Err(invalid(format!(
            "whole-graph value {id:?} {:?} {:?} {:?} has no bound Drift value: {source}",
            value.name,
            value.dtype(),
            value.tensor_shape(),
        )));
    };
    let descriptor = tensor(graph, id)?;
    let value = if data.dtype == DataType::Bool {
        let words: Vec<_> = data.data.iter().copied().flat_map(bool_word).collect();
        builder.constant(descriptor, &words)?
    } else if has_half_word_padding(data.dtype, data.data.len())
        && data.checked_expected_bytes() == Some(data.data.len())
        && descriptor.bytes == data.data.len() + 2
    {
        let mut words = data.data.to_vec();
        words.extend([0, 0]);
        builder.constant(descriptor, &words)?
    } else {
        builder.constant(descriptor, &data.data)?
    };
    values.insert(id, value.clone());
    Ok(value)
}

fn shape_dependencies(graph: &Graph, value: ValueId) -> String {
    use std::collections::{HashSet, VecDeque};
    use std::fmt::Write;

    let mut pending = VecDeque::from([value]);
    let mut seen = HashSet::new();
    let mut detail = String::new();
    while let Some(id) = pending.pop_front() {
        if seen.len() >= 16 {
            break;
        }
        if !seen.insert(id) {
            continue;
        }
        let value = graph.value(id);
        let producer = value.producer().map(|id| graph.node(id));
        let source = match producer {
            Some(node) => {
                pending.extend(node.input_values());
                format!("{} {:?}", node.op_type, node.id())
            }
            None if graph.is_initializer(id) => "initializer".into(),
            None if graph.inputs().contains(&id) => "boundary input".into(),
            None => "unbound".into(),
        };
        let _ = write!(
            detail,
            "; {id:?} {:?} {:?} from {source}",
            value.name,
            value.tensor_shape()
        );
    }
    detail
}

pub(super) use plan::replay_standard;
mod views;
use views::*;
pub(super) use views::{constant_i64, int64_fill_value, logical_shape, tensor};
mod fusion;
pub(super) use fusion::FlatStreamRms;
use fusion::*;
mod operators;
use operators::*;

fn has_symbolic_shapes(graph: &Graph) -> bool {
    graph.values().values().any(|value| {
        value
            .tensor_shape()
            .is_some_and(|shape| shape.iter().any(|dim| !dim.is_static()))
    })
}

/// Standalone operations share the whole-graph compiler.
/// Only audited read-only calls can expand a repeated value into positional
/// inputs. State and parameter bindings retain their original restrictions.
pub(crate) fn standalone_graph_op(graph: &Graph, node: &Node) -> bool {
    let supported = match node.op_type.as_str() {
        "TensorScatter" => fixed::standalone_tensor_scatter(graph, node),
        // Products have a dedicated standalone implementation in GraphOp::resolve.
        _ if node.domain() == crate::drift::DRIFT_DOMAIN => !matches!(
            fixed::select(graph, node),
            None | Some(fixed::Kernel::Product(_))
        ),
        "Gemm" => half_projection::Projection::parse(graph, node).is_some(),
        "Attention" => half_attention::admits(graph, node),
        "RotaryEmbedding" => half_layout::packed_rotary(graph, node),
        "RMSNormalization" => half_rms::epsilon(graph, node).is_some(),
        _ => math29::standalone(graph, node),
    };
    if !supported {
        return false;
    }
    let slots = match node.inputs() {
        [slots @ .., None]
            if matches!(fixed::select(graph, node), Some(fixed::Kernel::Permuted(_))) =>
        {
            slots
        }
        slots => slots,
    };
    slots.iter().all(Option::is_some)
        && (slots
            .iter()
            .enumerate()
            .all(|(i, slot)| !slots[..i].contains(slot))
            || standalone::positional_reads(graph, node))
}

pub(crate) fn prepare_graph_op(api: Api, graph: &Graph, node: &Node) -> Result<Box<dyn Kernel>> {
    let region = standalone::isolate_call(graph, node)?;
    standalone::prepare_call(api, graph, node, region)
}

pub(crate) fn prepare(api: Api, graph: &Graph) -> Result<Box<dyn Kernel>> {
    prepare_partition(
        api,
        graph,
        crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
        None,
    )
}

pub(crate) fn prepare_partition(
    api: Api,
    graph: &Graph,
    chunk_limit: usize,
    row_compiler: Option<RowIndexCompiler>,
) -> Result<Box<dyn Kernel>> {
    if has_symbolic_shapes(graph) {
        if graph.inputs().iter().all(|&id| {
            graph
                .value(id)
                .tensor_shape()
                .is_some_and(|shape| shape.iter().all(|dim| dim.is_static()))
        }) {
            let mut concrete = graph.clone();
            infer_shapes(&mut concrete)?;
            return prepare_concrete(api, &concrete, chunk_limit, row_compiler.as_ref());
        }
        let host_alias_pairs = if api.borrow_host_buffer.is_some() {
            discover_host_alias_pairs(graph)
        } else {
            Vec::new()
        };
        return Ok(Box::new(SymbolicGraph {
            constants: Vec::new(),
            mapped_slots: if api.table().import_host_buffer.is_some() {
                mapped_weight_slots(graph)
            } else {
                Vec::new()
            },
            host_alias_pairs,
            api,
            graph: graph.clone(),
            chunk_limit,
            row_compiler,
            specializations: Mutex::new(Specializations::default()),
        }));
    }
    prepare_concrete(api, graph, chunk_limit, row_compiler.as_ref())
}

fn admits_float_operator(graph: &Graph, node: &Node, version: u64) -> bool {
    let eligible = match node.op_type.as_str() {
        "Gemm" => admits_gemm(graph, node, version),
        "BatchNormalization" => {
            version >= 7
                && node.inputs().len() == 5
                && node.inputs().iter().all(Option::is_some)
                && node
                    .attr("training_mode")
                    .is_none_or(|v| v.as_int() == Some(0))
                && node
                    .attr("spatial")
                    .is_none_or(|v| version < 9 && v.as_int() == Some(1))
                && node
                    .input_values()
                    .next()
                    .and_then(|id| graph.value(id).tensor_shape())
                    .is_some_and(|s| (2..=4).contains(&s.len()))
        }
        "MaxPool" | "AveragePool" | "LpPool" => is_window_pool(node, version),
        "Dropout" => crate::dropout::Dropout::legacy_identity(node, version),
        _ if pointwise(node, version).is_some() => true,
        _ if crate::region::Activation::piecewise_code(node, version).is_some() => {
            node.inputs().len() == if node.op_type == "PRelu" { 2 } else { 1 }
                && node.inputs().iter().all(Option::is_some)
                && node
                    .input_values()
                    .all(|id| graph.value(id).tensor_shape().is_some_and(|s| s.len() <= 4))
        }
        _ => false,
    };
    eligible
        && matches!(node.outputs(), [Some(_)])
        && node
            .input_values()
            .chain(node.outputs().iter().flatten().copied())
            .all(|id| graph.value(id).dtype() == DataType::Float32)
}

fn admits_gemm(graph: &Graph, node: &Node, version: u64) -> bool {
    let Some(options) = crate::region::GemmOptions::parse(node, version) else {
        return false;
    };
    let Some(shapes) = node
        .input_values()
        .map(|id| graph.value(id).tensor_shape())
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    options.supports_shapes(&shapes, version)
}

fn graph_dft(graph: &Graph, node: &Node) -> Option<crate::dft::Dft> {
    if node.op_type != "DFT" {
        return None;
    }
    let input = node.inputs().first().copied().flatten()?;
    if graph.value(input).dtype() != DataType::Float32 {
        return None;
    }
    let spec = crate::dft::Dft::parse(
        node,
        graph.effective_opset(node)?,
        graph.value(input).tensor_shape()?.len(),
    )?;
    node.inputs()
        .iter()
        .enumerate()
        .skip(1)
        .all(|(i, id)| id.is_none() || constant_i64_tensor(graph, node, i, 0).is_ok())
        .then_some(spec)
}

mod spatial;
use spatial::*;

mod execution;
pub(crate) use execution::SymbolicGraph;
#[cfg(all(test, target_os = "macos"))]
pub(super) use execution::import_input;
use execution::*;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_fixed_cache;
#[cfg(test)]
use tests::{group_graph, run_static_metal, run_typed_metal};
