use nxrt_ep_api::{
    EpError, Result,
    registry::{KernelSpec, select_typed_node},
};
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
#[cfg(target_os = "linux")]
use nxrt_ir::Dim;
use nxrt_ir::{
    DataType, Graph, Node, TensorLayout, ValueId,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::{BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};
use std::{
    collections::{BTreeMap, HashSet},
    sync::LazyLock,
};
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};

#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, mask_conversion_grid, overlaps, ptr_arg};
use crate::{
    attention::{self, MaskBinding},
    closed::{DOMAIN, Profile},
};

const OP: &str = "AttentionF16Cache";
const MASKED_OP: &str = "MaskedFlashF16Cache";
const SHARED_FLASH: &str = "SharedMaskFlashF16Cache";
const MASK_CONVERSION: &str = "FlashMaskConversion";

const SOURCE_PATTERN: &str = r"
    (q, k, v, pk, pv) => {
        kh = Cast(k)
        vh = Cast(v)
        kf = Cast(kh)
        vf = Cast(vh)
        pkf = Cast(pk)
        pvf = Cast(pv)
        y, nkf, nvf = Attention(q, kf, vf, None, pkf, pvf)
        nk = Cast(nkf)
        nv = Cast(nvf)
        return y, nk, nv
    }";

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(SOURCE_PATTERN).expect("AMD FP16 cache Attention pattern must compile")
});
static MASKED_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        &SOURCE_PATTERN
            .replace("(q, k, v, pk, pv)", "(q, k, v, raw, axes, pk, pv)")
            .replace(
                "kh = Cast(k)",
                "converted = Cast(raw)\n        mask = Unsqueeze(converted, axes)\n        kh = Cast(k)",
            )
            .replace("vf, None,", "vf, mask,"),
    )
    .expect("AMD masked FP16 cache Attention pattern must compile")
});
static SHARED_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        &SOURCE_PATTERN
            .replace("(q, k, v, pk, pv)", "(q, k, v, mask, pk, pv)")
            .replace("vf, None,", "vf, mask,"),
    )
    .expect("AMD shared-mask Flash pattern must compile")
});

#[derive(Clone, Copy, PartialEq, Eq)]
struct Slots {
    inputs: [Option<ValueId>; 6],
    outputs: [ValueId; 3],
}

// All three forms use the ONNX Attention slot order, including a hole at
// input 3 for the unmasked form. Only the fixed cache precision and mask
// representation differ from the source graph.
struct CacheCall {
    slots: Slots,
    spec: attention::Spec,
    binding: Option<MaskBinding>,
}

impl nxrt_ir::operator::Operator<'_> for CacheCall {
    fn decode(graph: &Graph, node: &Node) -> Option<Self> {
        if !matches(node)
            || graph.effective_opset(node) != Some(1)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || node.version.is_some_and(|v| v != 1)
        {
            return None;
        }
        let [Some(q), Some(k), Some(v), mask, Some(pk), Some(pv)] = node.inputs() else {
            return None;
        };
        let [Some(y), Some(nk), Some(nv)] = node.outputs() else {
            return None;
        };
        let binding = mask_binding(node);
        let slots = Slots {
            inputs: [Some(*q), Some(*k), Some(*v), *mask, Some(*pk), Some(*pv)],
            outputs: [*y, *nk, *nv],
        };
        if mask.is_some() != binding.is_some()
            || y == nk
            || y == nv
            || nk == nv
            || slots
                .inputs
                .iter()
                .flatten()
                .any(|id| slots.outputs.contains(id))
        {
            return None;
        }
        Some(Self {
            slots,
            spec: attention::Spec::cache_spec(node).ok()?,
            binding,
        })
    }
}

impl CacheCall {
    fn into_node(self, attention: &Node) -> Node {
        let mut node = Node::new(
            attention.id(),
            match self.binding {
                Some(MaskBinding::Raw) => MASKED_OP,
                Some(MaskBinding::Converted) => SHARED_FLASH,
                None => OP,
            },
            self.slots.inputs.to_vec(),
            self.slots.outputs.to_vec(),
        );
        node.name = attention.name.clone();
        node.set_domain(DOMAIN);
        node.version = Some(1);
        self.spec.write_cache_attributes(&mut node);
        node
    }
}

struct DenseCache;
impl KernelSpec for DenseCache {
    type Op<'g> = CacheCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, call: &CacheCall, graph: &Graph) -> bool {
        check_slots(graph, call.slots, &call.spec, call.binding).is_ok()
    }
}

nxrt_ir::define_operator!(MaskCall, DOMAIN, MASK_CONVERSION,1,
    inputs [raw],optional [],outputs [mask],optional [],attributes []);

struct DenseMask;
impl KernelSpec for DenseMask {
    type Op<'g> = MaskCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, call: &MaskCall, graph: &Graph) -> bool {
        let a = graph.value(call.raw);
        let b = graph.value(call.mask);
        a.dtype() == DataType::Int64
            && b.dtype() == DataType::Bool
            && matches!(a.shape(),[batch,total] if b.shape()==[*batch,1.into(),1.into(),*total])
    }
}

fn live(graph: &Graph, node: &Node, opset: u64) -> bool {
    opset == 1
        && graph.opset_import(DOMAIN) == Some(1)
        && graph
            .try_node(node.id())
            .is_some_and(|current| std::ptr::eq(current, node))
}

fn unsupported(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU {OP}: {reason}"))
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && matches!(node.op_type.as_str(), OP | MASKED_OP | SHARED_FLASH)
}

// Aggregate graph recording owns a shared conversion and its readers.
// Only per-region recording has an exclusive raw-mask kernel.
fn supports(profile: Profile, binding: Option<MaskBinding>) -> bool {
    matches!(
        (profile, binding),
        (Profile::HipRtc, None)
            | (Profile::Masked, Some(_))
            | (Profile::Aggregate, Some(MaskBinding::Converted))
    )
}

/// Check the physical mode before decoding a private call. The conversion
/// and every BOOL reader have the same profile requirements.
pub(crate) fn eligible(profile: Profile, node: &Node) -> bool {
    if is_mask_conversion(node) {
        supports(profile, Some(MaskBinding::Converted))
    } else {
        matches(node) && supports(profile, mask_binding(node))
    }
}

pub(crate) fn mask_binding(node: &Node) -> Option<MaskBinding> {
    if node.domain() != DOMAIN {
        return None;
    }
    match node.op_type.as_str() {
        MASKED_OP => Some(MaskBinding::Raw),
        SHARED_FLASH => Some(MaskBinding::Converted),
        _ => None,
    }
}

fn check_slots(
    graph: &Graph,
    slots: Slots,
    spec: &attention::Spec,
    binding: Option<MaskBinding>,
) -> Result<()> {
    let shapes = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).shape().to_vec())
            .unwrap_or_default()
    });
    let dtypes = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).dtype())
            .unwrap_or(DataType::Undefined)
    });
    let layouts = slots.inputs.map(|id| {
        id.map(|id| graph.value(id).layout.clone())
            .unwrap_or_default()
    });
    spec.supports_storage(&shapes, &dtypes, &layouts, attention::Cache::Float16)?;
    if let Some(binding) = binding {
        if dtypes[3] != binding.dtype() || !dense(&shapes[3], &layouts[3]) {
            return Err(unsupported(
                "bind the admitted dense raw or converted mask for masked Flash",
            ));
        }
        spec.supports_flash_mask(&shapes, binding)?;
    }
    spec.supports_known_outputs(&shapes, slots.outputs.map(|id| graph.value(id).shape()))?;
    for (id, (dtype, rank)) in slots.outputs.into_iter().zip([
        (DataType::Float32, 3),
        (DataType::Float16, 4),
        (DataType::Float16, 4),
    ]) {
        let out = graph.value(id);
        if out.dtype() != dtype || out.shape().len() != rank || !dense(out.shape(), &out.layout) {
            return Err(unsupported(format!(
                "bind dense {dtype:?} rank-{rank} output, got {:?} {:?} {:?}",
                out.dtype(),
                out.shape(),
                out.layout
            )));
        }
    }
    Ok(())
}

fn mask_source(
    graph: &Graph,
    raw: ValueId,
    axes: ValueId,
    converted: ValueId,
    mask: ValueId,
) -> bool {
    let raw = graph.value(raw);
    let converted = graph.value(converted);
    let mask = graph.value(mask);
    let Some(cast) = converted.producer().map(|id| graph.node(id)) else {
        return false;
    };
    let Some(view) = mask.producer().map(|id| graph.node(id)) else {
        return false;
    };
    let [batch, total] = raw.shape() else {
        return false;
    };
    let Some(nxrt_ir::WeightRef::Inline(axes)) = graph
        .initializer(axes)
        .filter(|_| graph.is_constant_initializer(axes))
    else {
        return false;
    };
    const AXES: [u8; 16] = [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
    raw.dtype() == DataType::Int64
        && converted.dtype() == DataType::Bool
        && mask.dtype() == DataType::Bool
        && converted.shape() == raw.shape()
        && mask.shape() == [*batch, 1.into(), 1.into(), *total]
        && axes.dtype == DataType::Int64
        && axes.dims == [2]
        && axes.data.as_ref() == AXES
        && [raw, converted, mask]
            .iter()
            .all(|v| dense(v.shape(), &v.layout))
        && graph.effective_opset(cast) == Some(29)
        && graph.effective_opset(view) == Some(29)
        && cast.attributes.len() == 1
        && cast.attr("to").and_then(nxrt_ir::Attribute::as_int)
            == Some(i64::from(DataType::Bool.to_onnx()))
        && view.attributes.is_empty()
}

fn dense(shape: &[nxrt_ir::Dim], layout: &TensorLayout) -> bool {
    nxrt_ir::LayoutConstraint::Contiguous.accepts(layout, shape)
}

fn plain_cast(graph: &Graph, from: ValueId, to: ValueId, src: DataType, dst: DataType) -> bool {
    let input = graph.value(from);
    let output = graph.value(to);
    let Some(node) = output.producer().map(|id| graph.node(id)) else {
        return false;
    };
    input.dtype() == src
        && output.dtype() == dst
        && input.shape().len() == output.shape().len()
        // Cast preserves extents even if the ORT callback uses different
        // symbolic names for its private input and public output.
        && input.shape().iter().zip(output.shape()).all(|(a, b)| {
            a.as_static().zip(b.as_static()).is_none_or(|(a, b)| a == b)
        })
        && dense(input.shape(), &input.layout)
        && dense(output.shape(), &output.layout)
        && crate::closed::cast_target(node,graph.effective_opset(node).unwrap_or(0))==Some(dst)
}

pub(crate) struct Fuse;
pub(crate) struct MaskedFuse(pub(crate) Profile);

impl OptimizationPass for MaskedFuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-graph-masked-f16-cache-attention"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        let session = MatchSession::new(graph)?;
        let mut planner = crate::closed::Planner::new(graph);
        let mut proposals = Vec::new();
        if supports(self.0, Some(MaskBinding::Raw)) {
            proposals = select(graph, &session, Some(MaskBinding::Raw), &mut planner)?;
        }
        if supports(self.0, Some(MaskBinding::Converted)) {
            proposals.extend(shared_replacements(graph, &session, &mut planner)?);
        }
        Ok(proposals)
    }
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-f16-cache-attention"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict adapter validates the complete source region before binding.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        select(
            graph,
            &MatchSession::new(graph)?,
            None,
            &mut crate::closed::Planner::new(graph),
        )
    }
}

fn select(
    graph: &Graph,
    session: &MatchSession<'_>,
    binding: Option<MaskBinding>,
    planner: &mut crate::closed::Planner<'_>,
) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
    let mut selected = Vec::new();
    for region in replacements(graph, session, binding)? {
        if planner.reserve([&region])? {
            selected.push(region);
        }
    }
    Ok(selected)
}

fn replacements(
    graph: &Graph,
    session: &MatchSession<'_>,
    binding: Option<MaskBinding>,
) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
    let mut replacements = Vec::new();
    let options = MatchOptions {
        boundary: BoundaryPolicy::OrtBoundary,
        budget_scope: MatchBudgetScope::Root,
        ..Default::default()
    };
    let pattern = match binding {
        Some(MaskBinding::Raw) => &MASKED_PATTERN,
        Some(MaskBinding::Converted) => &SHARED_PATTERN,
        None => &PATTERN,
    };
    for matched in session.find_matches(pattern, options)? {
        if matched.nodes().iter().any(|id| {
            let node = graph.node(*id);
            node.has_runtime_artifact() || !node.overload.is_empty()
        }) {
            continue;
        }
        let capture = |name| {
            matched
                .value(name)
                .map(|v| v.expect("fixed Attention pattern slot").id())
        };
        let (q, k, v, pk, pv) = (
            capture("q")?,
            capture("k")?,
            capture("v")?,
            capture("pk")?,
            capture("pv")?,
        );
        let (kh, vh, kf, vf) = (
            capture("kh")?,
            capture("vh")?,
            capture("kf")?,
            capture("vf")?,
        );
        let (pkf, pvf, nkf, nvf) = (
            capture("pkf")?,
            capture("pvf")?,
            capture("nkf")?,
            capture("nvf")?,
        );
        let (y, nk, nv) = (capture("y")?, capture("nk")?, capture("nv")?);
        use DataType::{Float16 as Half, Float32 as Float};
        if ![
            (k, kh, Float, Half),
            (v, vh, Float, Half),
            (kh, kf, Half, Float),
            (vh, vf, Half, Float),
            (pk, pkf, Half, Float),
            (pv, pvf, Half, Float),
            (nkf, nk, Float, Half),
            (nvf, nv, Float, Half),
        ]
        .into_iter()
        .all(|(from, to, src, dst)| plain_cast(graph, from, to, src, dst))
        {
            continue;
        }
        let attention = graph.node(
            graph
                .value(y)
                .producer()
                .expect("pattern Attention producer"),
        );
        let Ok(spec) = attention::Spec::parse_with_mask(
            attention,
            graph.effective_opset(attention).unwrap_or(0),
            binding.is_some(),
        ) else {
            continue;
        };
        let mask = if binding == Some(MaskBinding::Raw) {
            let raw = capture("raw")?;
            if !mask_source(
                graph,
                raw,
                capture("axes")?,
                capture("converted")?,
                capture("mask")?,
            ) {
                continue;
            }
            Some(raw)
        } else if binding == Some(MaskBinding::Converted) {
            Some(capture("mask")?)
        } else {
            None
        };
        let slots = Slots {
            inputs: [Some(q), Some(k), Some(v), mask, Some(pk), Some(pv)],
            outputs: [y, nk, nv],
        };
        if check_slots(graph, slots, &spec, binding).is_err() {
            continue;
        }
        let replacement = CacheCall {
            slots,
            spec,
            binding,
        }
        .into_node(attention);
        replacements.push(ClosedReplacement {
            source_nodes: matched.nodes().to_vec(),
            replacement,
        });
    }
    Ok(replacements)
}

fn shared_replacements(
    graph: &Graph,
    session: &MatchSession<'_>,
    planner: &mut crate::closed::Planner<'_>,
) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
    let mut fanouts = BTreeMap::<ValueId, Vec<ClosedReplacement>>::new();
    for proposal in replacements(graph, session, Some(MaskBinding::Converted))? {
        fanouts
            .entry(proposal.replacement.inputs()[3].expect("converted mask"))
            .or_default()
            .push(proposal);
    }
    let mut result = Vec::new();
    for (mask, consumers) in fanouts {
        if consumers.len() < 2
            || graph.value(mask).is_graph_output()
            || graph.value(mask).is_graph_input()
        {
            continue;
        }
        let expected: HashSet<_> = consumers
            .iter()
            .map(|consumer| (consumer.replacement.id(), 3))
            .collect();
        if graph.uses(mask).into_iter().collect::<HashSet<_>>() != expected {
            continue;
        }
        let Some(view) = graph.value(mask).producer().map(|id| graph.node(id)) else {
            continue;
        };
        let [Some(converted), Some(axes)] = view.inputs() else {
            continue;
        };
        let Some(cast) = graph.value(*converted).producer().map(|id| graph.node(id)) else {
            continue;
        };
        let [Some(raw)] = cast.inputs() else { continue };
        let members = [cast.id(), view.id()];
        if !view.is_default_domain()
            || view.op_type != "Unsqueeze"
            || view.outputs() != [Some(mask)]
            || !cast.is_default_domain()
            || cast.op_type != "Cast"
            || cast.outputs() != [Some(*converted)]
            || [cast, view]
                .iter()
                .any(|n| !n.overload.is_empty() || n.has_runtime_artifact())
            || !mask_source(graph, *raw, *axes, *converted, mask)
            || session.first_escaping_use(&members, &[mask]).is_some()
        {
            continue;
        }
        // Prove the whole fanout as well: an observed mask cannot become
        // an implicit public buffer or escape through a lexical capture.
        let all_nodes = members
            .into_iter()
            .chain(
                consumers
                    .iter()
                    .flat_map(|c| c.source_nodes.iter().copied()),
            )
            .collect::<Vec<_>>();
        let all_outputs = consumers
            .iter()
            .flat_map(|c| c.replacement.output_values())
            .collect::<Vec<_>>();
        if session
            .first_escaping_use(&all_nodes, &all_outputs)
            .is_some()
        {
            continue;
        }
        let mut node = MaskCall { raw: *raw, mask }.into_node();
        node.set_id(view.id());
        node.name = view.name.clone();
        let conversion = ClosedReplacement {
            source_nodes: members.to_vec(),
            replacement: node,
        };
        // The shared conversion changes the mask storage contract for
        // every reader. Never leave a partially converted fanout.
        if planner.reserve(std::iter::once(&conversion).chain(&consumers))? {
            result.push(conversion);
            result.extend(consumers);
        }
    }
    Ok(result)
}

pub(crate) fn is_mask_conversion(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == MASK_CONVERSION
}

pub(crate) fn check_conversion(graph: &Graph, node: &Node, opset: u64) -> Result<()> {
    if !live(graph, node, opset) {
        return Err(unsupported("bind a live revision 1 mask conversion"));
    }
    let call = select_typed_node(&[DenseMask], graph, node, graph)
        .ok_or_else(|| unsupported("bind dense INT64 [B,T] and BOOL [B,1,1,T] mask tensors"))?
        .op;
    let mask = call.mask;
    let uses = graph.uses(mask);
    // Validate the current fanout, never cached NodeIds. Reader admission
    // checks metadata only here to avoid recursing through check_node.
    if graph.value(mask).producer() != Some(node.id())
        || graph.value(mask).is_graph_input()
        || graph.is_initializer(mask)
        || nxrt_optimizer::selection::observable(graph, mask)
        || uses.len() < 2
        || uses.into_iter().any(|(id, slot)| {
            let reader = graph.node(id);
            slot != 3
                || mask_binding(reader) != Some(MaskBinding::Converted)
                || select_typed_node(&[DenseCache], graph, reader, graph).is_none()
        })
    {
        return Err(unsupported(
            "share the private converted mask only among valid masked Flash readers at slot 3",
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) struct MaskConversion {
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) graph_api: GraphApi,
    pub(crate) device: nxrt_ir::DeviceId,
    pub(crate) aggregate: bool,
}

#[cfg(target_os = "linux")]
impl MaskConversion {
    fn geometry(input: TensorMetadata<'_>) -> Result<([usize; 4], usize, u32)> {
        let [batch, total] = input.shape else {
            return Err(unsupported("bind the shared INT64 mask as [B,P+S]"));
        };
        if !input.present || input.dtype != DataType::Int64 {
            return Err(unsupported("bind a present INT64 shared mask"));
        }
        let elements = batch
            .checked_mul(*total)
            .filter(|n| n.checked_mul(DataType::Int64.byte_size()).is_some())
            .ok_or_else(|| {
                unsupported(
                    "shared INT64 mask exceeds addressable storage; reduce batch or sequence",
                )
            })?;
        Ok((
            [*batch, 1, 1, *total],
            elements,
            mask_conversion_grid(elements)?,
        ))
    }
}

#[cfg(target_os = "linux")]
impl Kernel for MaskConversion {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [input] = inputs else {
            return Err(unsupported("bind one INT64 mask input"));
        };
        Ok(Some(vec![Self::geometry(*input)?.0.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.aggregate.then_some(self)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.aggregate {
            return Err(unsupported(
                "use the compiled strict Device recorder for aggregate mask conversion; direct execution is disabled",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for MaskConversion {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        if !self.aggregate {
            return Err(unsupported(
                "aggregate mask conversion requires the configured aggregate Flash profile",
            ));
        }
        InvocationGraph::for_partition(&self.kernel, self.graph_api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        if !self.aggregate {
            return Err(unsupported(
                "bind the shared mask conversion compiled for aggregate recording",
            ));
        }
        self.execute_bound(
            inputs,
            outputs,
            Some(InvocationGraph::from_recording(recording)?),
        )
    }
}

#[cfg(target_os = "linux")]
impl MaskConversion {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(unsupported(
                "bind an INT64 mask and one writable internal BOOL view",
            ));
        };
        let (shape, len, blocks) = Self::geometry(TensorMetadata::new(
            input.dtype,
            input.shape,
            !input.is_absent(),
        ))?;
        input.validate()?;
        output.validate()?;
        let mut raw = input.data_ptr::<c_void>();
        let mut mask = output.data_ptr_mut::<c_void>();
        if input.device != self.device
            || output.device != self.device
            || !input.is_contiguous()
            || !output.is_contiguous()
            || output.is_absent()
            || output.dtype != DataType::Bool
            || output.shape != shape
            || !raw.addr().is_multiple_of(align_of::<i64>())
            || overlaps(
                raw.addr(),
                input.byte_size(),
                mask.addr(),
                output.byte_size(),
            )
        {
            return Err(unsupported(
                "bind aligned, dense, disjoint INT64 and BOOL mask buffers on the same AMD GPU",
            ));
        }
        let mut elements = len as u64;
        let mut args = [
            ptr_arg(&mut raw),
            ptr_arg(&mut mask),
            ptr_arg(&mut elements),
        ];
        // SAFETY: Graph admission checks the exact typed view. Strict Device
        // owns both bindings until stream completion or quarantine.
        unsafe {
            if let Some(recording) = recording {
                self.kernel.record_graph_node(
                    recording,
                    "shared mask conversion",
                    blocks,
                    256,
                    &mut args,
                )
            } else {
                self.kernel.launch_graph_node(
                    &self.graph_api,
                    "shared mask conversion",
                    blocks,
                    256,
                    &mut args,
                )
            }
        }
    }
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<attention::Spec> {
    if !live(graph, node, opset) {
        return Err(unsupported("bind a live revision 1 cache attention call"));
    }
    let call = select_typed_node(&[DenseCache], graph, node, graph)
        .ok_or_else(|| {
            unsupported("bind valid head counts, scale and dense ordered query, key, value and cache tensors")
        })?
        .op;
    if call.binding == Some(MaskBinding::Converted) {
        let producer = call.slots.inputs[3]
            .and_then(|id| graph.value(id).producer())
            .ok_or_else(|| unsupported("a shared BOOL mask requires its private conversion"))?;
        let producer = graph.node(producer);
        check_conversion(
            graph,
            producer,
            graph.effective_opset(producer).unwrap_or(0),
        )?;
    }
    Ok(call.spec)
}

/// Called only after `check_node` proves the ordered MaskedFlash region.
/// The retained scratch descriptor inherits the full shape of the live Q route.
#[cfg(target_os = "linux")]
pub(crate) fn retained_context_width(graph: &Graph, node: &Node) -> Result<Option<usize>> {
    let ([Some(q), ..], [Some(y), Some(_), Some(_)]) = (node.inputs(), node.outputs()) else {
        return Err(unsupported(
            "bind the verified masked Flash query and outputs",
        ));
    };
    if graph.outputs().contains(y) {
        return Ok(None);
    }
    let query = graph.value(*q);
    let context = graph.value(*y);
    let [_, _, Dim::Static(width)] = query.shape() else {
        return Err(unsupported(
            "bind retained context from rank-3 query with a known hidden width",
        ));
    };
    let uses = graph.uses(*y);
    if graph.inputs().contains(q)
        || graph.outputs().contains(q)
        || query.producer().is_none()
        || *width == 0
        || context.tensor_shape() != query.tensor_shape()
    {
        return Err(unsupported(
            "retained internal context must preserve the exact certified private query shape",
        ));
    }
    let [(consumer, 0)] = uses.as_slice() else {
        return Err(unsupported(
            "retained internal context must feed exactly one packed projection activation",
        ));
    };
    let consumer = graph.node(*consumer);
    if !crate::packed_projection::replay_q5_family(consumer)
        && !crate::packed_projection::is_retained_private_q8_projection(graph, consumer)
    {
        return Err(unsupported(
            "retained internal context requires a verified Q5_0 projection or an exact private Q8_0 projection; no other packed format or public Q8_0 result is admitted here",
        ));
    }
    Ok(Some(*width))
}

#[cfg(test)]
mod tests {
    use super::*;
    const MASKED: MaskedFuse = MaskedFuse(Profile::Masked);
    use nxrt_ir::{Attribute, Dim, NodeId};

    fn cast(graph: &mut Graph, input: ValueId, dtype: DataType) -> ValueId {
        let output = graph.create_value(dtype, graph.value(input).shape().to_vec());
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(input)], vec![output]);
        node.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        graph.insert_node(node);
        output
    }

    fn region() -> (Graph, NodeId, ValueId, ValueId) {
        use DataType::{Float16 as Half, Float32 as Float};
        let mut graph = Graph::new();
        graph.set_opset_import("", crate::ONNX_OPSET);
        let s = Dim::Symbolic(graph.intern_symbol("s"));
        let p = Dim::Symbolic(graph.intern_symbol("p"));
        let t = Dim::Symbolic(graph.intern_symbol("t"));
        let q = graph.create_value(Float, vec![2.into(), s, 9.into()]);
        let k = graph.create_value(Float, vec![2.into(), s, 3.into()]);
        let v = graph.create_value(Float, vec![2.into(), s, 5.into()]);
        let pk = graph.create_value(Half, vec![2.into(), 1.into(), p, 3.into()]);
        let pv = graph.create_value(Half, vec![2.into(), 1.into(), p, 5.into()]);
        graph.set_inputs(vec![q, k, v, pk, pv]);
        let kh = cast(&mut graph, k, Half);
        let kf = cast(&mut graph, kh, Float);
        let vh = cast(&mut graph, v, Half);
        let vf = cast(&mut graph, vh, Float);
        let pkf = cast(&mut graph, pk, Float);
        let pvf = cast(&mut graph, pv, Float);
        let y = graph.create_value(Float, vec![2.into(), s, 15.into()]);
        let nkf = graph.create_value(Float, vec![2.into(), 1.into(), t, 3.into()]);
        let nvf = graph.create_value(Float, vec![2.into(), 1.into(), t, 5.into()]);
        let mut n = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(kf), Some(vf), None, Some(pkf), Some(pvf)],
            vec![y, nkf, nvf],
        );
        n.attributes.extend([
            ("is_causal".into(), Attribute::Int(1)),
            ("q_num_heads".into(), Attribute::Int(3)),
            ("kv_num_heads".into(), Attribute::Int(1)),
        ]);
        let attention = graph.insert_node(n);
        let nk = cast(&mut graph, nkf, Half);
        let nv = cast(&mut graph, nvf, Half);
        graph.set_outputs(vec![y, nk, nv]);
        graph.validate().unwrap();
        (graph, attention, kh, nkf)
    }

    #[test]
    fn cache_calls_reload_without_proof_and_validate_the_live_mask_fanout() {
        for (kind, mut graph, scale) in [
            (OP, region().0, None),
            (MASKED_OP, masked_region(false).0, Some(0.25)),
            (SHARED_FLASH, masked_region(true).0, Some(0.125)),
        ] {
            let ids = graph.nodes().keys().collect::<Vec<_>>();
            for id in ids {
                if attention::matches(graph.node(id)) {
                    if let Some(scale) = scale {
                        graph
                            .node_mut(id)
                            .attributes_mut()
                            .insert("scale".into(), Attribute::Float(scale));
                    } else {
                        attention::Spec::parse(graph.node(id), crate::ONNX_OPSET).unwrap();
                    }
                }
            }
            let replacements = if kind == OP {
                Fuse.closed_replacements(&graph)
            } else {
                MASKED.closed_replacements(&graph)
            }
            .unwrap();
            assert_eq!(replacements.len(), if kind == SHARED_FLASH { 3 } else { 1 });
            graph.set_opset_import(DOMAIN, 1);
            for region in replacements {
                let id = region.replacement.id();
                graph.replace_node(id, region.replacement);
                for member in region.source_nodes.into_iter().filter(|&n| n != id) {
                    graph.remove_node(member);
                }
            }
            for (i, id) in graph
                .values()
                .keys()
                .collect::<Vec<_>>()
                .into_iter()
                .enumerate()
            {
                graph.value_mut(id).set_name(Some(format!("v{i}")));
            }
            graph.validate().unwrap();
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap();
            drop(graph);
            let mut loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let order = loaded.topological_order().unwrap();
            for &id in &order {
                let node = loaded.node(id);
                assert!(!node.has_runtime_artifact());
                for (profile, allowed) in [
                    (Profile::Disabled, false),
                    (Profile::HipRtc, kind == OP),
                    (Profile::Masked, kind != OP),
                    (Profile::Aggregate, kind == SHARED_FLASH),
                ] {
                    assert_eq!(
                        eligible(profile, node),
                        allowed,
                        "{profile:?} {}",
                        node.op_type
                    );
                }
                if is_mask_conversion(node) {
                    check_conversion(&loaded, node, 1).unwrap();
                    continue;
                }
                assert_eq!(node.op_type, kind);
                assert_eq!(node.inputs()[3].is_none(), kind == OP);
                assert_eq!(node.attr("scale").and_then(Attribute::as_float), scale);
                let spec = check_node(&loaded, node, 1).unwrap();
                let mut copy = Node::new(NodeId(0), kind, vec![], vec![]);
                spec.write_cache_attributes(&mut copy);
                assert_eq!(copy.attr("scale").and_then(Attribute::as_float), scale);
                assert_eq!(
                    copy.attr("q_num_heads").and_then(Attribute::as_int),
                    Some(3)
                );
                assert_eq!(
                    copy.attr("kv_num_heads").and_then(Attribute::as_int),
                    Some(1)
                );
                assert!(check_node(&loaded, node, 2).is_err());
                assert!(check_node(&loaded, &node.clone(), 1).is_err());
            }
            let id = *order.last().unwrap();
            for (key, bad) in [
                ("scale", Attribute::Float(f32::NAN)),
                ("scale", Attribute::Int(1)),
                ("kv_num_heads", Attribute::Int(0)),
                ("q_num_heads", Attribute::Int(2)),
                ("is_causal", Attribute::Int(0)),
            ] {
                let mut changed = loaded.clone();
                changed
                    .node_mut(id)
                    .attributes_mut()
                    .insert(key.into(), bad);
                assert!(
                    check_node(&changed, changed.node(id), 1).is_err(),
                    "{kind} {key}"
                );
                if kind == SHARED_FLASH {
                    assert!(check_conversion(&changed, changed.node(order[0]), 1).is_err());
                }
            }
            if kind == SHARED_FLASH {
                let mask = loaded.node(id).inputs()[3].unwrap();
                loaded.add_output(mask);
                assert!(check_node(&loaded, loaded.node(id), 1).is_err());
            } else {
                let query = loaded.node(id).inputs()[0];
                loaded.replace_input(id, 4, query);
                assert!(check_node(&loaded, loaded.node(id), 1).is_err());
            }
        }
    }

    #[test]
    fn cache_attention_fold_preserves_existing_output_ids_and_proves_ordered_operands() {
        let (graph, _, _, _) = region();
        #[cfg(feature = "fusion-ablation")]
        crate::closed::check_ablation(&graph, crate::fusion::Rules::AmdgpuFuseF16CacheAttention, 1);
        let replacements = Fuse.closed_replacements(&graph).unwrap();
        let [one] = replacements.as_slice() else {
            panic!("expected exactly one cache fold");
        };
        assert_eq!(one.source_nodes.len(), 9);
        assert_eq!(
            one.replacement.input_values().collect::<Vec<_>>(),
            graph.inputs()
        );
        assert_eq!(
            one.replacement.output_values().collect::<Vec<_>>(),
            graph.outputs()
        );
        assert!(
            check_node(&graph, &one.replacement, 1).is_err(),
            "admission requires an installed call"
        );
    }

    #[test]
    fn cache_attention_declines_escape_wrong_cast_and_mask() {
        let (graph, attention, kh, nkf) = region();
        for id in [kh, nkf] {
            let mut observed = graph.clone();
            let shape = observed.create_value(
                DataType::Int64,
                vec![observed.value(id).shape().len().into()],
            );
            observed.insert_node(Node::new(NodeId(0), "Shape", vec![Some(id)], vec![shape]));
            observed.insert_output(observed.outputs().len(), shape);
            assert!(Fuse.closed_replacements(&observed).unwrap().is_empty());
        }
        let mut invalid = graph.clone();
        let producer = graph.value(kh).producer().unwrap();
        invalid
            .node_mut(producer)
            .attributes_mut()
            .insert("saturate".into(), Attribute::Int(0));
        assert!(Fuse.closed_replacements(&invalid).unwrap().is_empty());
        let mut masked = graph.clone();
        let mask = masked.create_value(DataType::Bool, vec![1.into()]);
        masked.insert_input(masked.inputs().len(), mask);
        let mut inputs = masked.node(attention).inputs().to_vec();
        inputs[3] = Some(mask);
        masked.set_node_inputs(attention, inputs);
        assert!(MASKED.closed_replacements(&masked).unwrap().is_empty());

        let mut bad_output = graph.clone();
        let y = bad_output.outputs()[0];
        let mut shape = bad_output.value(y).shape().to_vec();
        shape[2] = 14.into();
        bad_output.value_mut(y).set_shape(shape);
        assert!(Fuse.closed_replacements(&bad_output).unwrap().is_empty());
    }

    fn masked_region(shared: bool) -> (Graph, ValueId, ValueId, ValueId, ValueId, ValueId) {
        let (mut graph, attention, kh, _) = region();
        let ids = graph.values().keys().collect::<Vec<_>>();
        for id in ids {
            let shape = graph.value(id).shape();
            let [_, _, .., Dim::Static(width)] = shape else {
                continue;
            };
            let width = if matches!(*width, 9 | 15) { 192 } else { 64 };
            let axis = shape.len() - 1;
            graph.value_mut(id).set_dim(axis, Dim::Static(width));
        }
        let total = graph.value(graph.outputs()[1]).shape()[2];
        let raw = graph.create_value(DataType::Int64, vec![2.into(), total]);
        let converted = cast(&mut graph, raw, DataType::Bool);
        let axes = graph.create_value(DataType::Int64, vec![2.into()]);
        graph.set_initializer(
            axes,
            nxrt_ir::WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1i64.to_le_bytes(), 2i64.to_le_bytes()].concat(),
            ))),
        );
        let mask = graph.create_value(DataType::Bool, vec![2.into(), 1.into(), 1.into(), total]);
        if shared {
            let mut remap = graph
                .inputs()
                .iter()
                .map(|&id| (id, id))
                .collect::<BTreeMap<_, _>>();
            for id in graph.topological_order().unwrap() {
                let mut source = graph.node(id).clone();
                if source.output_values().any(|id| id == converted) {
                    continue;
                }
                let inputs = source
                    .inputs()
                    .iter()
                    .map(|id| id.map(|id| remap[&id]))
                    .collect();
                let outputs = source
                    .output_values()
                    .map(|id| {
                        let value = graph.value(id);
                        let new = graph.create_value(value.dtype(), value.shape().to_vec());
                        remap.insert(id, new);
                        new
                    })
                    .collect::<Vec<_>>();
                let mut node = Node::new(NodeId(0), &source.op_type, inputs, outputs);
                node.attributes = std::mem::take(&mut source.attributes);
                let new = graph.insert_node(node);
                if id == attention {
                    graph.replace_input(new, 3, Some(mask));
                }
            }
            let mut outputs = graph.outputs().to_vec();
            outputs.extend(graph.outputs().iter().map(|id| remap[id]));
            graph.set_outputs(outputs);
        }
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(converted), Some(axes)],
            vec![mask],
        ));
        graph.insert_input(3, raw);
        graph.replace_input(attention, 3, Some(mask));
        graph.validate().unwrap();
        (graph, raw, axes, converted, mask, kh)
    }

    #[test]
    fn masked_flash_owns_the_closed_mask_program_and_exact_state_ports() {
        let (mut graph, raw, _, _, mask, kh) = masked_region(false);
        #[cfg(feature = "fusion-ablation")]
        crate::closed::check_profile_ablation(
            &graph,
            crate::fusion::Rules::AmdgpuFuseGraphMaskedF16CacheAttention,
            |profile| usize::from(profile == Profile::Masked),
        );
        assert!(
            MaskedFuse(Profile::Aggregate)
                .closed_replacements(&graph)
                .unwrap()
                .is_empty()
        );
        assert!(Fuse.closed_replacements(&graph).unwrap().is_empty());
        let mut rewrites = MASKED.closed_replacements(&graph).unwrap();
        assert_eq!(rewrites.len(), 1);
        let rewrite = rewrites.pop().unwrap();
        assert_eq!(rewrite.source_nodes.len(), 11);
        assert_eq!(rewrite.replacement.inputs()[3], Some(raw));
        assert_eq!(
            rewrite.replacement.output_values().collect::<Vec<_>>(),
            graph.outputs()
        );
        assert!(check_node(&graph, &rewrite.replacement, 1).is_err());
        let mut escaped = graph.clone();
        escaped.insert_output(3, kh);
        assert!(MASKED.closed_replacements(&escaped).unwrap().is_empty());
        let mut shared_mask = graph.clone();
        shared_mask.insert_output(3, mask);
        assert!(MASKED.closed_replacements(&shared_mask).unwrap().is_empty());
        graph.value_mut(mask).set_dim(1, Dim::Static(3));
        assert!(MASKED.closed_replacements(&graph).unwrap().is_empty());
    }

    #[test]
    fn masked_flash_converts_a_private_shared_mask_once() {
        let (mut graph, raw, _, _, mask, _) = masked_region(true);
        #[cfg(feature = "fusion-ablation")]
        crate::closed::check_ablation(
            &graph,
            crate::fusion::Rules::AmdgpuFuseGraphMaskedF16CacheAttention,
            3,
        );
        let inputs = graph.inputs().to_vec();
        let outputs = graph.outputs().to_vec();
        let replacements = MASKED.closed_replacements(&graph).unwrap();
        let [converter, first, second] = replacements.as_slice() else {
            panic!("expected a conversion followed by two masked Flash regions");
        };
        assert_eq!(converter.source_nodes.len(), 2);
        assert_eq!(converter.replacement.inputs(), &[Some(raw)]);
        assert_eq!(converter.replacement.outputs(), &[Some(mask)]);
        let mut attempted = graph.clone();
        attempted.replace_node(first.replacement.id(), first.replacement.clone());
        assert!(check_node(&attempted, attempted.node(first.replacement.id()), 1).is_err());
        for flash in [first, second] {
            assert_eq!(flash.source_nodes.len(), 9);
            assert_eq!(flash.replacement.inputs()[3], Some(mask));
        }
        graph.set_opset_import(DOMAIN, 1);
        for replacement in replacements {
            let root = replacement.replacement.id();
            graph.replace_node(root, replacement.replacement);
            for id in replacement
                .source_nodes
                .into_iter()
                .filter(|&id| id != root)
            {
                graph.remove_node(id);
            }
        }
        graph.validate().unwrap();
        assert_eq!(graph.inputs(), inputs);
        assert_eq!(graph.outputs(), outputs);
        let order = graph.topological_order().unwrap();
        check_conversion(&graph, graph.node(order[0]), 1).unwrap();
        for &id in &order[1..] {
            check_node(&graph, graph.node(id), 1).unwrap();
        }
        graph.remove_node(order[2]);
        assert!(check_conversion(&graph, graph.node(order[0]), 1).is_err());
        assert!(check_node(&graph, graph.node(order[1]), 1).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn retained_masked_flash_context_binds_only_an_exact_private_q8_projection() {
        use nxrt_ir::{WeightRef, dequantize_packed::Format, gguf_functions};

        let (mut graph, _, _, _, _, _) = masked_region(true);
        let context = graph.outputs()[0];
        let flash = graph.value(context).producer().unwrap();
        let public_query = graph.node(flash).inputs()[0].unwrap();
        let shape = graph.value(public_query).shape().to_vec();
        let query = graph.create_value(DataType::Float32, shape.clone());
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(public_query)],
            vec![query],
        ));
        graph.replace_input(flash, 0, Some(query));
        let mut state = graph.outputs().to_vec();
        state.remove(0);
        graph.set_outputs(state);
        let bytes = 192 / 32 * 34 * 64;
        let weight = graph.create_value(DataType::Uint8, vec![bytes.into()]);
        graph.set_initializer(
            weight,
            WeightRef::Unresolved {
                dtype: DataType::Uint8,
                dims: vec![bytes],
            },
        );
        let mut projected = shape;
        projected[2] = 64.into();
        let result = graph.create_value(DataType::Float32, projected);
        let function = gguf_functions::packed_mul_mat(Format::Q8_0, 64, 192).unwrap();
        graph.set_opset_import(gguf_functions::DOMAIN, 1);
        let mut call = Node::new(
            NodeId(0),
            &function.name,
            vec![Some(context), Some(weight)],
            vec![result],
        );
        call.set_domain(&function.domain);
        call.overload = function.overload.clone();
        let call = graph.insert_node(call);
        let tag = gguf_functions::verify_tag(&function).and_then(std::num::NonZeroU8::new);
        graph
            .node_mut(call)
            .set_verified_function_specialization(tag);
        graph.set_opset_import(DOMAIN, 1);
        for replacement in MASKED.closed_replacements(&graph).unwrap() {
            let root = replacement.replacement.id();
            graph.replace_node(root, replacement.replacement);
            for id in replacement
                .source_nodes
                .into_iter()
                .filter(|&id| id != root)
            {
                graph.remove_node(id);
            }
        }
        graph.validate().unwrap();
        check_node(&graph, graph.node(flash), 1).unwrap();
        assert_eq!(
            retained_context_width(&graph, graph.node(flash)).unwrap(),
            Some(192)
        );
        let mut escaped = graph.clone();
        escaped.add_output(result);
        assert!(retained_context_width(&escaped, escaped.node(flash)).is_err());
        let mut routed = graph.clone();
        routed.replace_input(call, 0, Some(weight));
        routed.replace_input(call, 1, Some(context));
        assert!(retained_context_width(&routed, routed.node(flash)).is_err());
        let mut wrong_extent = graph;
        wrong_extent
            .value_mut(weight)
            .set_dim(0, (bytes - 1).into());
        assert!(retained_context_width(&wrong_extent, wrong_extent.node(flash)).is_err());
    }

    #[test]
    fn masked_flash_rejects_unproven_shared_mask_fanout() {
        let (graph, _, axes, converted, mask, kh) = masked_region(true);
        for value in [converted, mask, kh] {
            let mut escaped = graph.clone();
            escaped.insert_output(escaped.outputs().len(), value);
            assert!(MASKED.closed_replacements(&escaped).unwrap().is_empty());
        }
        let mut observed = graph.clone();
        let alias = observed.create_value(DataType::Bool, observed.value(mask).shape().to_vec());
        observed.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(mask)],
            vec![alias],
        ));
        assert!(MASKED.closed_replacements(&observed).unwrap().is_empty());
        let mut mutated = graph.clone();
        mutated.remove_initializer(axes).unwrap();
        mutated.insert_input(mutated.inputs().len(), axes);
        assert!(MASKED.closed_replacements(&mutated).unwrap().is_empty());
        let mut wrong_shape = graph;
        wrong_shape.value_mut(mask).set_dim(2, Dim::Static(2));
        assert!(MASKED.closed_replacements(&wrong_shape).unwrap().is_empty());
    }

    #[test]
    fn cache_attention_preserves_public_extent_when_callback_symbols_differ() {
        let (mut graph, _, _, nkf) = region();
        let public = graph.outputs()[1];
        let symbol = graph.intern_symbol("independently_named_present");
        let mut shape = graph.value(public).shape().to_vec();
        shape[2] = Dim::Symbolic(symbol);
        graph.value_mut(public).set_shape(shape);
        let replacements = Fuse.closed_replacements(&graph).unwrap();
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements[0].replacement.outputs()[1], Some(public));
        assert_eq!(graph.value(public).shape()[2], Dim::Symbolic(symbol));

        let mut bad = graph;
        let mut shape = bad.value(nkf).shape().to_vec();
        shape[3] = 4.into();
        bad.value_mut(nkf).set_shape(shape);
        assert!(Fuse.closed_replacements(&bad).unwrap().is_empty());
    }
}
