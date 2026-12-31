//! Consume a private projection result directly from its synchronous output
//! surface. The residual is always the left operand of an equal-shape Add.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

pub(super) const OP: &str = "BlockQuantizedSwiGLUResidual";
pub(super) const LINEAR: &str = "BlockQuantizedMatMulResidual";

/// Projection arguments precede any rotation caches, residual or input
/// scale, and optional output RMS scale.
pub(super) fn projection_inputs(n: &Node) -> Option<usize> {
    if !is_boundary(n) {
        return None;
    }
    // Reject attributes that plain() would erase on an unrelated variant.
    let multi = n.op_type == norm::MULTI;
    let normalized = !matches!(n.op_type.as_str(), OP | LINEAR);
    if normalized != n.attr(norm::EPS).is_some()
        || n.attr(norm::EPS).is_some_and(|a| a.as_float().is_none())
        || n.attr(norm::POST).is_some_and(|a| a.as_float().is_none())
        || n.attr(heads::HEADS)
            .is_some_and(|a| n.op_type != LINEAR || !matches!(a.as_int(), Some(1..)))
        || n.attr(context::OPSET).is_some_and(|a| {
            a.as_int()
                .and_then(|v| u64::try_from(v).ok())
                .is_none_or(|v| !(23..=nxrt_ir::TARGET_ONNX_OPSET).contains(&v))
        })
        || n.attr(output_heads::ATTR).is_some_and(|a| {
            !multi
                || a.as_ints()
                    .is_none_or(|h| h.len() != n.outputs().len() || h.iter().any(|&v| v <= 0))
        })
        || n.attr(rotary::ATTR).is_some_and(|a| {
            n.attr(output_heads::ATTR).is_none()
                || a.as_ints().is_none_or(|m| m.len() != n.outputs().len())
        })
    {
        return None;
    }
    let caches = rotary::cache_inputs(n);
    let count = match n.op_type.as_str() {
        OP | norm::OP | norm::SWIGLU => 4,
        LINEAR | norm::LINEAR => 2,
        norm::MULTI => {
            let count = n.inputs().len().checked_sub(1 + caches)?;
            if !multi::supports_arity(count, n.outputs().len()) {
                return None;
            }
            count
        }
        _ => return None,
    };
    let post = n.attr(norm::POST).is_some();
    if let Some(gate) = n.attr(heads::GATE) {
        return (n.op_type == LINEAR
            && gate.as_int() == Some(1)
            && n.attr(heads::HEADS).is_some()
            && n.attr(context::OPSET).is_none()
            && n.inputs().len() == 4 + usize::from(post))
        .then_some(2);
    }
    if n.attr(context::OPSET).is_some() {
        return (n.op_type == LINEAR
            && !post
            && n.attr(heads::HEADS).is_some()
            && n.inputs().len() == 6)
            .then_some(2);
    }
    if post && !matches!(n.op_type.as_str(), OP | LINEAR | norm::OP) {
        return None;
    }
    (n.inputs().len() == count + 1 + caches + usize::from(post)).then_some(count)
}

pub(super) fn is_boundary(n: &Node) -> bool {
    n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && matches!(
            n.op_type.as_str(),
            OP | LINEAR | norm::OP | norm::SWIGLU | norm::MULTI | norm::LINEAR
        )
}

// Preserve the runtime schemas used by shape inference. Reconstruct the
// projection only after verifying the exact positional boundary. Auxiliary
// values must never be misinterpreted as projection banks or biases.
struct Boundary<'g> {
    graph: &'g Graph,
    projection: Node,
}
impl<'g> nxrt_ir::operator::Operator<'g> for Boundary<'g> {
    fn decode(g: &'g Graph, n: &'g Node) -> Option<Self> {
        if !is_boundary(n)
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || n.version.is_some_and(|v| v != 1)
            || g.effective_opset(n) != Some(1)
            || g.opset_import(nxrt_ir::RUNTIME_DOMAIN)
                .is_some_and(|v| v != 1)
            || n.output_values().any(|v| n.inputs().contains(&Some(v)))
        {
            return None;
        }
        let count = projection_inputs(n)?;
        let suffix = n.inputs().get(count..)?;
        let input = g.try_value(n.inputs()[0]?)?.tensor_shape()?;
        let output = g.try_value((*n.outputs().first()?)?)?.tensor_shape()?;
        let scale = |id, width: nxrt_ir::Dim| {
            g.is_constant_initializer(id)
                && width.as_static().is_some_and(|k| {
                    k != 0
                        && g.initializer(id)
                            .is_some_and(|w| w.dtype() == DataType::Float32 && w.dims() == [k])
                })
                && g.value(id).shape() == [width]
        };
        // Normalized residuals read the original activation as their skip.
        // Other residuals have an explicit skip ahead of any gate or mask.
        let skip = match n.op_type.as_str() {
            OP | LINEAR => Some(suffix[0]?),
            norm::OP => Some(n.inputs()[0]?),
            _ => None,
        };
        if skip.is_some_and(|id| g.try_value(id).and_then(|v| v.tensor_shape()) != Some(output)) {
            return None;
        }
        let mask = n.attr(context::OPSET).is_some();
        for (i, id) in suffix.iter().enumerate() {
            let dtype = if mask && i + 1 == suffix.len() {
                DataType::Bool
            } else {
                DataType::Float32
            };
            if g.try_value((*id)?)?.dtype() != dtype {
                return None;
            }
        }
        if let Some(post) = n.attr(norm::POST) {
            post.as_float()?;
            if !scale((*suffix.last()?)?, *output.last()?) {
                return None;
            }
        }
        if !matches!(n.op_type.as_str(), OP | LINEAR) {
            n.attr(norm::EPS)?.as_float()?;
            if !scale(suffix[rotary::cache_inputs(n)]?, *input.last()?) {
                return None;
            }
        }
        Some(Self {
            graph: g,
            projection: plain(n),
        })
    }
}

struct BoundaryKernel;
impl nxrt_ep_api::registry::KernelSpec for BoundaryKernel {
    type Op<'g> = Boundary<'g>;
    type Context = Profile;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, b: &Boundary<'_>, profile: &Profile) -> bool {
        match b.projection.op_type.as_str() {
            "BlockQuantizedSwiGLU" => candidate(b.graph, &b.projection),
            "BlockQuantizedMatMul" => {
                profile.linear_prefill && packed::candidate(b.graph, &b.projection)
            }
            multi::OP => profile.linear_prefill && multi::candidate(b.graph, &b.projection),
            _ => false,
        }
    }
}

pub(super) fn select(g: &Graph, n: &Node, p: Profile) -> bool {
    nxrt_ep_api::registry::select_typed_node(&[BoundaryKernel], g, n, &p).is_some()
}

pub(super) fn dense_inputs(g: &Graph, inputs: &[Option<nxrt_ir::ValueId>]) -> bool {
    inputs.iter().flatten().all(|&id| {
        g.try_value(id)
            .is_some_and(|v| nxrt_ir::LayoutConstraint::Contiguous.accepts_value(v))
    })
}

pub(super) struct Fuse {
    pub profile: Profile,
    pub packed: Option<PackedTarget>,
    pub direct_normalization: bool,
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "FusePackedProjectionBoundaries"
    }

    fn run(&self, g: &mut Graph, _: &PassContext) -> PassResult<()> {
        // Leave lexical captures alone, including unresolved outer names.
        if !g.subgraphs().is_empty()
            || g.model_functions
                .values()
                .any(|f| !f.body.required_outer_names().is_empty())
        {
            return Ok(());
        }
        // Plan the complete call, including both RMS scales, on one
        // revision. Retain only the placement slots promised by offer_at.
        let mut views = Vec::new();
        nxrt_optimizer::selection::rewrite_batch(g, nxrt_ir::RUNTIME_DOMAIN, 1, |g, batch| {
            for (id, n) in g.nodes().iter() {
                let linear = self.profile.linear_prefill && packed::candidate(g, n);
                if n.has_runtime_artifact()
                    || !(linear
                        || candidate(g, n)
                        || (self.direct_normalization
                            && self.profile.linear_prefill
                            && multi::candidate(g, n)))
                    || (linear
                        && self
                            .packed
                            .as_ref()
                            .is_some_and(|peer| peer.preserve_boundary(g, n)))
                {
                    continue;
                }
                let mut members = vec![id];
                let mut replacement = None;
                let mut post = None;
                if n.op_type != multi::OP
                    && let Some(raw) = n.outputs()[0]
                {
                    let normalized = self
                        .direct_normalization
                        .then(|| norm::after(g, n, raw))
                        .flatten();
                    let y = normalized.as_ref().map_or(raw, |(y, _)| *y);
                    if let Some((fused, consumer)) = with_residual(g, n, linear, y)
                        && (normalized.is_none() || self.profile.can_accelerate_group(g, &fused))
                    {
                        members.push(consumer);
                        if let Some((_, pattern)) = normalized {
                            members.push(pattern.id);
                            post = Some(pattern);
                        }
                        replacement = Some(fused);
                    }
                }
                let staged = replacement.as_ref().unwrap_or(n);
                if self.direct_normalization
                    && let Some((normalized, producer)) = norm::fold(g, staged)
                    && (staged.op_type == OP || self.profile.can_accelerate_group(g, &normalized))
                {
                    members.push(producer);
                    replacement = Some(normalized);
                }
                let Some(mut fused) = replacement else {
                    continue;
                };
                if let Some(pattern) = post {
                    fused.extend_inputs([Some(pattern.scale)]);
                    fused
                        .attributes
                        .insert(norm::POST.into(), Attribute::Float(pattern.epsilon));
                }
                if !select(g, &fused, self.profile) {
                    continue;
                }
                let check_views = self.direct_normalization
                    && matches!(fused.op_type.as_str(), LINEAR | norm::MULTI);
                if batch.offer_at(id, members, fused)? && check_views {
                    views.push(id);
                }
            }
            Ok(())
        })?;
        // View transformations create new shape constants and need a fresh
        // closure check against the committed graph, including sibling banks.
        for id in views {
            match g.node(id).op_type.as_str() {
                LINEAR => heads::fold(g, id, self.profile, g.node(id).attr(norm::POST).is_none()),
                norm::MULTI => output_heads::fold(g, id),
                _ => {}
            }
        }
        g.validate()?;
        Ok(())
    }
}

fn with_residual(
    g: &Graph,
    n: &Node,
    linear: bool,
    y: nxrt_ir::ValueId,
) -> Option<(Node, nxrt_ir::NodeId)> {
    let (consumer, 1) = nxrt_optimizer::selection::private_use(g, y)? else {
        return None;
    };
    let add = g.node(consumer);
    let ([Some(skip), Some(rhs)], [Some(sum)]) = (add.inputs(), add.outputs()) else {
        return None;
    };
    if *rhs != y
        || *skip == y
        || add.has_runtime_artifact()
        || !add.is_default_domain()
        || add.op_type != "Add"
        || !add.attributes.is_empty()
        || !add.overload.is_empty()
        || g.effective_opset(add).is_none_or(|v| v < 7)
        || g.value(*skip).dtype() != DataType::Float32
        || g.value(*sum).dtype() != DataType::Float32
        || g.value(y).shape().is_empty()
        || g.value(*skip).shape() != g.value(y).shape()
        || g.value(*sum).shape() != g.value(y).shape()
        || n.inputs().len() > 7
        || n.attr("has_down").is_some_and(|a| a.as_int() != Some(1))
        || !n.overload.is_empty()
    {
        return None;
    }
    let mut fused = n.clone();
    fused.op_type = if linear { LINEAR } else { OP }.into();
    let mut inputs = n.inputs()[..if linear { 2 } else { 4 }].to_vec();
    inputs.push(Some(*skip));
    fused.set_inputs(inputs);
    fused.set_outputs(vec![Some(*sum)]);
    Some((fused, consumer))
}

// The residual addition has no persistent state or constant operands.
// Ask the host about the projection it will actually compile.
pub(super) fn host_node(n: &Node) -> std::borrow::Cow<'_, Node> {
    if projection_inputs(n).is_some() {
        std::borrow::Cow::Owned(plain(n))
    } else {
        std::borrow::Cow::Borrowed(n)
    }
}

pub(super) fn plain(n: &Node) -> Node {
    let mut node = n.clone();
    if matches!(
        node.op_type.as_str(),
        norm::OP | norm::MULTI | norm::LINEAR | norm::SWIGLU
    ) {
        node.attributes.remove(norm::EPS);
    }
    node.op_type = match n.op_type.as_str() {
        LINEAR | norm::LINEAR => "BlockQuantizedMatMul",
        norm::MULTI => multi::OP,
        _ => "BlockQuantizedSwiGLU",
    }
    .into();
    node.attributes.remove(norm::POST);
    node.attributes.remove(heads::HEADS);
    node.attributes.remove(heads::GATE);
    node.attributes.remove(context::OPSET);
    node.attributes.remove(output_heads::ATTR);
    node.attributes.remove(rotary::ATTR);
    let count = projection_inputs(n).expect("validated projection boundary");
    node.set_inputs(n.inputs()[..count].to_vec());
    node
}

pub(super) fn skip<'a>(x: &'a TensorView<'_>, y: &TensorMut<'_>) -> Result<&'a [f32]> {
    host::validate_host_output("projection residual", y)?;
    if x.shape != y.shape || y.dtype != DataType::Float32 || !y.is_contiguous() {
        return Err(error(format!(
            "projection residual requires matching contiguous F32 tensors, got {:?} and {:?}",
            x.shape, y.shape
        )));
    }
    let values = host::contiguous_f32_slice(x)?;
    let src = values.as_ptr() as usize;
    let dst = (y.data.0 as usize).wrapping_add(y.byte_offset);
    if src.abs_diff(dst) < std::mem::size_of_val(values) {
        return Err(error(
            "projection residual output overlaps its input. Bind a distinct output",
        ));
    }
    Ok(values)
}

// Wide SwiGLU slices end at an aligned F32 row boundary. Round the sum
// to the MIL FP16 boundary before the F32 residual, including at ties.
#[inline]
fn rounded_sum(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        // SAFETY: both loads and the store cover exactly four lanes. The
        // conversion pair needs only baseline AArch64 Advanced SIMD.
        unsafe {
            let mut sum = vaddq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
            std::arch::asm!(
                "fcvtn {v:v}.4h, {v:v}.4s",
                "fcvtl {v:v}.4s, {v:v}.4h",
                v = inout(vreg) sum,
                options(nostack, nomem, preserves_flags),
            );
            let mut out = [0.; 4];
            vst1q_f32(out.as_mut_ptr(), sum);
            out
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    std::array::from_fn(|i| f16::from_f32(a[i] + b[i]).to_f32())
}

pub(super) fn reduce_in_place(left: &mut [f32], right: &[f32]) -> Result<()> {
    if left.len() != right.len() || !left.len().is_multiple_of(4) {
        return Err(error(
            "invalid ANE contraction surfaces. Check matching aligned widths",
        ));
    }
    for (a, &b) in left
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(right.as_chunks::<4>().0)
    {
        *a = rounded_sum(*a, b);
    }
    Ok(())
}

pub(super) fn contract(
    y: &mut TensorMut<'_>,
    start: usize,
    left: &[f32],
    right: &[f32],
    skip: Option<&[f32]>,
) -> Result<()> {
    host::validate_host_output("ANE contraction", y)?;
    if !y.is_contiguous()
        || y.dtype != DataType::Float32
        || left.len() != right.len()
        || !left.len().is_multiple_of(4)
        || start
            .checked_add(left.len())
            .is_none_or(|end| end > y.numel())
        || skip.is_some_and(|s| s.len() != y.numel())
    {
        return Err(error(
            "invalid ANE contraction tile. Check aligned partial widths and dense F32 output and residual extents",
        ));
    }
    let dst = y.data_ptr_mut::<f32>();
    let skip = skip.map(|s| &s[start..start + left.len()]);
    for (i, (&a, &b)) in left
        .as_chunks::<4>()
        .0
        .iter()
        .zip(right.as_chunks::<4>().0)
        .enumerate()
    {
        let sum = rounded_sum(a, b);
        let values = match skip {
            Some(s) => std::array::from_fn(|j| s[4 * i + j] + sum[j]),
            None => sum,
        };
        // SAFETY: the validated tile fits the exclusive host output and
        // never aliases the surfaces or skip. Byte offsets may be unaligned.
        unsafe {
            dst.add(start + 4 * i)
                .cast::<[f32; 4]>()
                .write_unaligned(values)
        };
    }
    Ok(())
}

// The host branch already initialized y. On ANE, read the tile directly
// from the surface instead. Neither branch may alias the skip input.
pub(super) fn add(
    y: &mut TensorMut<'_>,
    skip: &[f32],
    tile: Option<(usize, &[f32])>,
) -> Result<()> {
    host::validate_host_output("projection residual", y)?;
    if !y.is_contiguous()
        || y.dtype != DataType::Float32
        || y.numel() != skip.len()
        || tile.is_some_and(|(start, data)| {
            start
                .checked_add(data.len())
                .is_none_or(|end| end > skip.len())
        })
    {
        return Err(error(
            "invalid projection residual tile. Check F32 output and residual extents",
        ));
    }
    let dst = y.data_ptr_mut::<f32>();
    // SAFETY: skip() verified dense output storage with exactly skip.len()
    // elements. The executor gives the kernel exclusive output storage.
    // Only the completed host branch reads y. Allow unaligned byte storage.
    unsafe {
        if let Some((offset, src)) = tile {
            for (i, (&a, &b)) in skip[offset..offset + src.len()].iter().zip(src).enumerate() {
                dst.add(offset + i).write_unaligned(a + b);
            }
        } else {
            for (i, &a) in skip.iter().enumerate() {
                let p = dst.add(i);
                p.write_unaligned(a + p.read_unaligned());
            }
        }
    }
    Ok(())
}

pub(super) struct Host {
    pub projection: Box<dyn Kernel>,
    pub transform: Option<HostInput>,
    pub layouts: output_heads::Layouts,
    pub post: Option<norm::Post>,
}
impl Host {
    fn args<'a, T>(&self, inputs: &'a [T]) -> &'a [T] {
        if matches!(
            self.transform,
            Some(HostInput::Attention(_) | HostInput::Heads(_))
        ) {
            return &inputs[..inputs.len().min(2)];
        }
        &inputs[..inputs
            .len()
            .saturating_sub(1 + self.layouts.cache_inputs() + usize::from(self.post.is_some()))]
    }
    fn include(&self, req: ep::WorkspaceRequirement) -> ep::WorkspaceRequirement {
        self.post.as_ref().map_or(req, |p| p.include(req))
    }
}
impl Kernel for Host {
    fn resolve_output_shapes(
        &self,
        inputs: &[ep::TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        self.layouts.resolve(inputs)
    }
    fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        self.projection.shareable_constant_state()
    }
    fn adopt_shareable_constant_state(
        &mut self,
        state: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<bool> {
        self.projection.adopt_shareable_constant_state(state)
    }
    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.projection.set_constant_inputs(self.args(flags))
    }
    fn workspace_requirement(
        &self,
        inputs: &[ep::TensorMetadata<'_>],
        outputs: &[ep::OutputMetadata<'_>],
    ) -> Result<ep::WorkspacePreparation> {
        use ep::WorkspacePreparation as Plan;
        let plan = if let Some(transform) = &self.transform {
            transform.host_workspace(self.projection.as_ref(), self.args(inputs), outputs)?
        } else {
            self.projection
                .workspace_requirement(self.args(inputs), outputs)?
        };
        Ok(match plan {
            Plan::Ready(req) => Plan::Ready(self.include(req)),
            Plan::Deferred => Plan::Deferred,
        })
    }
    // The trailing residual or scale is not a projection bias. Only
    // projection inputs participate in workspace and weight admission.
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[ep::TensorMetadata<'_>],
        output_metadata: &[ep::OutputMetadata<'_>],
        cached: Option<ep::WorkspacePreparation>,
    ) -> Result<ep::WorkspaceExecutionPreparation> {
        use ep::WorkspaceExecutionPreparation as Plan;
        if self.transform.as_ref().is_some_and(|n| !n.linear()) {
            return match cached {
                Some(plan) => plan,
                None => self.workspace_requirement(metadata, output_metadata)?,
            }
            .require_ready()
            .map(Plan::Ready);
        }
        if self.transform.is_some() {
            // Live planning sees the original packed bank and dense geometry.
            let x = inputs
                .first()
                .ok_or_else(|| error("missing projection activation. Bind the first input"))?;
            host::contiguous_f32_slice(x)?;
        }
        let plain = self.transform.is_none() && self.post.is_none();
        let plan = self.projection.workspace_requirement_for_execution(
            self.args(inputs),
            outputs,
            self.args(metadata),
            output_metadata,
            if plain { cached } else { None },
        )?;
        if plain {
            return Ok(plan);
        }
        let combined = |req| -> Result<_> {
            Ok(self.include(if let Some(transform) = &self.transform {
                transform.combined(req)?
            } else {
                req
            }))
        };
        match plan {
            Plan::Ready(req) => combined(req).map(Plan::Ready),
            Plan::HostAdmission(req) => {
                let result =
                    combined(req.requirement()).and_then(ep::HostAdmissionRequirement::new);
                if result.is_err() {
                    self.projection.discard_host_workspace_admission();
                }
                result.map(Plan::HostAdmission)
            }
            Plan::Bind(_) => Err(error(
                "normalized projection requires address-independent host scratch. Disable direct normalization",
            )),
        }
    }
    fn prepare_host_workspace_admission(
        &self,
        inputs: &[TensorView],
        offer: ep::HostWorkspaceOffer,
        attempt: ep::HostAdmissionAttempt,
    ) -> Result<ep::HostAdmissionDecision> {
        let decision =
            self.projection
                .prepare_host_workspace_admission(self.args(inputs), offer, attempt)?;
        if let ep::HostAdmissionDecision::ReadyWithPreference(req) = decision {
            let mut req = req.requirement();
            if let Some(transform) = &self.transform {
                req = transform.combined(req)?;
            }
            return Ok(ep::HostAdmissionDecision::ReadyWithPreference(
                ep::HostAdmissionRequirement::new(self.include(req))?,
            ));
        }
        Ok(decision)
    }
    fn discard_host_workspace_admission(&self) {
        self.projection.discard_host_workspace_admission();
    }
    fn workspace_requirement_for_bound_execution(
        &self,
        workspace: Option<ep::WorkspaceView>,
    ) -> Result<ep::WorkspaceRequirement> {
        self.projection
            .workspace_requirement_for_bound_execution(workspace)
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let (inputs, post) = norm::split(self.post.as_ref(), inputs)?;
        let residual = match &self.transform {
            Some(HostInput::Rms(rms)) if rms.kind == norm::Kind::Residual => inputs.first(),
            Some(transform @ HostInput::Rms(_)) => {
                return transform.run_host(
                    self.projection.as_ref(),
                    inputs,
                    outputs,
                    ctx,
                    &self.layouts,
                );
            }
            Some(HostInput::Attention(_) | HostInput::Heads(_)) => inputs.get(2),
            _ => inputs.last(),
        };
        let (Some(residual), [out]) = (residual, outputs) else {
            return Err(error(
                "projection residual expects a skip input and one output",
            ));
        };
        let vals = skip(residual, out)?;
        let child = ctx.for_workspace(ctx.workspace());
        if let Some(transform) = &self.transform {
            transform.run_host(
                self.projection.as_ref(),
                inputs,
                std::slice::from_mut(out),
                child,
                &self.layouts,
            )?;
        } else {
            self.projection.execute_in_context(
                &inputs[..inputs.len() - 1],
                std::slice::from_mut(out),
                child,
            )?;
        }
        norm::publish(post, out, vals, None, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, TensorData, WeightRef, static_shape};
    #[test]
    fn only_fold_private_equal_shape_residuals() {
        for linear in [false, true] {
            for (exposed, extra, broadcast) in [
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (false, false, false),
            ] {
                let mut g = Graph::new();
                g.set_opset_import("", 23);
                g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
                let x = g.create_value(DataType::Float32, static_shape([2, 32]));
                g.add_input(x);
                let skip = g.create_value(
                    DataType::Float32,
                    static_shape([if broadcast { 1 } else { 2 }, 32]),
                );
                g.add_input(skip);
                let w = g.create_value(DataType::Uint8, static_shape([32, 1, 18]));
                g.set_initializer(
                    w,
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Uint8,
                        vec![32, 1, 18],
                        vec![0; 32 * 18],
                    ))),
                );
                let y = g.create_value(DataType::Float32, static_shape([2, 32]));
                let id = g.insert_node(
                    Node::new(
                        NodeId(0),
                        if linear {
                            "BlockQuantizedMatMul"
                        } else {
                            "BlockQuantizedSwiGLU"
                        },
                        if linear {
                            vec![Some(x), Some(w)]
                        } else {
                            vec![Some(x), Some(w), Some(w), Some(w)]
                        },
                        vec![y],
                    )
                    .with_domain(nxrt_ir::RUNTIME_DOMAIN),
                );
                if exposed {
                    g.add_output(y);
                }
                for _ in 0..=usize::from(extra) {
                    let z = g.create_value(DataType::Float32, static_shape([2, 32]));
                    g.insert_node(Node::new(
                        NodeId(0),
                        "Add",
                        vec![Some(skip), Some(y)],
                        vec![z],
                    ));
                    g.add_output(z);
                }
                Fuse {
                    profile: Profile {
                        linear_prefill: linear,
                        ..super::super::tests::profile()
                    },
                    packed: None,
                    direct_normalization: true,
                }
                .run(&mut g, &PassContext::new())
                .unwrap();
                let fused = !(exposed || extra || broadcast);
                assert_eq!(
                    g.node(id).op_type == if linear { LINEAR } else { OP },
                    fused
                );
                if fused {
                    assert_eq!(g.node(id).inputs()[if linear { 2 } else { 4 }], Some(skip));
                    assert_eq!(g.node(id).outputs(), [Some(g.outputs()[0])]);
                    assert!(g.try_value(y).is_none());
                }
            }
        }
    }
    #[cfg(feature = "fusion-ablation")]
    #[test]
    fn reloaded_boundary_matches_disabled_host_path() {
        use nxrt_optimizer::ablation::Ablation;
        use nxrt_session::{InferenceSession, Tensor};
        let rule = crate::fusion::Rules::AneFusePackedProjectionBoundaries;
        for enabled in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 23);
            g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let x = g.create_named_value("x", DataType::Float32, static_shape([1, 64]));
            let skip = g.create_named_value("skip", DataType::Float32, static_shape([1, 32]));
            g.add_input(x);
            g.add_input(skip);
            let w = g.create_named_value("w", DataType::Uint8, static_shape([32, 2, 18]));
            let mut bytes = vec![0x99; 32 * 2 * 18];
            for b in bytes.chunks_exact_mut(18) {
                b[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            }
            g.set_initializer(
                w,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    vec![32, 2, 18],
                    bytes,
                ))),
            );
            let mid = g.create_named_value("mid", DataType::Float32, static_shape([1, 32]));
            let y = g.create_named_value("result", DataType::Float32, static_shape([1, 32]));
            let mut n = Node::new(
                NodeId(0),
                "BlockQuantizedMatMul",
                vec![Some(x), Some(w)],
                vec![mid],
            )
            .with_domain(nxrt_ir::RUNTIME_DOMAIN);
            n.attributes.insert("K".into(), Attribute::Int(64));
            n.attributes.insert("N".into(), Attribute::Int(32));
            n.attributes
                .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
            g.insert_node(n);
            g.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(skip), Some(mid)],
                vec![y],
            ));
            g.add_output(y);
            let mut policy = Ablation::default().observed();
            if !enabled {
                policy = policy.without_exact([rule.clone()]);
            }
            let profile = Profile {
                linear_prefill: true,
                ..super::super::tests::profile()
            };
            let provider = super::super::replay::provider(profile, policy.clone());
            for pass in provider
                .custom_passes()
                .into_iter()
                .filter(|p| p.name() == "FusePackedProjectionBoundaries")
            {
                pass.run(&mut g, &PassContext::new()).unwrap();
            }
            let counts = &policy.snapshot()[&rule];
            assert_eq!(
                (counts.changed, counts.skipped),
                if enabled { (1, 0) } else { (0, 1) }
            );
            let wire = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
            drop(provider);
            drop(policy);
            let provider = super::super::replay::reopen(profile);
            drop(g);
            let graph = nxrt_loader::load_model_ir_bytes(&wire, &Default::default()).unwrap();
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(provider.clone())
                .build()
                .unwrap();
            assert_eq!(session.graph().num_nodes(), if enabled { 1 } else { 2 });
            let x = Tensor::from_f32(&[1, 64], &[2.; 64]).unwrap();
            let residual = std::array::from_fn::<_, 32, _>(|i| i as f32);
            let skip = Tensor::from_f32(&[1, 32], &residual).unwrap();
            let out = session.run(&[("x", &x), ("skip", &skip)]).unwrap();
            assert_eq!(out[0].to_vec_f32(), residual.map(|v| 128. + v));
            assert_eq!(provider.counters().snapshot().1, 0);
        }
    }
    #[test]
    fn single_row_host_projection_excludes_boundary_inputs_from_bias_planning() -> Result<()> {
        use nxrt_ir::ValueId;
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let mut n = Node::new(
            NodeId(0),
            LINEAR,
            (0..3).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(3)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        n.attributes.insert("K".into(), Attribute::Int(64));
        n.attributes.insert("N".into(), Attribute::Int(32));
        n.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        let projection = cpu.get_kernel(&plain(&n), &[vec![1, 64], vec![32, 2, 18]], 1)?;
        let mut host = Host {
            projection,
            transform: None,
            layouts: Default::default(),
            post: None,
        };
        host.set_constant_inputs(&[false, true, false]);
        let x = [2f32; 64];
        let mut w = [0x99u8; 32 * 2 * 18];
        for block in w.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        }
        let skip = [1f32; 32];
        let mut y = [0f32; 32];
        let inputs = [
            TensorView::new(
                ep::DevicePtr(x.as_ptr().cast()),
                DataType::Float32,
                &[1, 64],
                &[64, 1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                ep::DevicePtr(w.as_ptr().cast()),
                DataType::Uint8,
                &[32, 2, 18],
                &[36, 18, 1],
                DeviceId::cpu(),
            ),
            TensorView::new(
                ep::DevicePtr(skip.as_ptr().cast()),
                DataType::Float32,
                &[1, 32],
                &[32, 1],
                DeviceId::cpu(),
            ),
        ];
        let outputs = [TensorMut::new(
            ep::DevicePtrMut(y.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 32],
            &[32, 1],
            DeviceId::cpu(),
        )];
        let metadata = inputs.map(|v| ep::TensorMetadata::new(v.dtype, v.shape, true));
        let out = [ep::OutputMetadata::from_view(&outputs[0])];
        let cached = host.workspace_requirement(&metadata, &out)?;
        assert!(matches!(cached, ep::WorkspacePreparation::Deferred));
        host.workspace_requirement_for_execution(&inputs, &outputs, &metadata, &out, Some(cached))?;
        host.discard_host_workspace_admission();

        // Reuse the same packed projection with a scale instead of a skip.
        n.op_type = norm::LINEAR.into();
        n.attributes.insert(norm::EPS.into(), Attribute::Float(0.));
        host.transform =
            norm::Norm::compile(&cpu, &n, &[vec![1, 64], vec![32, 2, 18], vec![64]], None)?
                .map(HostInput::Rms);
        let scale = [3f32; 64];
        let inputs = [
            inputs[0],
            inputs[1],
            TensorView::new(
                ep::DevicePtr(scale.as_ptr().cast()),
                DataType::Float32,
                &[64],
                &[1],
                DeviceId::cpu(),
            ),
        ];
        let metadata = inputs.map(|v| ep::TensorMetadata::new(v.dtype, v.shape, true));
        let mut outputs = outputs;
        let cached = host.workspace_requirement(&metadata, &out)?;
        assert!(matches!(cached, ep::WorkspacePreparation::Deferred));
        let prep = host.workspace_requirement_for_execution(
            &inputs,
            &outputs,
            &metadata,
            &out,
            Some(cached),
        )?;
        let mut storage = Vec::<u8>::new();
        let resolved = prep.resolve_execution(
            &host,
            &inputs,
            cpu.synchronous_host_workspace()
                .map(|s| s.execution_proof()),
            ep::WorkspaceTightFloor::Unresolved,
            |request| -> Result<_> {
                let req = match request {
                    ep::WorkspaceAdmissionRequest::Fit(req) => req,
                    ep::WorkspaceAdmissionRequest::Upgrade { minimum, .. } => minimum.requirement(),
                    ep::WorkspaceAdmissionRequest::Tight(_) => unreachable!(),
                };
                let bytes = req.capacity.minimum() as usize;
                assert!(bytes >= 64 * 4);
                storage.resize(bytes + req.alignment, 0);
                let ptr = storage.as_mut_ptr();
                Ok(Some(ep::WorkspaceView::new(
                    ep::DevicePtrMut(ptr.wrapping_add(ptr.align_offset(req.alignment)).cast()),
                    bytes,
                )))
            },
        )?;
        host.execute_in_context(
            &inputs,
            &mut outputs,
            ep::resources::KernelExecutionContext::new(resolved.view(), None),
        )?;
        assert_eq!(y, [192.; 32]);
        Ok(())
    }

    #[test]
    fn contraction_rounds_before_the_skip_and_preserves_tile_guards() -> Result<()> {
        let a = [1., -1., 1. / 16384., -0., 65504., -2., 3., 4.];
        let b = [
            1. / 2048.,
            -3. / 2048.,
            -1. / 16777216.,
            -0.,
            32.,
            2.,
            0.,
            0.,
        ];
        let mut skip = [0.25; 12];
        skip[4] = -1.;
        #[repr(align(4))]
        struct Storage([u8; 50]);
        let mut storage = Storage([0x55; 50]);
        let buf = &mut storage.0;
        let mut y = TensorMut::new(
            ep::DevicePtrMut(buf[1..].as_mut_ptr().cast()),
            DataType::Float32,
            &[12],
            &[1],
            DeviceId::cpu(),
        );
        assert!(contract(&mut y, 5, &a, &b, None).is_err());
        assert!(contract(&mut y, 0, &a, &b[..4], None).is_err());
        assert!(contract(&mut y, 0, &a, &b, Some(&skip[..8])).is_err());
        assert!(contract(&mut y, 0, &a[..3], &b[..3], None).is_err());
        let mut reduced = a;
        assert!(reduce_in_place(&mut reduced, &b[..4]).is_err());
        reduce_in_place(&mut reduced, &b)?;
        for residual in [None, Some(&skip[..])] {
            contract(&mut y, 4, &a, &b, residual)?;
            assert_eq!(buf[..17], [0x55; 17]);
            assert_eq!(buf[49], 0x55);
            for i in 0..8 {
                let sum = f16::from_f32(a[i] + b[i]).to_f32();
                assert_eq!(reduced[i].to_bits(), sum.to_bits());
                let expected = residual.map_or(sum, |s| s[4 + i] + sum);
                let offset = 17 + 4 * i;
                let got = f32::from_ne_bytes(buf[offset..offset + 4].try_into().unwrap());
                assert_eq!(got.to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_publication_respects_offsets_and_rejects_aliases() -> Result<()> {
        let mut data = [-10.0f32, 1., 2., 3., 4., -10.];
        let shape = [2, 2];
        let strides = [2, 1];
        let ptr = data.as_mut_ptr().cast();
        let mut y = TensorMut::new(
            ep::DevicePtrMut(ptr),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(4);
        let x = TensorView::new(
            ep::DevicePtr(ptr),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        assert!(skip(&x, &y).is_err());
        let residual = [1., 2., 3., 4.];
        assert!(add(&mut y, &residual, Some((3, &[8., 9.]))).is_err());
        add(&mut y, &residual, Some((2, &[8., 9.])))?;
        assert_eq!(data, [-10., 1., 2., 11., 13., -10.]);
        add(&mut y, &residual, None)?;
        assert_eq!(data, [-10., 2., 4., 14., 17., -10.]);
        Ok(())
    }
}
