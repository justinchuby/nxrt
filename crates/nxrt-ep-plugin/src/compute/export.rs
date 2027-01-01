use super::*;

impl ExportedComputeInfo {
    /// Reject an unrelated callback before downcasting the base C record.
    /// Callback equality is a cross-check, not proof of allocation provenance.
    ///
    /// # Safety
    /// A non-null pointer must identify a live compute-info. When its callback
    /// is this image's compute_execute, the full exported record must be live,
    /// shared and immutable for the returned lifetime.
    pub unsafe fn from_callback<'a>(info: *const ort::OrtNodeComputeInfo) -> Option<&'a Self> {
        let base = unsafe { info.as_ref()? };
        type Compute = unsafe extern "C" fn(
            *mut ort::OrtNodeComputeInfo,
            *mut c_void,
            *mut ort::OrtKernelContext,
        ) -> *mut ort::OrtStatus;
        if !std::ptr::fn_addr_eq(base.Compute?, compute_execute as Compute) {
            return None;
        }
        // SAFETY: the repr(C) base is the first field of this image's record.
        Some(unsafe { &*info.cast::<Self>() })
    }

    pub(super) fn ordered_device_kernel(
        &self,
        resolve: impl FnOnce() -> Option<std::num::NonZeroUsize>,
    ) -> Option<&dyn nxrt_ep_api::kernel::OrderedDeviceKernel> {
        if self.host_accessible {
            return None;
        }
        let kernel = self.entries.first()?.kernel.ordered_device_dispatch()?;
        if !self.direct_device_entry_is_scratch_free()
            || !self.entries[0].kernel.mapped_input_slots().is_empty()
        {
            return None;
        }
        kernel.orders_on(resolve()?).then_some(kernel)
    }

    pub(super) fn orders_device_dispatch_on(&self, native_stream: std::num::NonZeroUsize) -> bool {
        self.ordered_device_kernel(|| Some(native_stream)).is_some()
    }

    pub(super) fn direct_device_entry_is_scratch_free(&self) -> bool {
        let [entry] = self.entries.as_slice() else {
            return false;
        };
        !self.host_accessible
            && !self.device_recording
            && !self.uses_state_scratch
            && self.semantic_state.is_ok()
            && self.routing.is_none()
            && entry.input_slots.len() == entry.num_inputs
            && entry.input_slots.iter().all(Option::is_some)
            && entry.absent_output_slots.is_empty()
            && matches!(
                entry.shape_inference,
                ShapeInference::StaticOutputs(_) | ShapeInference::SameAsInput(_)
            )
            && !entry.kernel.uses_workspace()
    }

    pub(crate) fn configure_fixed_device_capture(&mut self, graph: &nxrt_ir::Graph) {
        if self.direct_device_entry_is_scratch_free()
            && graph.inputs().iter().chain(graph.outputs()).all(|&id| {
                graph
                    .value(id)
                    .tensor_shape()
                    .is_some_and(|shape| shape.iter().all(|dim| dim.is_static()))
            })
        {
            self.entries[0].kernel.enable_fixed_device_graph();
        }
    }

    /// Check the compiled Device path and exact warmed backend kernel.
    #[doc(hidden)]
    pub fn supports_fixed_device_graph_on(&self, native_stream: std::num::NonZeroUsize) -> bool {
        self.orders_device_dispatch_on(native_stream)
            && self.entries[0].kernel.supports_fixed_device_graph()
    }

    /// Count the entire routed scratch boundary of the aggregate plan.
    #[doc(hidden)]
    pub fn replay_scratch_count(&self) -> Option<usize> {
        let routing = self.routing.as_ref()?;
        self.device_recording
            .then_some(routing.num_intermediate_buffers)
    }

    /// Certify just the closed paired recurrent + packed FFN route. This is
    /// deliberately not an allowance for arbitrary variable Buffer sinks.
    #[doc(hidden)]
    pub fn recurrent_ffn_route(&self) -> Option<RecurrentFfnRouteV1> {
        let [_, paired, _, _, _, _, _, _] = self.entries.as_slice() else {
            return None;
        };
        let certificate = paired.kernel.device_recording()?.recurrent_ffn_route()?;
        if !self.device_recording
            || self
                .entries
                .iter()
                .any(|e| e.kernel.device_recording().is_none())
        {
            return None;
        }
        let routing = self.routing.as_ref()?;
        if routing.num_intermediate_buffers != RecurrentFfnRouteV1::ROUTED {
            return None;
        }
        use NodeInputSource::{Buffer as B, Ort as I, Weight as W};
        use NodeOutputSink::{Buffer as D, Ort as O};
        let [pre, rec, post, gate, up, mix, down, end] = routing.input_sources.as_slice() else {
            return None;
        };
        let (
            [I(0), W(pre_scale)],
            [B(0), I(1), I(2), W(q), W(b), W(o), recurrent @ ..],
            [I(0), B(1), W(post_scale)],
            [B(3), W(g)],
            [B(3), W(u)],
            [B(4), B(5)],
            [B(6), W(d)],
            [B(2), B(7), W(end_scale)],
        ) = (
            pre.as_slice(),
            rec.as_slice(),
            post.as_slice(),
            gate.as_slice(),
            up.as_slice(),
            mix.as_slice(),
            down.as_slice(),
            end.as_slice(),
        )
        else {
            return None;
        };
        if recurrent.iter().any(|value| !matches!(value, W(_))) {
            return None;
        }
        let immutable = [pre_scale, q, b, o, post_scale, g, u, d, end_scale];
        if immutable
            .iter()
            .enumerate()
            .any(|(i, id)| immutable[..i].contains(id))
        {
            return None;
        }
        let [pre, rec, post, gate, up, mix, down, end] = routing.output_sinks.as_slice() else {
            return None;
        };
        if !matches!(
            (
                pre.as_slice(),
                rec.as_slice(),
                post.as_slice(),
                gate.as_slice(),
                up.as_slice(),
                mix.as_slice(),
                down.as_slice(),
                end.as_slice()
            ),
            (
                [D(0)],
                [D(1), O(2), O(3)],
                [D(2), D(3)],
                [D(4)],
                [D(5)],
                [D(6)],
                [D(7)],
                [O(1), O(0)]
            )
        ) || self
            .entries
            .iter()
            .zip([1, 3, 2, 1, 1, 1, 1, 2])
            .any(|(entry, count)| {
                entry.output_dtypes.len() != count
                    || entry
                        .output_dtypes
                        .iter()
                        .any(|dtype| *dtype != DataType::Float32)
            })
        {
            return None;
        }
        certificate.routed_widths()?;
        Some(certificate)
    }

    /// Certify only the exact three-port one-entry route; do not expose routing.
    #[doc(hidden)]
    pub fn paired_recurrent_route(&self) -> Option<PairedRecurrentRouteV1> {
        let [entry] = self.entries.as_slice() else {
            return None;
        };
        let routing = self.routing.as_ref()?;
        let [inputs] = routing.input_sources.as_slice() else {
            return None;
        };
        let [outputs] = routing.output_sinks.as_slice() else {
            return None;
        };
        let [
            NodeInputSource::Ort(0),
            NodeInputSource::Ort(1),
            NodeInputSource::Ort(2),
            NodeInputSource::Weight(wq),
            NodeInputSource::Weight(wb),
            NodeInputSource::Weight(wo),
            owned @ ..,
        ] = inputs.as_slice()
        else {
            return None;
        };
        if !self.device_recording
            || routing.num_intermediate_buffers != 0
            || !matches!(
                outputs.as_slice(),
                [
                    NodeOutputSink::Ort(0),
                    NodeOutputSink::Ort(1),
                    NodeOutputSink::Ort(2)
                ]
            )
            || wq == wb
            || wq == wo
            || wb == wo
            || owned
                .iter()
                .any(|source| !matches!(source, NodeInputSource::Weight(_)))
        {
            return None;
        }
        entry.kernel.device_recording()?.paired_recurrent_route()
    }

    /// A provider-certified entry whose intermediate preserves the element
    /// count of its sole public input can bind one typed scratch port.
    #[doc(hidden)]
    pub fn replay_scratch_source(
        &self,
        entry: usize,
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        if self.routing.as_ref()?.input_sources.get(entry)?.len() != 1 {
            return None;
        }
        self.replay_scratch_from_input(entry, 0, 0)
    }

    #[doc(hidden)]
    pub fn replay_scratch_from_input(
        &self,
        entry: usize,
        input: usize,
        trailing_width: usize,
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let routing = self.routing.as_ref()?;
        match (
            routing.input_sources.get(entry)?.get(input)?,
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        ) {
            (NodeInputSource::Ort(input), [NodeOutputSink::Buffer(slot)], [dtype]) => {
                Some(nxrt_ep_api::device_recording::ReplayScratchSpec {
                    slot: *slot,
                    source_input: *input,
                    onnx_dtype: dtype.to_onnx(),
                    trailing_width,
                })
            }
            _ => None,
        }
    }

    /// Certify two ordered independently allocated results sized from one
    /// boundary input, with the other operand owned by Compile.
    #[doc(hidden)]
    pub fn replay_scratch_pair_from_weighted_input(
        &self,
        entry: usize,
        trailing_width: usize,
    ) -> Option<[nxrt_ep_api::device_recording::ReplayScratchSpec; 2]> {
        let routing = self.routing.as_ref()?;
        let (
            [NodeInputSource::Ort(input), NodeInputSource::Weight(_)],
            [
                NodeOutputSink::Buffer(first),
                NodeOutputSink::Buffer(second),
            ],
            [first_dtype, second_dtype],
        ) = (
            routing.input_sources.get(entry)?.as_slice(),
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        )
        else {
            return None;
        };
        if trailing_width == 0
            || first.checked_add(1) != Some(*second)
            || first_dtype != second_dtype
        {
            return None;
        }
        Some(
            [*first, *second].map(|slot| nxrt_ep_api::device_recording::ReplayScratchSpec {
                slot,
                source_input: *input,
                onnx_dtype: first_dtype.to_onnx(),
                trailing_width,
            }),
        )
    }

    /// Certify two outputs from equal prior scratch geometry and a Compile-owned
    /// operand. Matching boundary source IDs prove equal live leading extents.
    #[doc(hidden)]
    pub fn replay_scratch_pair_from_two_prior_and_weight(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
        trailing_width: usize,
    ) -> Option<[nxrt_ep_api::device_recording::ReplayScratchSpec; 2]> {
        let routing = self.routing.as_ref()?;
        let (
            [
                NodeInputSource::Buffer(lhs),
                NodeInputSource::Buffer(rhs),
                NodeInputSource::Weight(_),
            ],
            [
                NodeOutputSink::Buffer(first),
                NodeOutputSink::Buffer(second),
            ],
            [first_dtype, second_dtype],
        ) = (
            routing.input_sources.get(entry)?.as_slice(),
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        )
        else {
            return None;
        };
        if first_dtype != second_dtype
            || *first != prior.len()
            || first.checked_add(1) != Some(*second)
        {
            return None;
        }
        let source =
            Self::replay_equal_prior_pair(prior, [*lhs, *rhs], trailing_width, *first_dtype)?;
        Some(
            [*first, *second]
                .map(|slot| nxrt_ep_api::device_recording::ReplayScratchSpec { slot, ..source }),
        )
    }

    pub(super) fn replay_equal_prior_pair(
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
        [lhs, rhs]: [usize; 2],
        trailing_width: usize,
        dtype: DataType,
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let (a, b) = (prior.get(lhs)?, prior.get(rhs)?);
        (lhs != rhs
            && a.slot == lhs
            && b == &nxrt_ep_api::device_recording::ReplayScratchSpec { slot: rhs, ..*a }
            && trailing_width != 0
            && a.trailing_width == trailing_width
            && a.onnx_dtype == dtype.to_onnx())
        .then_some(*a)
    }

    /// Certify disjoint equal prior operands and a shape-preserving scratch
    /// result. Operator-specific operand roles are proved by the provider.
    #[doc(hidden)]
    pub fn replay_scratch_from_equal_prior_pair(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
        trailing_width: usize,
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let routing = self.routing.as_ref()?;
        let (
            [NodeInputSource::Buffer(lhs), NodeInputSource::Buffer(rhs)],
            [NodeOutputSink::Buffer(slot)],
            [dtype],
        ) = (
            routing.input_sources.get(entry)?.as_slice(),
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        )
        else {
            return None;
        };
        if *slot != prior.len() {
            return None;
        }
        let source = Self::replay_equal_prior_pair(prior, [*lhs, *rhs], trailing_width, *dtype)?;
        Some(nxrt_ep_api::device_recording::ReplayScratchSpec {
            slot: *slot,
            ..source
        })
    }

    /// Return the exact three certified source slots in compiled operand
    /// order, and a new result with the first source's shape geometry.
    #[doc(hidden)]
    pub fn replay_scratch_from_three_prior(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<(
        [nxrt_ep_api::device_recording::ReplayScratchSpec; 3],
        nxrt_ep_api::device_recording::ReplayScratchSpec,
    )> {
        let routing = self.routing.as_ref()?;
        let (
            [
                NodeInputSource::Buffer(a),
                NodeInputSource::Buffer(b),
                NodeInputSource::Buffer(c),
            ],
            [NodeOutputSink::Buffer(slot)],
            [dtype],
        ) = (
            routing.input_sources.get(entry)?.as_slice(),
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        )
        else {
            return None;
        };
        if *slot != prior.len() || a == b || a == c || b == c {
            return None;
        }
        let [Some(a), Some(b), Some(c)] = [a, b, c].map(|&index| {
            prior
                .get(index)
                .copied()
                .filter(|spec| spec.slot == index && spec.onnx_dtype == dtype.to_onnx())
        }) else {
            return None;
        };
        Some((
            [a, b, c],
            nxrt_ep_api::device_recording::ReplayScratchSpec { slot: *slot, ..a },
        ))
    }

    /// Inherit only shape geometry from a previously certified scratch slot,
    /// optionally replacing a proved appended width with a new positive width.
    /// The provider must have proved preservation of every other axis.
    #[doc(hidden)]
    pub fn replay_scratch_from_prior(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
        replacement_widths: Option<(usize, usize)>,
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let (source, NodeOutputSink::Buffer(slot)) = self.replay_weighted_prior(entry, prior)?
        else {
            return None;
        };
        if *slot != prior.len() {
            return None;
        }
        let trailing_width = match replacement_widths {
            None => source.trailing_width,
            Some((depth, width)) if depth != 0 && depth == source.trailing_width && width != 0 => {
                width
            }
            Some(_) => return None,
        };
        Some(nxrt_ep_api::device_recording::ReplayScratchSpec {
            slot: *slot,
            trailing_width,
            ..*source
        })
    }

    pub(super) fn replay_weighted_prior<'a>(
        &'a self,
        entry: usize,
        prior: &'a [nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<(
        &'a nxrt_ep_api::device_recording::ReplayScratchSpec,
        &'a NodeOutputSink,
    )> {
        let routing = self.routing.as_ref()?;
        let ([NodeInputSource::Buffer(input), NodeInputSource::Weight(_)], [sink], [dtype]) = (
            routing.input_sources.get(entry)?.as_slice(),
            routing.output_sinks.get(entry)?.as_slice(),
            self.entries.get(entry)?.output_dtypes.as_slice(),
        ) else {
            return None;
        };
        let source = prior.get(*input)?;
        (source.slot == *input && source.onnx_dtype == dtype.to_onnx()).then_some((source, sink))
    }

    /// Certify the unique boundary sink of a weighted operation that preserves
    /// the provider-proved shape. Later operands must read that same Device
    /// output, rather than a scratch copy. The provider checks carry ownership.
    #[doc(hidden)]
    pub fn replay_observable_result_from_prior(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<usize> {
        let (source, NodeOutputSink::Ort(slot)) = self.replay_weighted_prior(entry, prior)? else {
            return None;
        };
        let routing = self.routing.as_ref()?;
        let reads_slot = |source: &NodeInputSource| matches!(source, NodeInputSource::OrtOutput(index) if index == slot);
        (source.trailing_width != 0
            && !routing
                .input_sources
                .get(..=entry)?
                .iter()
                .flatten()
                .any(reads_slot)
            && routing
                .input_sources
                .get(entry + 1..)?
                .iter()
                .flatten()
                .any(reads_slot)
            && !routing.output_sinks.iter().enumerate().any(|(i, sinks)| {
                i != entry
                    && sinks
                        .iter()
                        .any(|sink| matches!(sink, NodeOutputSink::Ort(index) if index == slot))
            }))
        .then_some(*slot)
    }

    pub(super) fn replay_primary_scratch(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let NodeInputSource::Buffer(source) =
            self.routing.as_ref()?.input_sources.get(entry)?.first()?
        else {
            return None;
        };
        let spec = prior.get(*source)?;
        let dtype = self.entries.get(entry)?.output_dtypes.first()?;
        (spec.slot == *source && spec.onnx_dtype == dtype.to_onnx()).then_some(*spec)
    }

    /// Certify first-result scratch from the exact first operand's geometry.
    /// The remaining two outputs must be distinct compiled boundary carries.
    #[doc(hidden)]
    pub fn replay_scratch_before_carries(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let [
            NodeOutputSink::Buffer(slot),
            NodeOutputSink::Ort(key),
            NodeOutputSink::Ort(value),
        ] = self.routing.as_ref()?.output_sinks.get(entry)?.as_slice()
        else {
            return None;
        };
        if *slot != prior.len() || key == value {
            return None;
        }
        let source = self.replay_primary_scratch(entry, prior)?;
        Some(nxrt_ep_api::device_recording::ReplayScratchSpec {
            slot: *slot,
            ..source
        })
    }

    /// Certify the scratch source of a terminal weighted operation. Native
    /// separately requires Host disposition for all unpaired boundary results.
    #[doc(hidden)]
    pub fn replay_boundary_source_for_weighted_result(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<nxrt_ep_api::device_recording::ReplayScratchSpec> {
        let routing = self.routing.as_ref()?;
        if !matches!(
            (
                routing.input_sources.get(entry)?.as_slice(),
                routing.output_sinks.get(entry)?.as_slice()
            ),
            (
                [NodeInputSource::Buffer(_), NodeInputSource::Weight(_)],
                [NodeOutputSink::Ort(_)]
            )
        ) {
            return None;
        }
        self.replay_primary_scratch(entry, prior)
    }

    /// Certify that a weighted result has one compiled writer and no Device
    /// readers. Native separately checks the caller's Host disposition.
    #[doc(hidden)]
    pub fn replay_terminal_weighted_result(
        &self,
        entry: usize,
        prior: &[nxrt_ep_api::device_recording::ReplayScratchSpec],
    ) -> Option<(nxrt_ep_api::device_recording::ReplayScratchSpec, usize)> {
        let (source, NodeOutputSink::Ort(slot)) = self.replay_weighted_prior(entry, prior)? else {
            return None;
        };
        let routing = self.routing.as_ref()?;
        (!self.routed_output_slots.contains_key(slot)
            && !routing.output_sinks.iter().enumerate().any(|(i, sinks)| {
                i != entry
                    && sinks
                        .iter()
                        .any(|sink| matches!(sink, NodeOutputSink::Ort(index) if index == slot))
            }))
        .then_some((*source, *slot))
    }

    /// Resolve this kernel's required sealed index to the original boundary.
    /// Packed rows also require the exact Compile-owned immutable weight slot.
    #[doc(hidden)]
    pub fn replay_index_seal(
        &self,
        entry: usize,
    ) -> Option<nxrt_ep_api::device_recording::ReplayIndexSeal> {
        let mut seal = self
            .entries
            .get(entry)?
            .kernel
            .device_recording()?
            .index_seal()?;
        let [NodeInputSource::Weight(_), NodeInputSource::Ort(input)] =
            self.routing.as_ref()?.input_sources.get(entry)?.as_slice()
        else {
            return None;
        };
        if seal.input != 1 {
            return None;
        }
        seal.input = *input;
        Some(seal)
    }

    pub(super) fn replay_output_axis_index(
        &self,
        entry: usize,
    ) -> Option<nxrt_ep_api::device_recording::ReplayIndexSpec> {
        let recording = self.entries.get(entry)?.kernel.device_recording()?;
        let axis = recording.index_output_axis()?;
        if recording.index_seal().is_some() {
            return None;
        }
        let operands = self.routing.as_ref()?.input_sources.get(entry)?;
        let (NodeInputSource::OrtOutput(output), NodeInputSource::Ort(indices)) =
            (operands.get(axis.data)?, operands.get(axis.indices)?)
        else {
            return None;
        };
        Some(
            nxrt_ep_api::device_recording::ReplayIndexSpec::logical_output(
                *indices,
                axis.onnx_dtype,
                *output,
                axis.axis,
            ),
        )
    }

    /// Certify the scratch result of selecting one row from a public output.
    /// The provider proves `[1,S,W]` data and `[1]` indices, so the exact
    /// result's `W` elements are sized from the one index, not `S` or capacity.
    #[doc(hidden)]
    pub fn replay_scratch_from_observable_index(
        &self,
        entry: usize,
        next: usize,
        width: usize,
    ) -> Option<(
        nxrt_ep_api::device_recording::ReplayIndexSpec,
        nxrt_ep_api::device_recording::ReplayScratchSpec,
    )> {
        let seal = self.replay_output_axis_index(entry)?;
        let [NodeOutputSink::Buffer(slot)] =
            self.routing.as_ref()?.output_sinks.get(entry)?.as_slice()
        else {
            return None;
        };
        let [dtype] = self.entries.get(entry)?.output_dtypes.as_slice() else {
            return None;
        };
        (*slot == next && width != 0 && *dtype == DataType::Float32).then_some((
            seal,
            nxrt_ep_api::device_recording::ReplayScratchSpec {
                slot: *slot,
                source_input: seal.input,
                onnx_dtype: dtype.to_onnx(),
                trailing_width: width,
            },
        ))
    }

    /// Resolve provider-certified recurrent operand/result positions to
    /// original compiled boundary ports without interpreting operator names.
    #[doc(hidden)]
    pub fn replay_boundary_pair(
        &self,
        entry: usize,
        input: usize,
        output: usize,
    ) -> Option<(usize, usize)> {
        let routing = self.routing.as_ref()?;
        match (
            routing.input_sources.get(entry)?.get(input)?,
            routing.output_sinks.get(entry)?.get(output)?,
        ) {
            (NodeInputSource::Ort(past), NodeOutputSink::Ort(present)) => Some((*past, *present)),
            _ => None,
        }
    }

    /// Certify the fixed two-writer replacement route, not an arbitrary sink list.
    #[doc(hidden)]
    pub fn replay_recurrent_replace_ports(
        &self,
    ) -> Option<(
        nxrt_ep_api::device_recording::ReplayStatePair,
        nxrt_ep_api::device_recording::ReplayStatePair,
        usize,
        nxrt_ep_api::device_recording::ReplayScratchSpec,
    )> {
        use nxrt_ep_api::device_recording::{ReplayScratchSpec, ReplayStatePair};
        let routing = self.routing.as_ref()?;
        if self.replay_scratch_count()? != 1 {
            return None;
        }
        let [conv, readout] = self.entries.as_slice() else {
            return None;
        };
        let [conv_inputs, readout_inputs] = routing.input_sources.as_slice() else {
            return None;
        };
        let [conv_outputs, readout_outputs] = routing.output_sinks.as_slice() else {
            return None;
        };
        let (
            [
                NodeInputSource::Ort(x),
                NodeInputSource::Weight(_),
                NodeInputSource::Absent,
                NodeInputSource::Ort(history),
                conv_shape @ ..,
            ],
            [
                NodeInputSource::Buffer(0),
                NodeInputSource::Ort(decay),
                NodeInputSource::Ort(beta),
                NodeInputSource::Ort(matrix),
                readout_weights @ ..,
            ],
            [NodeOutputSink::Buffer(0), NodeOutputSink::Ort(new_history)],
            [
                NodeOutputSink::Ort(context),
                NodeOutputSink::Ort(new_matrix),
            ],
        ) = (
            conv_inputs.as_slice(),
            readout_inputs.as_slice(),
            conv_outputs.as_slice(),
            readout_outputs.as_slice(),
        )
        else {
            return None;
        };
        if conv.output_dtypes != [DataType::Float32; 2]
            || readout.output_dtypes != [DataType::Float32; 2]
            || !matches!(conv_shape, [NodeInputSource::Weight(_)])
            || !matches!(
                readout_weights,
                [NodeInputSource::Weight(_), NodeInputSource::Weight(_), ..]
            )
            || readout_weights
                .iter()
                .any(|source| !matches!(source, NodeInputSource::Weight(_)))
            || [x, decay, beta, history, matrix]
                .into_iter()
                .collect::<HashSet<_>>()
                .len()
                != 5
            || [context, new_history, new_matrix]
                .into_iter()
                .collect::<HashSet<_>>()
                .len()
                != 3
        {
            return None;
        }
        Some((
            ReplayStatePair {
                past: *history,
                present: *new_history,
            },
            ReplayStatePair {
                past: *matrix,
                present: *new_matrix,
            },
            *context,
            ReplayScratchSpec {
                slot: 0,
                source_input: *x,
                onnx_dtype: DataType::Float32.to_onnx(),
                trailing_width: 0,
            },
        ))
    }

    pub fn new(entries: Vec<CompiledKernelEntry>, provider: Option<crate::ep::EpHandle>) -> Self {
        let uses_state_scratch = entries.iter().any(|entry| {
            entry.num_inputs > SCRATCH_MAX_CAPACITY || entry.num_outputs > SCRATCH_MAX_CAPACITY
        });
        let workspace_plans = entries.iter().map(|_| WorkspacePlanCache::new()).collect();
        let workspace_context = provider
            .as_ref()
            .map_or(WorkspaceContextReader::STABLE, |origin| {
                origin.with(|ep| ep.workspace_preparation_context())
            });
        Self {
            device_recording: false,
            vtable: ort::OrtNodeComputeInfo {
                ort_version_supported: ort::ORT_API_VERSION,
                CreateState: Some(compute_create_state),
                Compute: Some(compute_execute),
                ReleaseState: Some(compute_release_state),
            },
            entries,
            semantic_state: crate::semantic_state::UNDECLARED,
            execution: Mutex::new(()),
            workspace_context,
            routing: None,
            routed_output_slots: std::collections::HashMap::new(),
            routed_retirements: (Vec::new(), Vec::new()),
            weights: crate::weights::BoundWeights::default(),
            workspace_plans,
            device_staging: None,
            host_accessible: false,
            host_pool_probe: std::sync::atomic::AtomicU32::new(0),
            provider,
            workspace_execution: None,
            constant_input_slots: Vec::new(),
            uses_state_scratch,
        }
    }

    pub(crate) fn inventory_node_run_state(&mut self) {
        self.semantic_state = if self.entries.is_empty() {
            Err("the compiled plan contains no kernel entries".into())
        } else {
            self.entries.iter_mut().enumerate().try_for_each(|(index, entry)| {
                let mut schema = None;
                let result = entry.kernel.bind_node_run_state(&mut |owner| {
                    schema = Some(owner.portable_schema());
                    owner
                });
                result.map_err(|error| {
                    format!("compiled kernel {index} could not inventory its node state: {error}")
                })?;
                if let Some(schema) = schema {
                    return Err(format!(
                        "compiled kernel {index} retains node state ({schema}); no portable binding is available across this ABI"
                    )
                    .into());
                }
                Ok(())
            })
        };
    }

    /// Record which ORT boundary inputs are session-lifetime constant initializers.
    pub(crate) fn set_constant_input_slots(&mut self, slots: Vec<bool>) {
        if slots.len() > SCRATCH_MAX_CAPACITY {
            self.uses_state_scratch = true;
        }
        self.constant_input_slots = if slots.iter().any(|&flag| flag) {
            slots
        } else {
            Vec::new()
        };
    }

    /// Record whether ORT places this EP's tensors in host-accessible memory.
    ///
    /// Pass the factory's `DeviceSupport::host_accessible` — the *same* flag
    /// `CreateAllocator` branches on — so this can never disagree with where
    /// ORT actually allocates. Leaving it unset means "assume device", which
    /// is the safe direction: `Compute` then scans as it always did.
    pub fn set_host_accessible(&mut self, host_accessible: bool) {
        self.host_accessible = host_accessible;
    }

    /// Attach the device staging context (#982) captured at compile time from a
    /// device EP. Given a `copier`, this also reconstructs the device
    /// `OrtMemoryInfo` (from `allocator_name`, `device_type`, `vendor_id`) that
    /// serves as the fallback scratch target for all-host-input nodes. A CPU EP
    /// never calls this, so its `device_staging` stays `None`.
    pub fn set_device_staging(
        &mut self,
        copier: Arc<dyn HostToDeviceCopier>,
        allocator_name: &str,
        device_type: ort::OrtMemoryInfoDeviceType,
        vendor_id: u32,
    ) {
        let recon_mem_info = reconstruct_device_mem_info(allocator_name, device_type, vendor_id);
        self.device_staging = Some(DeviceStaging {
            copier,
            recon_mem_info,
        });
    }

    /// Attach a subgraph routing table (for multi-node fused subgraphs).
    pub fn set_routing(&mut self, routing: SubgraphRouting) {
        self.routed_output_slots.clear();
        for source in routing.input_sources.iter().flatten() {
            if let NodeInputSource::OrtOutput(index) = source {
                let slot = self.routed_output_slots.len();
                self.routed_output_slots.entry(*index).or_insert(slot);
            }
        }
        self.routed_retirements =
            retirements_per_node(&routing.input_sources, routing.num_intermediate_buffers);
        self.routing = Some(routing);
    }

    pub(crate) fn configure_device_recording(
        &mut self,
        rewritten_device: bool,
    ) -> Result<(), String> {
        if !self
            .entries
            .iter()
            .any(|entry| entry.kernel.device_recording().is_some())
        {
            return Ok(());
        }
        if !rewritten_device || self.host_accessible || self.device_staging.is_some() {
            return Err("aggregate recording requires an exclusively routed, rewritten Native Device partition with preplaced inputs; select the strict Device profile".into());
        }
        for (index, entry) in self.entries.iter().enumerate() {
            if entry.kernel.device_recording().is_none()
                || !entry.absent_output_slots.is_empty()
                || !matches!(
                    entry.shape_inference,
                    ShapeInference::GraphMetadata { .. } | ShapeInference::StaticOutputs(_)
                )
            {
                return Err(format!(
                    "compiled Device entry {index} cannot participate in aggregate recording; use only graph-recordable entries with declared outputs and metadata-only sizing"
                ));
            }
        }
        self.device_recording = true;
        Ok(())
    }

    /// Plan cache for node `idx`. `None` when the index is out of range, which
    /// a caller must treat as a hard error rather than by planning uncached:
    /// a length mismatch means the two vectors have drifted.
    pub(super) fn workspace_plan_cache(&self, idx: usize) -> Option<&WorkspacePlanCache> {
        self.workspace_plans.get(idx)
    }
}
