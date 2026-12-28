//! Adapt private IOSurface leases to the optional in-process EP profile.
use super::*;
use nxrt_ep_api::state_region::{
    CompletedFeedback, FeedbackDrain, FeedbackOutputs, FeedbackSnapshot, FeedbackSubmission,
    FixedBundleCompiler, FixedBundleFactory, FixedBundleKernel, StateSupport,
};
use nxrt_ir::state::FixedBundleFeedback;
use std::{any::Any, time::Duration};

impl FixedBundleCompiler for AneExecutionProvider {
    // Feedback admission excludes converted inputs and restored outputs.
    // Both Host transfers copy the native field bytes.
    fn supports_exact_transfer(&self) -> bool {
        true
    }

    fn probe(&self, fixed: &FixedBundleFeedback, capacity: FeedbackCapacity) -> StateSupport {
        use StateSupport::{Decline, Whole};
        let graph = &fixed.projection.graph;
        let links = &fixed.links;
        if links.is_empty() || capacity.validate().is_err() {
            return Decline("expected state links and valid bank and lane counts");
        }
        let Ok((inputs, _)) = ports(graph.inputs().len(), links.iter().map(|p| p.0), "input")
        else {
            return Decline("invalid projected feedback inputs");
        };
        let Ok((outputs, _)) = ports(graph.outputs().len(), links.iter().map(|p| p.1), "output")
        else {
            return Decline("invalid projected feedback outputs");
        };
        if state_layout(graph, links).is_err() {
            return Decline("requires identical fixed nonempty state fields");
        }
        // Projections are already opset 29. Inspect live native bindings
        // without a device compilation or IOSurface allocation.
        let Ok((plan, dtype)) = self.partition_plan(graph, &Default::default(), false) else {
            return Decline(
                "unsupported ANE partition, check shapes, inline constants and FP16 compute permission",
            );
        };
        let Ok(program) = plan.graph.program(&plan.outputs, &[surface_dtype(dtype)]) else {
            return Decline("cannot lower the entire feedback partition to one ANE program");
        };
        let mut floor = Budget {
            limit: capacity.max_buffer_bytes,
            used: 0,
        };
        let mut bound = vec![false; links.len()];
        for (feed, (_, shape, ty)) in program.feed_tensors().iter().zip(program.inputs()) {
            let Some((index, transform)) = plan.inputs.get(feed) else {
                // Dry lowering may stand in a placeholder for an inline constant.
                continue;
            };
            match inputs[*index] {
                Port::State(slot) => {
                    if transform.is_some()
                        || graph.value(graph.inputs()[*index]).dtype() != dtype
                        || std::mem::replace(&mut bound[slot], true)
                    {
                        return Decline("feedback requires one unconverted native input per field");
                    }
                }
                Port::Host(_) => {
                    let Ok(spec) = TensorSpec::new("", shape, *ty) else {
                        return Decline("invalid ANE input layout");
                    };
                    if floor.charge(&spec, capacity.lanes).is_err() {
                        return Decline("minimum input staging exceeds the feedback buffer budget");
                    }
                }
            }
        }
        if bound.contains(&false) {
            return Decline("feedback requires a live input for every state field");
        }
        for (i, (&port, (_, shape, ty))) in outputs.iter().zip(program.outputs()).enumerate() {
            if matches!(port, Port::State(_)) && restore_nan(graph, i) {
                return Decline("feedback requires a result without host restoration");
            }
            let Ok(spec) = TensorSpec::new("", shape, *ty) else {
                return Decline("invalid ANE output layout");
            };
            if floor.charge_output(&spec, port, capacity).is_err() {
                return Decline("minimum IOSurface allocation exceeds the feedback buffer budget");
            }
        }
        if super::super::probe().is_err() {
            return Decline("Apple Neural Engine unavailable");
        }
        Whole
    }

    fn prepare_movable(
        &self,
        fixed: &FixedBundleFeedback,
        capacity: FeedbackCapacity,
    ) -> Result<Option<Arc<dyn FixedBundleFactory>>> {
        let prepared = self.prepare_feedback(&fixed.projection.graph, &fixed.links, capacity)?;
        prepared.requirements(capacity, &prepared.output_specs()?)?;
        Ok(Some(prepared))
    }

    fn compile(
        &self,
        fixed: &FixedBundleFeedback,
        capacity: FeedbackCapacity,
    ) -> Result<Box<dyn FixedBundleKernel>> {
        Ok(Box::new(self.compile_feedback(
            &fixed.projection.graph,
            &fixed.links,
            capacity,
        )?))
    }
}

impl FeedbackSnapshot for AneFeedbackState {
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FeedbackSnapshot + Send>> {
        Some(self)
    }

    fn read(&self, fields: &mut [TensorMut]) -> Result<()> {
        self.read(fields)
    }
}

fn local(base: &dyn FeedbackSnapshot) -> Result<&AneFeedbackState> {
    (base as &dyn Any).downcast_ref().ok_or_else(|| {
        error("foreign feedback representation, read it back and seed this ANE plan")
    })
}

impl FixedBundleFactory for PreparedFeedback {
    fn bind(self: Arc<Self>, capacity: FeedbackCapacity) -> Result<Box<dyn FixedBundleKernel>> {
        Ok(Box::new(self.instantiate(capacity)?))
    }
}

fn compatible(grant: Option<&ResourceGrant>, funding: Option<&ResourceFunding>) -> bool {
    match (grant, funding) {
        (Some(grant), Some(funding)) => grant.shares_physical_authority(funding),
        (None, None) => true,
        _ => false,
    }
}

struct LaneOutputs {
    lane: Arc<Lane>,
    dtype: DataType,
}

impl FeedbackOutputs for LaneOutputs {
    fn read(self: Box<Self>, outputs: &mut [TensorMut]) -> Result<()> {
        self.lane.validate(outputs, self.dtype)?;
        self.lane.read(outputs)
    }
}

impl Layout {
    fn accepts_bank(
        &self,
        bank: &Bank,
        order: &FeedbackFieldOrder,
        funding: Option<&ResourceFunding>,
    ) -> bool {
        // Always prove compatibility against the original allocation.
        // A previous importer may have needed less trailing padding.
        if !compatible(bank.grant.as_ref(), funding) {
            return false;
        }
        // The allocation-time proof is positional. A permutation can
        // change both shape and padding even between sibling instances.
        if order.indices().is_none() && Arc::ptr_eq(&self.native_inputs, &bank.home.native_inputs) {
            return true;
        }
        self.dtype == bank.home.dtype
            && self.native_inputs.len() == bank.fields.len()
            && self.native_inputs.iter().enumerate().all(|(i, spec)| {
                let src = bank_index(order, i);
                self.shapes[i] == bank.home.shapes[src] && spec.validate(&bank.fields[src]).is_ok()
            })
    }
}

impl FixedBundleKernel for AneFeedback {
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FixedBundleKernel + Send>> {
        Some(self)
    }

    fn share_snapshot(
        &self,
        source: &dyn FeedbackSnapshot,
        order: &FeedbackFieldOrder,
    ) -> Option<Box<dyn FeedbackSnapshot>> {
        let source = (source as &dyn Any).downcast_ref::<AneFeedbackState>()?;
        let order = order.through(&source.order, source.bank.fields.len())?;
        self.layout
            .accepts_bank(
                &source.bank,
                &order,
                self.prepared.provider.feedback_funding.as_ref(),
            )
            .then(|| {
                Box::new(AneFeedbackState {
                    layout: self.layout.clone(),
                    bank: source.bank.clone(),
                    order,
                }) as Box<dyn FeedbackSnapshot>
            })
    }

    fn factory(&self) -> Option<Arc<dyn FixedBundleFactory>> {
        Some(self.prepared.clone())
    }
    fn storage(&self) -> FeedbackStorage {
        self.storage()
    }
    fn availability(&mut self) -> Option<FeedbackAvailability> {
        Some(self.availability())
    }
    fn seed(&mut self, fields: &[TensorView]) -> Result<Box<dyn FeedbackSnapshot>> {
        Ok(Box::new(self.seed(fields)?))
    }
    fn stage(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<Box<dyn FeedbackSnapshot>> {
        Ok(Box::new(self.stage(local(base)?, inputs, outputs)?))
    }
    fn submit_resident(
        &mut self,
        base: &dyn FeedbackSnapshot,
        outputs: &dyn FeedbackOutputs,
        indices: &[usize],
    ) -> Result<Option<Box<dyn FeedbackSubmission>>> {
        let Some(source) = (outputs as &dyn Any).downcast_ref::<LaneOutputs>() else {
            return Ok(None);
        };
        let lane = &source.lane;
        // Borrowing the only lane of this instance would leave no
        // destination for the consumer. Host delivery releases it first.
        if (self.lanes.len() == 1 && Arc::ptr_eq(lane, &self.lanes[0]))
            || indices.len() != self.prepared.input_count
            || indices.iter().any(|&i| i >= lane.outputs.len())
            || !compatible(
                lane.grant.as_ref(),
                self.prepared.provider.feedback_funding.as_ref(),
            )
        {
            return Ok(None);
        }
        for feed in &self.prepared.feeds {
            if let Port::Host(i) = self.prepared.inputs[feed.index] {
                let out = &lane.outputs[indices[i]];
                if out.restore_nan
                    || feed.transform.is_some()
                    || feed.dtype != source.dtype
                    || feed.shape != out.shape
                    || feed.spec.validate(&out.data).is_err()
                {
                    return Ok(None);
                }
            }
        }
        Ok(Some(Box::new(self.enqueue(
            local(base)?,
            Inputs::Resident(lane, indices),
            None,
        )?)))
    }

    fn submit(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
    ) -> Result<Box<dyn FeedbackSubmission>> {
        Ok(Box::new(self.submit(local(base)?, inputs)?))
    }
}

impl FeedbackDrain for PendingAneFeedback {
    fn wait_timeout(&self, timeout: Duration) -> bool {
        self.wait_timeout(timeout)
    }
    fn discard(self: Box<Self>) -> Result<()> {
        (*self).discard()
    }
}

impl FeedbackSubmission for PendingAneFeedback {
    fn finish(self: Box<Self>, outputs: &mut [TensorMut]) -> Result<Box<dyn FeedbackSnapshot>> {
        Ok(Box::new((*self).finish(outputs)?))
    }
    fn complete(self: Box<Self>) -> Result<CompletedFeedback> {
        let (state, lane) = self.into_resident()?;
        let dtype = state.layout.dtype;
        Ok(CompletedFeedback {
            state: Box::new(state),
            outputs: Box::new(LaneOutputs { lane, dtype }),
        })
    }
    fn try_into_drain(
        self: Box<Self>,
    ) -> std::result::Result<Box<dyn FeedbackDrain + Send>, Box<dyn FeedbackSubmission>> {
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_checks_every_native_stride_and_backing_extent() {
        let shape = [1, 1, 2, 16];
        let spec = TensorSpec::new("source", &shape, ane::DataType::Float16).unwrap();
        let layout = |last| Layout {
            native_inputs: Arc::from([spec.clone(), last]),
            dtype: DataType::Float16,
            shapes: vec![shape.to_vec(); 2],
        };
        let mut bank = Bank {
            exported: Default::default(),
            home: Arc::new(layout(spec.clone())),
            fields: vec![spec.allocate().unwrap(), spec.allocate().unwrap()],
            grant: None,
        };
        let target = layout(spec.clone());
        let identity = FeedbackFieldOrder::default();
        assert!(target.accepts_bank(&bank, &identity, None));
        let strided = spec.clone().with_row_stride(32).unwrap();
        assert!(!layout(strided.clone()).accepts_bank(&bank, &identity, None));
        // Even sibling instances must check remapped fields against the
        // backing. Here only field 1 satisfies the wider row stride.
        let sibling = layout(strided.clone());
        let mixed = Bank {
            exported: Default::default(),
            home: Arc::new(sibling.clone()),
            fields: vec![spec.allocate().unwrap(), strided.allocate().unwrap()],
            grant: None,
        };
        let flipped = FeedbackFieldOrder::new(vec![1, 0]).unwrap();
        assert!(sibling.accepts_bank(&mixed, &identity, None));
        assert!(!sibling.accepts_bank(&mixed, &flipped, None));
        let reordered = Layout {
            native_inputs: Arc::from([strided, spec.clone()]),
            ..sibling
        };
        assert!(reordered.accepts_bank(&mixed, &flipped, None));
        let bytes = bank.fields[1].allocation_size();
        let padded = spec
            .clone()
            .with_layout(*spec.strides(), bytes + 1)
            .unwrap();
        assert!(!layout(padded).accepts_bank(&bank, &identity, None));
        // The physical allocation may exceed the output's logical extent.
        let fits = spec.clone().with_layout(*spec.strides(), bytes).unwrap();
        assert!(layout(fits).accepts_bank(&bank, &identity, None));

        let books = funding_tests::Books::new(DeviceKey::HOST);
        assert!(!target.accepts_bank(&bank, &identity, Some(&books.funding)));
        bank.grant = Some(
            books
                .funding
                .reserve(ResourceClass::SessionWorkspace, (2 * bytes) as u64)
                .unwrap(),
        );
        assert!(!target.accepts_bank(&bank, &identity, None));
        assert!(target.accepts_bank(&bank, &identity, Some(&books.funding)));
        drop(bank);
        books.check(0);
    }
}
