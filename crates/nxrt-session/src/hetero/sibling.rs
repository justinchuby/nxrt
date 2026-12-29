//! Instantiate a fresh execution context from the selected region order.
use super::*;
use crate::sibling_storage::OwnedSibling;
use crate::{SessionRuntimePolicy, SiblingStoragePolicy};
use nxrt_ep_api::DeviceGraphSlot;
use nxrt_shape_inference::{InferenceRegistry, MergePolicy};

impl SessionPlan {
    pub(crate) fn verify_sibling(
        &mut self,
        policy: SessionRuntimePolicy,
        storage: Option<&SiblingStoragePolicy>,
    ) -> Result<OwnedSibling> {
        let mut sibling = OwnedSibling::build(self, storage, |primary| {
            let mut preparation = None;
            let native = primary.native_regions();
            let mut executors = smallvec::SmallVec::<Executor, 1>::with_capacity(native.len());
            RegionRouting::fold_native(
                primary.routing(),
                native,
                (),
                |(), index, original, source| {
                    // A retained claim must still describe this exact registration.
                    let offer = source.as_ref().map(|s| s.offer()).transpose()?.flatten();
                    let executor = if let Some(context) = original.try_build_verify_context()? {
                        context
                    } else if let Some(source) = source {
                        source.recompile(index, offer, &mut preparation)?
                    } else {
                        rebuild(
                            original,
                            original.graph().clone(),
                            DeviceGraphSlot::Verify,
                            policy,
                        )?
                    };
                    executors.push(executor);
                    Ok(())
                },
            )?;
            if let Some(routes) = primary.routing() {
                let routing = RegionRouting::new(
                    routes.program.clone(),
                    &executors,
                    routes.host_output_allocator.clone(),
                )?;
                Ok(Self::routed(executors, routing))
            } else {
                Ok(Self::direct(executors.pop().expect("one identity region")))
            }
        })?;
        // A direct recording pins its workspace. Projected recordings remain
        // on the execution lane, with fresh leases for warmed boundaries.
        if let Some(exec) = sibling.single_mut() {
            exec.set_pin_workspace_lane(true);
        } else if self.routing().is_some_and(|r| r.leases.warmed()) {
            sibling
                .routed_mut()
                .expect("same region layout")
                .0
                .warmup_boundaries(None)?;
        }
        Ok(sibling)
    }

    pub(crate) fn decode_inline_sibling(
        &mut self,
        policy: SessionRuntimePolicy,
        storage: Option<&SiblingStoragePolicy>,
    ) -> Result<Option<OwnedSibling>> {
        let scans = |graph: &Graph| {
            graph
                .nodes()
                .values()
                .filter(|n| n.is_default_domain() && n.op_type == "Scan")
                .count()
        };
        let before = scans(self.graph());
        if before == 0 {
            return Ok(None);
        }
        let graph = nxrt_ir::inline_single_trip_scan_bodies(self.graph());
        if scans(&graph) >= before {
            return Ok(None);
        }
        OwnedSibling::build(self, storage, |primary| {
            let selected = primary.require_persistent("decode-inline sibling")?;
            Ok(Self::direct(rebuild(
                selected,
                graph,
                DeviceGraphSlot::Primary,
                policy,
            )?))
        })
        .map(Some)
    }
}

fn rebuild(
    selected: &Executor,
    mut graph: Graph,
    role: DeviceGraphSlot,
    policy: SessionRuntimePolicy,
) -> Result<Executor> {
    let registry = InferenceRegistry::native_runtime_registry();
    let imports = graph.opset_imports().clone();
    registry.infer_graph(&mut graph, &imports, MergePolicy::Permissive)?;
    Ok(selected.rebuild_sibling(
        role,
        graph,
        crate::PreparationOptions::Fixed.pass_context(selected.weights()),
        policy.log_growing_symbols,
        &|| crate::session_build::child_compiler(policy),
    )?)
}

impl<'a> MappedRegion<'a> {
    fn offer(&self) -> Result<Option<&'a SourceRegionClaim>> {
        self.partition.selected_source_offer(
            &self.program.graph,
            &self.program.providers[&self.partition.ep],
        )
    }

    fn recompile(
        self,
        index: usize,
        offer: Option<&SourceRegionClaim>,
        preparation: &mut Option<nxrt_ir::graph_rewrite::PassContext>,
    ) -> Result<Executor> {
        let program = self.program;
        let built = match program.build.compile(
            &program.graph,
            &program.weights,
            self.partition,
            &program.providers[&self.partition.ep],
            offer,
            preparation,
        )? {
            ControlFlow::Continue(region) => region,
            ControlFlow::Break(error) => return Err(error),
        };
        if built.outputs != self.step.output_values
            || !built.inputs.iter().map(|(id, name)| (*id, name)).eq(self
                .step
                .input_feeds
                .iter()
                .map(|feed| (feed.value, &feed.name)))
        {
            return Err(SessionError::Internal(format!(
                "verify region {index} changed its ordered boundary ports. Rebuild the session with stable provider offers"
            )));
        }
        Ok(built.executor)
    }
}
