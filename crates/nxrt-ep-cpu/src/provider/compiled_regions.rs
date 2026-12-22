//! Compile-only facade for explicitly selected, in-process CPU Host regions.

use super::{CpuExecutionContext, CpuExecutionProvider};
use nxrt_ep_api::{
    EpError, ExecutionProvider, GraphKernelScope, HostRegionCompiler, Kernel, Result,
    SourceRegionClaim, TensorBodyOutputStorage, TensorBodyRequest, TensorMut, TensorView,
    abi::OrtGraphView, resources::KernelExecutionContext,
};
use nxrt_ir::{Graph, Node, NodeId, RUNTIME_DOMAIN, ValueId, graph_rewrite::InitializerResolver};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

const COMPILED_REGION: &str = "CompiledCpuRegion";

#[derive(Clone)]
pub(super) struct CompiledRegion {
    owner: Weak<CpuExecutionContext>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    body: Arc<Mutex<Box<dyn Kernel>>>,
}

impl CpuExecutionProvider {
    pub(super) fn compiled_region<'a>(&self, node: &'a Node) -> Result<Option<&'a CompiledRegion>> {
        if node.domain() != RUNTIME_DOMAIN || node.op_type != COMPILED_REGION {
            return Ok(None);
        }
        let artifact = node.runtime_artifact::<CompiledRegion>().ok_or_else(|| {
            EpError::KernelFailed("compiled CPU region has no in-process artifact; select and compile an original source region".into())
        })?;
        if !artifact.owner.ptr_eq(&Arc::downgrade(&self.context))
            || !node
                .inputs()
                .iter()
                .copied()
                .eq(artifact.inputs.iter().copied().map(Some))
            || !node
                .outputs()
                .iter()
                .copied()
                .eq(artifact.outputs.iter().copied().map(Some))
        {
            return Err(EpError::KernelFailed(
                "compiled CPU region no longer uses its original provider context or ordered ports; recompile the selected source region".into(),
            ));
        }
        Ok(Some(artifact))
    }

    pub(super) fn discover_compiled_regions(
        &self,
        graph: &Graph,
        retained: &[&[NodeId]],
    ) -> Result<Vec<SourceRegionClaim>> {
        self.region_compiler()?
            .claim_host_regions(graph, self.compiler_leaf()?.as_ref(), retained)
    }

    fn region_compiler(&self) -> Result<&dyn nxrt_ep_api::GraphKernelCompiler> {
        if self.expert_target.is_some() {
            return Err(EpError::KernelFailed(
                "compile-only CPU Host regions do not admit routed expert providers; keep explicit expert placement on the ordinary CPU executor".into(),
            ));
        }
        self.graph_compiler
            .as_deref()
            .filter(|_| self.compile_host_regions)
            .ok_or_else(|| EpError::KernelFailed(
                "CPU Host region compilation is not configured; install an in-process graph compiler on the compile-only CPU facade".into(),
            ))
    }
}

impl HostRegionCompiler for CpuExecutionProvider {
    fn compile_selected_host_region(
        &self,
        graph: &Graph,
        claim: &SourceRegionClaim,
        initializers: &dyn InitializerResolver,
        _model_path: Option<&Path>,
        execution_resources: Option<&Arc<nxrt_ep_api::resources::ExecutionResources>>,
    ) -> Result<Node> {
        let compiler = self.region_compiler()?;
        let leaf = self.compiler_leaf()?;
        let cache = nxrt_ir::GraphViewCache::build(graph).map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot compile the selected CPU region: {error}; provide a valid source graph"
            ))
        })?;
        let view = nxrt_ir::GraphView::new(graph, &cache);
        let boundary = OrtGraphView::new(&view);
        if !boundary.closed_source_ports(claim)
            || !boundary.source_regions_are_schedulable([claim.node_ids.as_slice()])
        {
            return Err(EpError::KernelFailed(format!(
                "selected CPU region for nodes {:?} is not closed or schedulable; replan with the original CPU offers",
                claim.node_ids,
            )));
        }
        let body = compiler.compile_tensor_body(
            TensorBodyRequest {
                initializer_resolver: Some(initializers),
                execution_resources,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                scope: GraphKernelScope::Unscoped,
                graph,
                nodes: &claim.node_ids,
                inputs: &claim.input_values,
                outputs: &claim.output_values,
            },
            leaf,
        )?;
        if body.has_kernel_sized_outputs() || body.uses_workspace() {
            return Err(EpError::KernelFailed(
                "compiled CPU region requires kernel-owned outputs or a parent workspace; compile a Host body with caller-provided outputs and its own executor workspace".into(),
            ));
        }
        let mut node = Node::new(
            NodeId(0),
            COMPILED_REGION,
            claim.input_values.iter().copied().map(Some).collect(),
            claim.output_values.clone(),
        );
        node.set_domain(RUNTIME_DOMAIN);
        node.version = Some(1);
        node.device = Some(self.device_id());
        node.set_runtime_artifact(Arc::new(CompiledRegion {
            owner: Arc::downgrade(&self.context),
            inputs: claim.input_values.clone(),
            outputs: claim.output_values.clone(),
            body: Arc::new(Mutex::new(body)),
        }));
        Ok(node)
    }
}

impl Kernel for CompiledRegion {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.body
            .lock()
            .map_err(|_| EpError::KernelFailed(
                "compiled CPU region was poisoned by an earlier panic; rebuild the selected region before running it again".into(),
            ))?
            .execute_in_context(inputs, outputs, context)
    }
}
