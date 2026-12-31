//! Shape-specialized control-flow bodies and their scoped invocation.
use super::*;

#[cfg(test)]
impl CompiledChildPlan {
    pub(super) fn direct(&self) -> &Executor {
        let ChildProgram::Direct(exec) = &self.program else {
            panic!("expected direct child")
        };
        exec
    }
}

impl ChildProgram {
    fn set_trace_context(&mut self, trace: TraceContext) {
        match self {
            Self::Direct(exec) => exec.set_trace_context(trace),
            Self::Routed(plan) => plan.set_trace_context(trace),
        }
    }

    fn set_release_dead_values(&mut self, enabled: bool) {
        match self {
            Self::Direct(exec) => exec.set_release_dead_values(enabled),
            Self::Routed(plan) => plan.set_release_dead_values(enabled),
        }
    }

    fn invoke(
        &mut self,
        inputs: &[(&str, &Tensor)],
        scope: &ChildCaptureScope<'_>,
        workspace: Option<ParentWorkspaces<'_>>,
    ) -> Result<Vec<Tensor>> {
        match self {
            Self::Direct(exec) => match workspace {
                Some(parent) => ChildWorkspaceLoan::new(exec, parent)?.run(inputs, scope),
                None => exec.run_with_capture_scope(inputs, scope),
            },
            Self::Routed(plan) if scope.scoped.is_empty() => {
                plan.run(RegionInputs::Tensors(inputs))
            }
            Self::Routed(plan) => run_scoped_child(plan.as_mut(), inputs, scope),
        }
    }
}

// Keep lexical loans scoped to this invocation. The cached program only
// retains the compiled schedule, never the caller's addresses.
fn run_scoped_child(
    plan: &mut dyn RoutedChild,
    inputs: &[(&str, &Tensor)],
    scope: &ChildCaptureScope<'_>,
) -> Result<Vec<Tensor>> {
    let mut buffers = SmallVec::<_, 4>::new();
    for (name, value) in scope.scoped {
        if nxrt_ir::checked_expected_bytes(value.dtype, &value.shape) != Some(value.len)
            || !value.device.is_host_accessible()
            || value
                .strides
                .as_ref()
                .is_some_and(|s| !nxrt_ir::is_contiguous(&value.shape, s))
            || value.fixed_stride_shape.is_some()
        {
            return Err(RuntimeError::UnsupportedModel {
                reason: format!(
                    "routed child capture '{name}' needs contiguous Host storage. Materialize the capture before invoking the body"
                ),
            });
        }
        buffers.push((name, value, value.readable_buffer()?));
    }
    let mut feeds = SmallVec::<_, 8>::new();
    for &(name, input) in inputs {
        feeds.push((name, input.borrow_host()?));
    }
    for (name, value, buffer) in &buffers {
        // SAFETY: the scoped parent lends initialized contiguous Host input
        // bytes until the synchronous call returns. The view cannot escape.
        let bytes = unsafe { crate::tensor::host_bytes(buffer) };
        feeds.push((
            name.as_str(),
            crate::HostTensorRef::new(value.dtype, &value.shape, bytes)?,
        ));
    }
    plan.run(RegionInputs::ScopedHost(&feeds))
}

impl ChildExecutor {
    /// Create the reusable wrapper for a loaded subgraph body.
    ///
    /// `body.inputs` and `body.outputs` are the loader-preserved ordered formal
    /// signature. Producer-less named values that are neither formals nor local
    /// initializers are lexical captures and are bound from `outer_scope`.
    pub(super) fn new(
        name: impl Into<String>,
        mut body: Graph,
        inherited_opsets: HashMap<String, u64>,
        context: Arc<ChildBuildContext>,
        node_state_scope: Arc<NodeStateScope>,
    ) -> Result<Self> {
        // GraphProto inherits the enclosing model's imports. Every shape
        // specialization starts from a clone of this template.
        body.set_opset_imports(inherited_opsets);
        let name = name.into();
        let formal_names = body
            .inputs()
            .iter()
            .map(|&vid| {
                body.value(vid).name.clone().ok_or_else(|| {
                    RuntimeError::Internal(format!(
                        "subgraph '{name}' has an unnamed formal input value#{}",
                        vid.0
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut capture_names = body.required_outer_names().into_iter().collect::<Vec<_>>();
        capture_names.sort();
        let input_names = formal_names
            .iter()
            .chain(capture_names.iter())
            .cloned()
            .collect();

        Ok(Self {
            context,
            name,
            template: body,
            formal_names,
            capture_names,
            input_names,
            node_state_scope,
            compiled: Vec::new(),
            builds: 0,
            runs: 0,
            trace: TraceContext::noop(),
            release_dead_values: false,
        })
    }

    pub fn stats(&self) -> ChildExecutorStats {
        ChildExecutorStats {
            builds: self.builds,
            runs: self.runs,
        }
    }

    /// Attach the shared trace context, propagating it to every already-compiled
    /// child plan and to plans compiled later.
    pub fn set_trace_context(&mut self, trace: TraceContext) {
        for plan in &mut self.compiled {
            plan.program.set_trace_context(trace.clone());
        }
        self.trace = trace;
    }

    /// Mirror of [`Self::set_trace_context`] for dead-value release: applied to
    /// already-compiled child plans and remembered for plans compiled later.
    pub fn set_release_dead_values(&mut self, enabled: bool) {
        for plan in &mut self.compiled {
            plan.program.set_release_dead_values(enabled);
        }
        self.release_dead_values = enabled;
    }

    pub(super) fn compile(&self, externals: Vec<ChildInputSignature>) -> Result<CompiledChildPlan> {
        let mut graph = self.template.clone();

        let mut body_names = graph
            .values()
            .iter()
            .filter_map(|(vid, value)| value.name.clone().map(|name| (name, vid)))
            .collect::<HashMap<_, _>>();

        // Direct captures become required graph inputs. Local inline
        // initializers stay in `graph.initializers`, preserving their scope.
        for (index, name) in self.capture_names.iter().enumerate() {
            let vid = if let Some(&vid) = body_names.get(name) {
                vid
            } else {
                // A descendant may capture an ancestor name without any direct
                // read in this scope. Materialize its lexical binding here so
                // the whole graph offered to the provider is closed over it.
                let tensor = &externals[self.formal_names.len() + index];
                let vid = graph.create_named_value(
                    name,
                    tensor.dtype,
                    tensor.shape.iter().map(|&dim| Dim::Static(dim)).collect(),
                );
                body_names.insert(name.clone(), vid);
                vid
            };
            if !graph.inputs().contains(&vid) {
                graph.add_input(vid);
            }
        }

        for (name, tensor) in self.input_names.iter().zip(&externals) {
            let vid = *body_names.get(name).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "subgraph '{}' is missing bound input '{name}'",
                    self.name
                ))
            })?;
            let mut value = graph.value_mut(vid);
            value.set_tensor_facts(
                tensor.dtype,
                tensor.shape.iter().map(|&dim| Dim::Static(dim)).collect(),
            );
        }

        // Seeded formal/capture shapes let inference resolve the body once.
        // Truly data-dependent outputs remain on Executor's JIT shape path.
        let registry = InferenceRegistry::native_runtime_registry();
        registry.infer_graph(
            &mut graph,
            self.template.opset_imports(),
            MergePolicy::Permissive,
        )?;

        Ok(CompiledChildPlan {
            program: {
                let context = &self.context;
                let mut exec = context.compiler.compile(ChildBuildRequest {
                    graph,
                    weights: context.weights.clone(),
                    ep: context.ep.clone(),
                    fallback_ep: context.fallback_ep.clone(),
                    node_state_scope: Arc::clone(&self.node_state_scope),
                    execution_resources: context.execution_resources.clone(),
                    load_limits: context.load_limits,
                    shared_weights: context.shared_weights.clone(),
                })?;
                exec.set_trace_context(self.trace.clone());
                exec.set_release_dead_values(self.release_dead_values);
                exec
            },
            signature: externals,
        })
    }

    /// Execute the body with formal inputs in declared order and lexical values
    /// supplied by name. A cached plan is reused for matching dtype/shapes.
    #[cfg(test)]
    pub fn run(
        &mut self,
        formal_inputs: &[&Tensor],
        outer_scope: &HashMap<String, Tensor>,
    ) -> Result<Vec<Tensor>> {
        self.run_with_workspace(
            formal_inputs,
            ChildCaptureScope {
                owned: outer_scope,
                scoped: &HashMap::new(),
                source: &ExternalBindings::default(),
            },
            None,
        )
    }

    fn external_metadata<'a>(
        &'a self,
        formal_inputs: &'a [&'a Tensor],
        scope: &'a ChildCaptureScope<'_>,
    ) -> impl Iterator<Item = Result<(DataType, &'a [usize])>> + 'a {
        formal_inputs
            .iter()
            .map(|tensor| Ok((tensor.dtype, tensor.shape.as_slice())))
            .chain(self.capture_names.iter().map(|name| {
                if let Some(value) = scope.scoped.get(name) {
                    Ok((value.dtype, value.shape.as_slice()))
                } else {
                    scope
                        .owned
                        .get(name)
                        .map(|tensor| (tensor.dtype, tensor.shape.as_slice()))
                        .ok_or_else(|| missing_capture_error(&self.name, name))
                }
            }))
    }

    /// Inspect borrowed metadata, most recent plan first. Only a cache miss
    /// copies shapes into the new plan's owned signature.
    pub(super) fn cached_plan_index(
        &self,
        formal_inputs: &[&Tensor],
        scope: &ChildCaptureScope<'_>,
    ) -> Result<Option<usize>> {
        for (index, compiled) in self.compiled.iter().enumerate().rev() {
            if compiled.signature.len() != formal_inputs.len() + self.capture_names.len() {
                continue;
            }
            let matches = self
                .external_metadata(formal_inputs, scope)
                .zip(&compiled.signature)
                .try_fold(true, |matches, (metadata, signature)| -> Result<bool> {
                    let (dtype, shape) = metadata?;
                    Ok(matches && signature.dtype == dtype && signature.shape == shape)
                })?;
            if matches {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    pub(super) fn run_with_workspace(
        &mut self,
        formal_inputs: &[&Tensor],
        scope: ChildCaptureScope<'_>,
        workspace: Option<ParentWorkspaces<'_>>,
    ) -> Result<Vec<Tensor>> {
        if self.formal_names.len() != formal_inputs.len() {
            return Err(RuntimeError::Internal(format!(
                "subgraph '{}' expects {} formal input(s) but {} were supplied",
                self.name,
                self.formal_names.len(),
                formal_inputs.len()
            )));
        }

        let cache_index = if let Some(index) = self.cached_plan_index(formal_inputs, &scope)? {
            let most_recent = self.compiled.len() - 1;
            if index != most_recent {
                let compiled = self.compiled.remove(index);
                self.compiled.push(compiled);
            }
            most_recent
        } else {
            let signature = self
                .external_metadata(formal_inputs, &scope)
                .map(|metadata| {
                    metadata.map(|(dtype, shape)| ChildInputSignature {
                        dtype,
                        shape: shape.to_vec(),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let compiled = self.compile(signature)?;
            if self.compiled.len() == CHILD_EXECUTOR_CACHE_CAPACITY {
                self.compiled.remove(0);
            }
            self.compiled.push(compiled);
            self.builds += 1;
            self.compiled.len() - 1
        };

        self.runs += 1;
        let mut inputs: Vec<_> = self
            .formal_names
            .iter()
            .map(String::as_str)
            .zip(formal_inputs.iter().copied())
            .collect();
        for name in &self.capture_names {
            if let Some(tensor) = scope.owned.get(name) {
                inputs.push((name.as_str(), tensor));
            }
        }
        self.compiled[cache_index]
            .program
            .invoke(&inputs, &scope, workspace)
    }
}
