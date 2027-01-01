//! Whole-program placement for trusted, pure tensor steps.
//! Keep the checked register IR as the sole control-flow representation.
use super::*;
use nxrt_ir::DeviceId;
use std::collections::BTreeMap;

/// An opaque operation binding in one compiler's namespace. Equal device
/// ordinals do not imply compatible queues, buffers, or operation tables.
pub struct DeviceOperation {
    pub compiler: Arc<dyn DeviceCompiler>,
    pub operation: u64,
}

pub trait DeviceCompiler: Send + Sync {
    /// Decline before submission if any instruction, shape, binding, control
    /// dependency or resource bound cannot be implemented exactly. The plan
    /// includes the original predicates, loop bounds and parallel carry edges.
    fn compile(
        &self,
        plan: &TypedPlan,
        operations: &BTreeMap<ComponentIndex, u64>,
    ) -> Result<Option<Box<dyn DeviceExecutable>>>;
}

/// A prepared resident program. The implementation owns all intermediates,
/// including predicates and induction variables. It must check logical
/// instruction and byte limits before operations, preserve simultaneous
/// assignment and return only after draining work, including on errors.
/// Cancellation discards the entire candidate. Inputs remain borrowed until
/// completion. No fallback or replay is permitted once execution starts.
pub trait DeviceExecutable: Send + Sync {
    fn device(&self) -> DeviceId;
    /// A provider may expose the complete program's materialized boundary
    /// on Host while retaining all intermediate registers on the device.
    fn output_device(&self) -> DeviceId {
        self.device()
    }
    /// Check actual ownership, layout and all dynamic input constraints.
    /// An incompatible request can still use normal instruction dispatch.
    fn accepts(&self, registers: &[Option<Arc<Tensor>>]) -> bool;
    /// Inputs, defaults, constants and presence flags are already charged.
    fn run(
        &self,
        registers: &[Option<Arc<Tensor>>],
        remaining: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<DeviceResult>;
}

pub struct DeviceResult {
    /// Materialized outputs in plan order, on the declared output device.
    pub outputs: Vec<Arc<Tensor>>,
    pub calls: BTreeMap<ComponentIndex, usize>,
    /// Logical costs of the executed path, including loop ticks and indices.
    pub instructions: usize,
    pub bytes: usize,
}

impl ProgramRuntime {
    /// Prepare an optional resident execution of an entire pure program.
    /// Compilation is explicit so only the requesting caller can grant an
    /// implementation visibility into all inputs. The package cannot opt in.
    pub fn prepare_device(&mut self, key: &str) -> Result<bool> {
        let plan = self.resolved.program(key)?;

        let program = &self.resolved.declaration().document().programs[key];
        if program.publication != Publication::CommitOnly
            || program
                .outputs
                .values()
                .any(|o| o.family != Family::Materialized || o.optional)
        {
            return Ok(false);
        }
        if plan.components.iter().all(|id| {
            matches!(
                &self.bindings[id.0],
                Some(Bound {
                    target: Target::Tensor(_),
                    ..
                })
            )
        }) {
            return Ok(self.device_programs.contains_key(key));
        }
        let mut compiler = None;
        let mut operations = BTreeMap::new();
        for &id in &plan.components {
            let Some(Bound {
                target: Target::Host(host),
                ..
            }) = &self.bindings[id.0]
            else {
                return Ok(false);
            };
            // StepBindings already excludes effects, state and defaults.
            host.check()?;
            let Some(op) = host.step.device_operation() else {
                return Ok(false);
            };
            if !Arc::ptr_eq(
                compiler.get_or_insert_with(|| op.compiler.clone()),
                &op.compiler,
            ) {
                return Ok(false);
            }
            operations.insert(id, op.operation);
        }
        if self.device_programs.contains_key(key) {
            return Ok(true);
        }
        let Some(compiler) = compiler else {
            return Ok(false);
        };
        let Some(executable) = compiler.compile(plan, &operations)? else {
            return Ok(false);
        };
        ensure!(
            executable.device() != DeviceId::cpu(),
            "programs.{key}: resident execution needs a device owner"
        );
        self.device_programs.insert(key.to_owned(), executable);
        Ok(true)
    }
}
