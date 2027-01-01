//! A software queue with opaque input/output buffers and one submission for
//! a branch and a bounded loop. Refuse any unrecognized register wiring.
use super::*;
use std::collections::BTreeMap;

const ROLLOUT: &str = r#"
schema_version: v3
default: compute
components:
  increment: {host: org.example.increment@1}
programs:
  compute:
    inputs:
      seed: {dtype: float32, shape: [4]}
      limit: {dtype: int64, shape: []}
      enabled: {dtype: bool, shape: []}
    outputs:
      result: {dtype: float32, shape: [4]}
    body:
      - loop:
          setup:
            - branch:
                when: enabled
                then: []
                else: []
                results: {count: [limit, 0]}
          limit: count
          while: true
          carry:
            x: {initial: seed, next: y}
          body:
            - invoke:
                component: increment
                inputs: {source: x}
                outputs: {next: y}
      - emit: {value: x, output: result}
"#;

struct Compiler(Queue, Option<std::path::PathBuf>);
struct Executable {
    probe: Option<std::path::PathBuf>,
    queue: Queue,
    seed: Register,
    enabled: Register,
    limit: Register,
    component: ComponentIndex,
}
impl DeviceCompiler for Compiler {
    fn compile(
        &self,
        plan: &TypedPlan,
        ops: &BTreeMap<ComponentIndex, u64>,
    ) -> Result<Option<Box<dyn DeviceExecutable>>> {
        let [
            Instruction::Loop {
                setup,
                limit,
                condition,
                index: None,
                carry,
                body,
                ..
            },
            Instruction::Emit {
                mode: Mode::Replace,
                output: 0,
                value: Some(result),
                ..
            },
        ] = plan.body.as_slice()
        else {
            return Ok(None);
        };
        let [
            Instruction::Branch {
                predicate,
                yes,
                no,
                results,
            },
        ] = setup.as_slice()
        else {
            return Ok(None);
        };
        let [(count, steps, zero)] = results.as_slice() else {
            return Ok(None);
        };
        let [edge] = carry.as_slice() else {
            return Ok(None);
        };
        let [
            Instruction::Invoke {
                component,
                inputs,
                outputs,
            },
        ] = body.as_slice()
        else {
            return Ok(None);
        };
        if !yes.is_empty()
            || !no.is_empty()
            || count != limit
            || edge.bound.is_some()
            || edge.dest != *result
            || inputs != &[Some(edge.dest)]
            || outputs != &[edge.next]
            || ops.get(component) != Some(&1)
            || !plan
                .fills
                .iter()
                .any(|(r, v)| r == zero && matches!(v, Scalar::Number(n) if n.as_i64()==Some(0)))
            || !plan
                .fills
                .iter()
                .any(|(r, v)| r == condition && matches!(v, Scalar::Boolean(true)))
        {
            return Ok(None);
        }
        Ok(Some(Box::new(Executable {
            probe: self.1.clone(),
            queue: self.0.clone(),
            seed: edge.initial,
            enabled: *predicate,
            limit: *steps,
            component: *component,
        })))
    }
}
impl DeviceExecutable for Executable {
    fn device(&self) -> DeviceId {
        device()
    }
    fn accepts(&self, regs: &[Option<Arc<Tensor>>]) -> bool {
        regs[self.seed.0]
            .as_deref()
            .is_some_and(|x| self.queue.accepts_input("source", x))
            && [self.enabled, self.limit].into_iter().all(|r| {
                regs[r.0]
                    .as_ref()
                    .is_some_and(|t| t.device().is_host_accessible())
            })
    }
    fn run(
        &self,
        regs: &[Option<Arc<Tensor>>],
        budget: Budget,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<DeviceResult> {
        let enabled = values::predicate(regs[self.enabled.0].as_ref().unwrap())?;
        let limit = values::count(regs[self.limit.0].as_ref().unwrap())?;
        let seed = self.queue.last.lock().unwrap().upgrade().unwrap();
        self.queue.submitted.fetch_add(1, SeqCst);
        let probe = self.probe.clone();
        let work = std::thread::spawn(move || -> Result<_> {
            if let Some(path) = probe {
                ensure!(budget.instructions >= 3, "instruction budget exceeded");
                let bound = ((budget.instructions - 3) / 2).min(budget.bytes / 16);
                let output = std::process::Command::new(path)
                    .arg(u8::from(enabled).to_string())
                    .arg(u32::try_from(limit)?.to_string())
                    .arg(u32::try_from(bound)?.to_string())
                    .args(seed.map(|v| v.to_string()))
                    .output()?;
                ensure!(
                    output.status.success(),
                    "Metal probe failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let mut fields = std::str::from_utf8(&output.stdout)?.split_whitespace();
                let n = fields
                    .next()
                    .context("missing iteration count")?
                    .parse::<u32>()?;
                ensure!(n != u32::MAX, "Metal probe exceeded its budget");
                let mut values = [0.; 4];
                for x in &mut values {
                    *x = fields.next().context("missing result lane")?.parse()?;
                }
                return Ok((n as usize, values));
            }
            let n = if enabled { limit } else { 0 };
            ensure!(
                budget.instructions >= 3 && n <= (budget.instructions - 3) / 2,
                "instruction budget exceeded"
            );
            ensure!(n <= budget.bytes / 16, "byte budget exceeded");
            let mut x = *seed;
            for _ in 0..n {
                x = x.map(|v| v + 1.);
            }
            Ok((n, x))
        });
        let finished = work.join().unwrap();
        self.queue.drained.fetch_add(1, SeqCst);
        ensure!(!cancelled(), "cancelled while executing resident program");
        let (n, x) = finished?;
        Ok(DeviceResult {
            outputs: vec![Arc::new(self.queue.tensor(x))],
            calls: [(self.component, n)].into(),
            instructions: 3 + 2 * n,
            bytes: 16 * n,
        })
    }
}
fn setup(probe: Option<std::path::PathBuf>) -> Result<(Queue, ProgramRuntime, StepRegistry)> {
    let mut queue = Queue::default();
    queue.compiler = Some(Arc::new(Compiler(queue.clone(), probe)));
    let mut registry = StepRegistry::default();
    registry.register("org.example.increment@1", Arc::new(queue.clone()))?;
    let doc = parse(ROLLOUT, Limits::default())?;
    let runtime = registry.resolve(&doc).bind(
        doc,
        Names::new(),
        Names::new(),
        Names::new(),
        HostTensorAllocator::standalone(),
    )?;
    Ok((queue, runtime, registry))
}
fn args(q: &Queue, enabled: bool, n: i64) -> Result<Names<Tensor>> {
    Ok([
        ("seed".into(), q.tensor([2.; 4])),
        ("limit".into(), Tensor::from_i64(&[], &[n])?),
        (
            "enabled".into(),
            Tensor::from_raw(DataType::Bool, vec![], &[enabled as u8])?,
        ),
    ]
    .into())
}
#[test]
fn resident_control_preserves_costs_lease_and_single_submission() -> Result<()> {
    let (queue, mut rt, mut registry) = setup(None)?;
    assert!(rt.prepare_device("compute")?);
    assert!(rt.prepare_device("compute")?);
    for (enabled, n) in [(true, 0), (false, 7), (true, 5)] {
        let count = if enabled { n as usize } else { 0 };
        for strategy in [Strategy::Reference, Strategy::Automatic] {
            rt.set_strategy(strategy);
            let before = queue.submitted.load(SeqCst);
            let output = rt.run(
                "compute",
                args(&queue, enabled, n)?,
                Budget {
                    instructions: 3 + 2 * count,
                    bytes: 34 + 16 * count,
                    events: 0,
                },
                &|| false,
            )?;
            assert_eq!(output.invocations, [count]);
            assert_eq!(
                queue.submitted.load(SeqCst) - before,
                if strategy == Strategy::Automatic {
                    1
                } else {
                    count
                }
            );
            assert_eq!(
                *queue.last.lock().unwrap().upgrade().unwrap(),
                [2. + count as f32; 4]
            );
            assert!(output.values["result"].try_as_host_bytes().is_err());
            drop(output);
            assert!(queue.last.lock().unwrap().upgrade().is_none());
        }
    }
    let before = queue.submitted.load(SeqCst);
    assert!(
        rt.run("compute", args(&queue, true, 2)?, BUDGET, &|| queue
            .submitted
            .load(SeqCst)
            > before)
            .is_err()
    );
    assert_eq!(queue.submitted.load(SeqCst), before + 1);
    assert_eq!(queue.drained.load(SeqCst), before + 1);
    for budget in [
        Budget {
            instructions: 6,
            ..BUDGET
        },
        Budget {
            bytes: 65,
            ..BUDGET
        },
    ] {
        assert!(
            rt.run("compute", args(&queue, true, 2)?, budget, &|| false)
                .is_err()
        );
        assert!(queue.last.lock().unwrap().upgrade().is_none());
    }
    rt.run("compute", args(&queue, true, 2)?, BUDGET, &|| false)?;
    registry.revoke("org.example.increment@1");
    assert!(rt.prepare_device("compute").is_err());
    assert!(
        rt.run("compute", args(&queue, true, 2)?, BUDGET, &|| false)
            .is_err()
    );
    Ok(())
}

/// The helper transfers the seed and the final result at the fixture boundary.
/// No host decisions occur between iterations. This is a correctness probe.
#[test]
#[ignore = "requires the compiled scripts/v3_control_probe.swift on a Metal host"]
fn metal_resident_control() -> Result<()> {
    let helper =
        std::env::var_os("NXRT_METAL_CONTROL_PROBE").context("supply NXRT_METAL_CONTROL_PROBE")?;
    let (queue, mut runtime, _registry) = setup(Some(helper.into()))?;
    assert!(runtime.prepare_device("compute")?);
    for (enabled, n) in [(false, 999), (true, 0), (true, 7)] {
        let result = runtime.run("compute", args(&queue, enabled, n)?, BUDGET, &|| false)?;
        let expected = if enabled { n as usize } else { 0 };
        assert_eq!(result.invocations, [expected]);
        assert_eq!(
            *queue.last.lock().unwrap().upgrade().unwrap(),
            [2. + expected as f32; 4]
        );
    }
    assert!(
        runtime
            .run("compute", args(&queue, true, 100)?, BUDGET, &|| false)
            .is_err()
    );
    Ok(())
}

#[test]
fn unrecognized_body_declines_before_any_submission() -> Result<()> {
    let (q, _, _registry) = setup(None)?;
    let mut rt = q.runtime()?;
    assert!(!rt.prepare_device("compute")?);
    assert_eq!(q.submitted.load(SeqCst), 0);
    let out = rt.run(
        "compute",
        [("seed".into(), q.tensor([0.; 4]))].into(),
        BUDGET,
        &|| false,
    )?;
    assert_eq!(out.invocations, [2]);
    assert_eq!(q.drained.load(SeqCst), 2);
    Ok(())
}
