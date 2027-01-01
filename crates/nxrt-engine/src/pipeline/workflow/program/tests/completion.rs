//! Software device with opaque addresses. Each operation returns an event
//! before its worker can finish, including on the cancellation path.
use super::*;
use nxrt_ir::{DeviceId, DeviceType, TensorLayout};
use std::sync::{
    Mutex, Weak,
    atomic::{AtomicUsize, Ordering::SeqCst},
    mpsc,
};

const PROGRAM: &str = r#"
schema_version: v3
default: compute
components:
  increment: {host: org.example.increment@1}
programs:
  compute:
    inputs:
      seed: {dtype: float32, shape: [4]}
    outputs:
      result: {dtype: float32, shape: [4]}
    body:
      - invoke:
          component: increment
          inputs: {source: seed}
          outputs: {next: middle}
      - invoke:
          component: increment
          inputs: {source: middle}
          outputs: {next: final_value}
      - emit: {value: final_value, output: result}
"#;

fn device() -> DeviceId {
    DeviceId::new(DeviceType::Custom(71), 0)
}

#[derive(Clone, Default)]
struct Queue {
    compiler: Option<Arc<dyn DeviceCompiler>>,
    last: Arc<Mutex<Weak<[f32; 4]>>>,
    submitted: Arc<AtomicUsize>,
    drained: Arc<AtomicUsize>,
    cancellations: Arc<AtomicUsize>,
    fail_at: usize,
}

impl Queue {
    fn tensor(&self, values: [f32; 4]) -> Tensor {
        let memory = Arc::new(values);
        *self.last.lock().unwrap() = Arc::downgrade(&memory);
        // SAFETY: the custom device stores four immutable f32s in this Arc.
        // The tensor owns the guard and the buffer is a read-only alias.
        let buffer = unsafe {
            nxrt_ep_api::DeviceBuffer::from_borrowed_parts(
                memory.as_ptr().cast_mut().cast(),
                device(),
                size_of_val(&values),
                align_of::<f32>(),
            )
        };
        Tensor::from_borrowed_parts_with_guard(
            Arc::new(self.clone()),
            DataType::Float32,
            vec![4],
            TensorLayout::contiguous(),
            buffer,
            Box::new(memory),
        )
    }
    fn runtime(&self) -> Result<ProgramRuntime> {
        let mut registry = StepRegistry::default();
        registry.register("org.example.increment@1", Arc::new(self.clone()))?;
        let doc = parse(PROGRAM, Limits::default())?;
        let allocator = graph("Add")?.host_tensor_allocator()?;
        registry
            .resolve(&doc)
            .bind(doc, Names::new(), Names::new(), Names::new(), allocator)
    }
}
impl StepProvider for Queue {
    fn resolve(&self, _: &Parameters) -> Outcome<StepCandidate> {
        let ty = tensor_type(DataType::Float32, &static_shape([4]))?;
        let queue = self.clone();
        Ok(StepCandidate {
            signature: Signature {
                inputs: [("source".into(), ty.clone())].into(),
                outputs: [("next".into(), ty)].into(),
                ..Default::default()
            },
            prepare: Box::new(move |_| Ok(Box::new(queue.clone()))),
        })
    }
}
struct Pending {
    queue: Queue,
    start: mpsc::Sender<()>,
    task: std::thread::JoinHandle<[f32; 4]>,
}
impl StepEvent for Pending {
    fn wait(self: Box<Self>, cancelled: &dyn Fn() -> bool) -> Result<Vec<Tensor>> {
        if cancelled() {
            self.queue.cancellations.fetch_add(1, SeqCst);
        }
        self.start.send(())?;
        let values = self
            .task
            .join()
            .expect("software device lost the input lease");
        let index = self.queue.drained.fetch_add(1, SeqCst) + 1;
        ensure!(
            index != self.queue.fail_at,
            "device completion failed at {index}"
        );
        // Simulate a device which completes even if cancellation was requested.
        Ok(vec![self.queue.tensor(values)])
    }
}
impl PreparedStep for Queue {
    fn device_operation(&self) -> Option<DeviceOperation> {
        Some(DeviceOperation {
            compiler: self.compiler.clone()?,
            operation: 1,
        })
    }

    fn accepts_input(&self, port: &str, input: &Tensor) -> bool {
        port == "source"
            && input.device() == device()
            && self.last.lock().unwrap().as_ptr().cast() == input.device_ptr()
    }
    fn invoke(
        &self,
        _: &HostTensorAllocator,
        inputs: &[(&str, &Tensor)],
        _: &dyn Fn() -> bool,
    ) -> Result<StepCompletion> {
        let input = inputs[0].1;
        assert!(input.try_as_host_bytes().is_err());
        let owner = self.last.lock().unwrap().clone();
        assert_eq!(input.device_ptr(), owner.as_ptr().cast());
        let (start, rx) = mpsc::channel();
        let task = std::thread::spawn(move || {
            rx.recv().unwrap();
            let data = owner.upgrade().expect("input released before completion");
            data.map(|x| x + 1.)
        });
        self.submitted.fetch_add(1, SeqCst);
        Ok(StepCompletion::Pending(Box::new(Pending {
            queue: self.clone(),
            start,
            task,
        })))
    }
}

#[test]
fn pending_device_results_feed_the_next_step_without_host_staging() -> Result<()> {
    let queue = Queue::default();
    let mut runtime = queue.runtime()?;
    let args = [("seed".into(), queue.tensor([1.; 4]))].into();
    let output = runtime.run(
        "compute",
        args,
        Budget {
            bytes: 48,
            ..BUDGET
        },
        &|| false,
    )?;
    assert_eq!(queue.drained.load(SeqCst), 2);
    assert_eq!(output.values["result"].device(), device());
    let last = queue.last.lock().unwrap().clone();
    assert_eq!(*last.upgrade().unwrap(), [3.; 4]);
    drop(output);
    assert!(last.upgrade().is_none());
    Ok(())
}
#[test]
fn drain_after_cancellation_and_reject_invalid_device_arguments() -> Result<()> {
    let queue = Queue::default();
    let mut runtime = queue.runtime()?;
    let run = |rt: &mut ProgramRuntime, t: Tensor, cancel: &dyn Fn() -> bool| {
        rt.run("compute", [("seed".into(), t)].into(), BUDGET, cancel)
    };
    let error = run(&mut runtime, Tensor::from_f32(&[4], &[0.; 4])?, &|| false)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("transfer explicitly"));
    let alien = Queue::default().tensor([1.; 4]);
    let error = run(&mut runtime, alien, &|| false).err().unwrap();
    assert!(format!("{error:#}").contains("transfer explicitly"));
    let mut malformed = queue.tensor([1.; 4]);
    malformed.shape[0] = 5;
    let err = run(&mut runtime, malformed, &|| false).err().unwrap();
    assert!(format!("{err:#}").contains("initialized bytes"));
    assert_eq!(queue.submitted.load(SeqCst), 0);
    let input = queue.tensor([2.; 4]);
    let err = run(&mut runtime, input, &|| {
        queue.submitted.load(SeqCst) > 0 && queue.drained.load(SeqCst) == 0
    })
    .err()
    .unwrap();
    assert!(format!("{err:#}").contains("cancelled"));
    assert_eq!(queue.submitted.load(SeqCst), 1);
    assert_eq!(queue.drained.load(SeqCst), 1);
    assert_eq!(queue.cancellations.load(SeqCst), 1);
    assert!(queue.last.lock().unwrap().upgrade().is_none());
    Ok(())
}

#[test]
fn late_event_failure_and_short_budget_discard_results_and_allow_retry() -> Result<()> {
    let queue = Queue {
        fail_at: 2,
        ..Default::default()
    };
    let mut runtime = queue.runtime()?;
    for (bytes, expected) in [
        (48, Some("device completion failed at 2")),
        (47, Some("byte budget")),
        (48, None),
    ] {
        let args = [("seed".into(), queue.tensor([0.; 4]))].into();
        let result = runtime.run("compute", args, Budget { bytes, ..BUDGET }, &|| false);
        if let Some(message) = expected {
            let err = result.err().unwrap();
            assert!(format!("{err:#}").contains(message), "{err:#}");
        } else {
            let committed = result?;
            assert_eq!(committed.invocations, [2]);
            assert_eq!(*queue.last.lock().unwrap().upgrade().unwrap(), [2.; 4]);
        }
        assert!(queue.last.lock().unwrap().upgrade().is_none());
    }
    assert_eq!(queue.drained.load(SeqCst), 6);
    Ok(())
}

// This provider only retires imported software-device aliases. Any automatic
// allocation, copy or synchronization would invalidate the residency proof.
mod provider {
    use super::*;
    use nxrt_ep_api::{
        DeviceBuffer, EpConfig, ExecutionProvider, Fence, Kernel, KernelMatch, Result,
    };
    use nxrt_ir::{Node, Shape};

    impl ExecutionProvider for Queue {
        fn name(&self) -> &str {
            "software-queue"
        }
        fn device_id(&self) -> DeviceId {
            device()
        }
        fn device_type(&self) -> DeviceType {
            device().device_type
        }
        fn initialize(&mut self, _: &EpConfig) -> Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _: &Node,
            _: u64,
            _: &[Shape],
            _: &[DataType],
            _: &[TensorLayout],
        ) -> KernelMatch {
            unreachable!()
        }
        fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
            unreachable!()
        }
        fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
            unreachable!()
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
            assert_eq!(buffer.device(), device());
            assert!(buffer.is_borrowed());
            Ok(())
        }
        fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
            unreachable!()
        }
        fn copy_async(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<Fence> {
            unreachable!()
        }
        fn sync(&self) -> Result<()> {
            unreachable!()
        }
    }
}

mod control;
