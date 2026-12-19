//! Cache-free self-attention. Split only independent heads, keeping
//! the entire softmax reduction on the device. Identical layers share one
//! executable and one set of ports per provider.
use super::*;
use crate::lower;
use ane::{DataType::Float32, TensorData};

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(super) struct Key {
    shape: [usize; 4],
    scale: u32,
}

pub(super) fn candidate(g: &Graph, n: &Node) -> bool {
    n.is_default_domain()
        && n.op_type == "Attention"
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
        && matches!(g.effective_opset(n), Some(23..=29))
        && matches!(n.inputs(), [Some(_), Some(_), Some(_)])
        && matches!(n.outputs(), [Some(_)])
        && n.input_values()
            .chain(n.output_values())
            .all(|id| g.value(id).dtype() == DataType::Float32)
        && n.attributes.iter().all(|(k, v)| match k.as_str() {
            "scale" => v.as_float().is_some_and(|x| {
                x.is_finite() && x > 0. && x <= 65504. && f16::from_f32(x) != f16::ZERO
            }),
            "is_causal" => v.as_int() == Some(0),
            _ => false,
        })
}

// A synchronous run borrows the destination from the caller. This lets
// the same binding logic serve both a private result and a downstream bank.
pub(super) struct Ports<const N: usize> {
    program: ane::Executable,
    pub(super) feeds: [TensorData; N],
    order: [usize; N],
    pub(super) output: ane::TensorSpec,
}
impl<const N: usize> Ports<N> {
    pub(super) fn compile(g: &ane::Graph, ports: [ane::Tensor; N], z: ane::Tensor) -> Result<Self> {
        let program = g.compile(&[z], &[], None).map_err(|e| {
            error(format!(
                "compiling ANE attention to {:?}: {e}. Check the device or use host attention for these shapes",
                z.shape()
            ))
        })?;
        let mut order = [0; N];
        let invalid = || {
            error(format!(
                "expected {N} independent ANE attention inputs. Check the compiled signature"
            ))
        };
        if program.feed_tensors().len() != N {
            return Err(invalid());
        }
        for (i, t) in program.feed_tensors().iter().enumerate() {
            order[i] = ports.iter().position(|x| x == t).ok_or_else(invalid)?;
        }
        let feeds = ports
            .into_iter()
            .map(|x| program.input(x).map_err(error)?.allocate().map_err(error))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| invalid())?;
        let output = program.output(z).map_err(error)?.clone();
        Ok(Self {
            program,
            feeds,
            order,
            output,
        })
    }
    pub(super) fn run(&self, dst: &TensorData) -> Result<()> {
        let inputs = self.order.map(|i| &self.feeds[i]);
        self.program.run(&inputs, Some(&[dst]), None).map_err(|e| {
            error(format!(
                "ANE attention into IOSurface {:?} failed: {e}. Check the device and input layouts",
                dst.shape()
            ))
        })?;
        Ok(())
    }
}

impl Profile {
    // Price one complete softmax domain, including the actual surface traffic.
    pub(super) fn attention_fits(self, scores: f64, d: usize, bytes: f64) -> bool {
        let ops = 4. * scores * d as f64;
        let host = ops / (self.host_gflops * 1000.);
        let device = self.dispatch_us
            + ops / (self.ane_gflops * 1000.)
            + bytes / (self.staging_gb_s * 1000.);
        device < host && bytes + scores * 2. <= self.max_program_bytes as f64
    }
}

pub(super) struct Bank {
    ports: Ports<3>,
    result: TensorData,
}

struct Attention {
    bank: Arc<Mutex<Bank>>,
    shape: [usize; 4],
    heads: usize,
    counters: Arc<Counters>,
}

impl MixedPrecisionProvider {
    pub(super) fn attention_kernel(
        &self,
        n: &Node,
        shapes: &[Vec<usize>],
    ) -> Result<Option<Box<dyn Kernel>>> {
        let [q, k, v] = shapes else { return Ok(None) };
        let &[1, h, s, d] = q.as_slice() else {
            return Ok(None);
        };
        let p = self.profile;
        if q != k
            || q != v
            || h == 0
            || d == 0
            || s < p.min_rows.get().max(2)
            || s > i32::MAX as usize
            || d > MAX_CHANNELS
            || h > MAX_CHANNELS
            || !s.is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
        {
            return Ok(None);
        }
        let scores = s as f64 * s as f64;
        let bytes = 16. * s as f64 * d as f64;
        let per_head = bytes + 2. * scores;
        let cap = h.min((p.max_program_bytes as f64 / per_head) as usize);
        let Some(heads) = (1..=cap).rev().find(|g| h.is_multiple_of(*g)) else {
            return Ok(None);
        };
        if !p.attention_fits(scores * heads as f64, d, bytes * heads as f64) {
            return Ok(None);
        }
        let scale = n
            .attr("scale")
            .and_then(Attribute::as_float)
            .unwrap_or_else(|| 1. / (d as f32).sqrt());
        let key = Key {
            shape: [1, heads, s, d],
            scale: scale.to_bits(),
        };
        let mut cache = self
            .programs
            .lock()
            .map_err(|_| error("ANE cache poisoned. Reload the model"))?;
        let bank = match cache.attention.get(&key).and_then(std::sync::Weak::upgrade) {
            Some(bank) => bank,
            None => {
                let bank = Arc::new(Mutex::new(Bank::new(key)?));
                cache.attention.retain(|_, b| b.strong_count() > 0);
                cache.attention.insert(key, Arc::downgrade(&bank));
                self.counters.compiled.fetch_add(1, Ordering::Relaxed);
                bank
            }
        };
        Ok(Some(Box::new(Attention {
            bank,
            shape: [1, h, s, d],
            heads,
            counters: self.counters.clone(),
        })))
    }
}

impl Bank {
    fn new(key: Key) -> Result<Self> {
        let [_, h, s, d] = key.shape;
        let g = ane::Graph::new();
        // A logical head width may not be an aligned IOSurface row.
        let lane = Float32.aligned_row_stride(1);
        let layout = if d.is_multiple_of(lane) {
            [1, h, s, d]
        } else {
            [h, s / lane, d, lane]
        };
        let port = || g.placeholder(layout, Float32).map_err(error);
        let ports = [port()?, port()?, port()?];
        let [q, k, v] = ports.map(|x| g.reshape(&x, key.shape).map_err(error));
        let z = lower::attention(
            &g,
            &q?,
            &k?,
            &v?,
            Some(f32::from_bits(key.scale)),
            lower::Mask::None,
        )?;
        let z = g.reshape(&z, layout).map_err(error)?;
        let ports = Ports::compile(&g, ports, z)?;
        let result = ports.output.allocate().map_err(error)?;
        Ok(Self { ports, result })
    }
}

impl Kernel for Attention {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            error(format!(
                "expected host FP32 attention Q/K/V and output {:?}. Recompile for changed dimensions",
                self.shape
            ))
        };
        let [y] = outputs else { return Err(invalid()) };
        if inputs.len() != 3
            || y.shape != self.shape
            || y.dtype != DataType::Float32
            || y.is_absent()
        {
            return Err(invalid());
        }
        host::validate_host_output("ANE attention", y)?;
        for x in inputs {
            x.validate()?;
            if x.shape != self.shape
                || x.dtype != DataType::Float32
                || !x.device.is_host_accessible()
            {
                return Err(invalid());
            }
        }
        let bank = self
            .bank
            .lock()
            .map_err(|_| error("ANE attention bank poisoned. Reload the session"))?;
        let [_, h, s, d] = self.shape;
        for start in (0..h).step_by(self.heads) {
            for (x, feed) in inputs.iter().zip(&bank.ports.feeds) {
                let mut dst = feed.as_f32_slice_mut().map_err(error)?;
                if x.is_contiguous() {
                    dst.copy_from_slice(
                        &host::contiguous_f32_slice(x)?
                            [start * s * d..(start + self.heads) * s * d],
                    );
                } else {
                    for (row, out) in dst.chunks_exact_mut(d).enumerate() {
                        let offset =
                            host::elem_offset(x.strides, &[0, start + row / s, row % s, 0]);
                        // SAFETY: each coordinate lies in the validated input view.
                        // The private surface cannot alias the input. Copy bytes
                        // for unaligned head rows and handle arbitrary inner strides.
                        unsafe {
                            let src = x.data_ptr::<f32>().offset(offset);
                            if x.strides[3] == 1 {
                                std::ptr::copy_nonoverlapping(
                                    src.cast::<u8>(),
                                    out.as_mut_ptr().cast::<u8>(),
                                    d * 4,
                                );
                            } else {
                                for (i, value) in out.iter_mut().enumerate() {
                                    *value = src
                                        .offset(i as isize * x.strides[3] as isize)
                                        .read_unaligned();
                                }
                            }
                        }
                    }
                }
            }
            bank.ports.run(&bank.result)?;
            let shape = [1, self.heads, s, d];
            let offset = host::elem_offset(y.strides, &[0, start, 0, 0]);
            // SAFETY: start is an in-bounds head of the validated output.
            let ptr = unsafe { y.data_ptr_mut::<f32>().offset(offset) };
            let mut tile = TensorMut::new(
                ep::DevicePtrMut(ptr.cast()),
                DataType::Float32,
                &shape,
                y.strides,
                y.device,
            );
            host::write_dense_f32(&mut tile, &bank.result.as_f32_slice().map_err(error)?)?;
            self.counters.calls.fetch_add(1, Ordering::Relaxed);
            self.counters
                .staged_bytes
                .fetch_add(16 * self.heads * s * d, Ordering::Relaxed);
        }
        self.counters
            .attention_calls
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, static_shape};

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn attention_splits_only_heads_and_reuses_bindings() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let shape = [1, 4, 32, 24];
        let ports = [0; 3].map(|_| {
            let id = g.create_value(DataType::Float32, static_shape(shape));
            g.add_input(id);
            Some(id)
        });
        let y = g.create_value(DataType::Float32, static_shape(shape));
        let mut n = Node::new(NodeId(0), "Attention", ports.to_vec(), vec![y]);
        n.attributes.insert("scale".into(), Attribute::Float(0.25));
        let id = g.insert_node(n);
        g.add_output(y);
        let n = g.node(id);
        let cpu = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
        let ep = MixedPrecisionProvider::new(
            cpu,
            Profile {
                linear_prefill: true,
                host_gflops: 0.01,
                // Enough for two heads per dispatch.
                max_program_bytes: 2 * (16 * 32 * 24 + 2 * 32 * 32),
                ..super::super::tests::profile()
            },
        )?;
        assert!(ep.claim_graph(&g)?.contains(&id));
        let make = |shape: &[usize]| {
            ep.get_graph_kernel(
                ep::GraphKernelRequest {
                    graph: &g,
                    node: n,
                    inputs: n.inputs(),
                    scope: ep::GraphKernelScope::Unscoped,
                    initializer_resolver: None,
                    execution_resources: None,
                },
                &vec![shape.to_vec(); 3],
                24,
            )
        };
        // A non-aligned unprofitable specialization must resolve to a
        // host Attention kernel even when this graph was already claimed.
        let _host = make(&[1, 4, 3, 24])?;
        let kernels = [make(&shape)?, make(&shape)?];
        let strides = [3072, 24, 96, 1];
        let dense = [3072, 768, 24, 1];
        let zeros = vec![0f32; 3072];
        let q = TensorView::new(
            ep::DevicePtr(zeros.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        for (index, kernel) in kernels.iter().enumerate() {
            let mut v = vec![0f32; 3073];
            for (i, x) in v[1..].iter_mut().enumerate() {
                *x = (index * 128 + i % 96 + i / 96) as f32;
            }
            let view = TensorView::new(
                ep::DevicePtr(v.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            let mut out = vec![f32::NAN; 3074];
            let result = TensorMut::new(
                ep::DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            kernel.execute(&[q, q, view], &mut [result])?;
            assert!(out[0].is_nan() && out[3073].is_nan());
            for (i, &value) in out[1..3073].iter().enumerate() {
                assert_eq!(value, (index * 128 + i % 96) as f32 + 15.5);
            }
        }
        assert_eq!(ep.counters.attention_calls(), 2);
        assert_eq!(ep.counters.snapshot().0, 1);
        assert_eq!(ep.counters.snapshot().1, 4);
        Ok(())
    }
}
