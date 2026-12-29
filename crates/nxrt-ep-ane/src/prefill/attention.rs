//! Cache-free self-attention. Split only independent heads, keeping
//! the entire softmax reduction on the device. Identical layers share one
//! executable and one set of ports per active lane.
use super::parallel::{Dispatch, Worker};
use super::*;
use crate::lower;
use ane::{DataType::Float32, TensorData};

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(super) struct Key {
    shape: [usize; 4],
    scale: u32,
    paired: bool,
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
    fn head_plan(
        self,
        total: usize,
        tile: usize,
        s: usize,
        d: usize,
        parallel: bool,
    ) -> (usize, bool) {
        if !parallel {
            return (tile, false);
        }
        let width = if total > tile {
            tile
        } else if tile.is_multiple_of(2) {
            tile / 2
        } else {
            return (tile, false);
        };
        let scores = s as f64 * s as f64 * width as f64;
        let compute = 4. * scores * d as f64 / (self.ane_gflops * 1000.);
        if compute > self.dispatch_us
            && self.attention_fits(scores, d, 16. * width as f64 * s as f64 * d as f64)
        {
            (width, true)
        } else {
            (tile, false)
        }
    }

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

pub(super) struct Banks {
    first: Arc<Bank>,
    peer: Option<(Bank, Arc<Mutex<Worker>>)>,
}

struct Bank {
    ports: Ports<3>,
    result: TensorData,
}

struct Attention {
    bank: Arc<Mutex<Banks>>,
    shape: [usize; 4],
    heads: usize,
    counters: Arc<Counters>,
}

impl Profile {
    pub(super) fn attention_plan(
        self,
        n: &Node,
        shapes: &[Vec<usize>],
        parallel: bool,
    ) -> Option<(Key, [usize; 4])> {
        let [q, k, v] = shapes else { return None };
        let &[1, h, s, d] = q.as_slice() else {
            return None;
        };
        let p = self;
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
            return None;
        }
        let scores = s as f64 * s as f64;
        let bytes = 16. * s as f64 * d as f64;
        let per_head = bytes + 2. * scores;
        let cap = h.min((p.max_program_bytes as f64 / per_head) as usize);
        let heads = (1..=cap).rev().find(|g| h.is_multiple_of(*g))?;
        if !p.attention_fits(scores * heads as f64, d, bytes * heads as f64) {
            return None;
        }
        // Split a resident tile only when each half pays for another dispatch.
        // Otherwise use existing independent tiles, including a serial odd tail.
        let (heads, paired) = p.head_plan(h, heads, s, d, parallel);
        let scale = n
            .attr("scale")
            .and_then(Attribute::as_float)
            .unwrap_or_else(|| 1. / (d as f32).sqrt());
        let key = Key {
            paired,
            shape: [1, heads, s, d],
            scale: scale.to_bits(),
        };
        Some((key, [1, h, s, d]))
    }
}

impl Key {
    pub(super) fn programs(self) -> usize {
        1 + usize::from(self.paired)
    }
}

impl MixedPrecisionProvider {
    pub(super) fn attention_kernel(
        &self,
        n: &Node,
        shapes: &[Vec<usize>],
    ) -> Result<Option<Box<dyn Kernel>>> {
        let Some((key, shape)) = self.profile.attention_plan(n, shapes, self.parallel) else {
            return Ok(None);
        };
        let Key {
            paired,
            shape: [_, heads, _, _],
            ..
        } = key;
        let mut cache = self
            .programs
            .lock()
            .map_err(|_| error("ANE cache poisoned. Reload the model"))?;
        let bank = match cache.attention.get(&key).and_then(std::sync::Weak::upgrade) {
            Some(bank) => bank,
            None => {
                let first = Arc::new(Bank::new(key)?);
                let peer = if paired {
                    // LoadedProgram serializes evaluate. Load a separate program.
                    let worker = cache.worker()?;
                    Some((Bank::new(key)?, worker))
                } else {
                    None
                };
                let bank = Arc::new(Mutex::new(Banks { first, peer }));
                cache.attention.retain(|_, b| b.strong_count() > 0);
                cache.attention.insert(key, Arc::downgrade(&bank));
                self.counters
                    .compiled
                    .fetch_add(key.programs(), Ordering::Relaxed);
                bank
            }
        };
        Ok(Some(Box::new(Attention {
            bank,
            shape,
            heads,
            counters: self.counters.clone(),
        })))
    }
}

impl Dispatch for Bank {
    fn run(&self) -> Result<()> {
        self.ports.run(&self.result)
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
            false,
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
        let banks = self
            .bank
            .lock()
            .map_err(|_| error("ANE attention bank poisoned. Reload the session"))?;
        let [_, h, s, d] = self.shape;
        let stage = |bank: &Bank, start: usize| -> Result<()> {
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
            Ok(())
        };
        let mut publish = |bank: &Bank, start: usize| -> Result<()> {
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
            Ok(())
        };
        // Publish in order even for strided output views. join drains both
        // submissions on error before releasing either bank for reuse.
        let Banks { first, peer } = &*banks;
        let mut tiles = (0..h).step_by(self.heads);
        while let Some(start) = tiles.next() {
            stage(first, start)?;
            if let Some((second, worker)) = peer
                && let Some(next) = tiles.next()
            {
                worker
                    .lock()
                    .map_err(|_| error("ANE attention worker poisoned. Reload the session"))?
                    .join(first, || {
                        stage(second, next)?;
                        second.run()
                    })?;
                self.counters
                    .parallel_attention_pairs
                    .fetch_add(1, Ordering::Relaxed);
                publish(first, start)?;
                publish(second, next)?;
            } else {
                first.run()?;
                publish(first, start)?;
            }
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
    #[ignore = "requires two Apple Neural Engines"]
    fn paired_head_dispatch_matches_serial() -> Result<()> {
        if crate::engine_count()?.get() < 2 {
            return Ok(());
        }
        let key = Key {
            shape: [1, 8, 2304, 64],
            scale: 0.125f32.to_bits(),
            paired: true,
        };
        let a = Arc::new(Bank::new(key)?);
        let b = Bank::new(key)?;
        let mut worker = Worker::new()?;
        for (i, bank) in [a.as_ref(), &b].into_iter().enumerate() {
            for (j, feed) in bank.ports.feeds.iter().enumerate() {
                for (k, x) in feed
                    .as_f32_slice_mut()
                    .map_err(error)?
                    .iter_mut()
                    .enumerate()
                {
                    *x = ((k * 13 + i + j) % 47) as f32 / 32. - 0.5;
                }
            }
        }
        a.run()?;
        b.run()?;
        let expected = [a.as_ref(), &b].map(|x| x.result.as_f32_slice().unwrap().to_vec());
        assert_ne!(expected[0], expected[1]);
        // Refill the second tile from a host view, as in the production handoff.
        let sources = b
            .ports
            .feeds
            .each_ref()
            .map(|x| x.as_f32_slice().unwrap().to_vec());
        let other = || -> Result<()> {
            for (feed, src) in b.ports.feeds.iter().zip(&sources) {
                feed.as_f32_slice_mut().map_err(error)?.copy_from_slice(src);
            }
            b.run()
        };
        let failure = worker
            .join(&a, || Err(error("injected staging failure")))
            .unwrap_err();
        assert!(failure.to_string().contains("injected staging failure"));
        for parallel in [false, true, true, false] {
            for bank in [a.as_ref(), &b] {
                bank.result
                    .as_f32_slice_mut()
                    .map_err(error)?
                    .fill(f32::NAN);
            }
            let mut samples = Vec::new();
            let epoch = || {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs_f64()
            };
            let begin = epoch();
            for _ in 0..64 {
                let start = std::time::Instant::now();
                if parallel {
                    worker.join(&a, other)?;
                } else {
                    a.run()?;
                    other()?;
                }
                samples.push(start.elapsed());
            }
            samples.sort_unstable();
            eprintln!(
                "paired={parallel} begin={begin} end={} mean={:?} p50={:?}",
                epoch(),
                samples.iter().sum::<std::time::Duration>() / samples.len() as u32,
                samples[32]
            );
            for (bank, reference) in [a.as_ref(), &b].into_iter().zip(&expected) {
                assert_eq!(
                    &*bank.result.as_f32_slice().map_err(error)?,
                    reference.as_slice()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn graph_target_counts_distinct_attention_programs() {
        let p = Profile {
            linear_prefill: true,
            host_gflops: 0.01,
            dispatch_us: 0.001,
            ..super::super::tests::profile()
        };
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let shape = static_shape([1, 4, 32, 24]);
        let x = g.create_value(DataType::Float32, shape.clone());
        g.add_input(x);
        for (scale, spare) in [(0.25, 6), (0.25, 6), (0.125, 4)] {
            let y = g.create_value(DataType::Float32, shape.clone());
            let mut n = Node::new(NodeId(0), "Attention", vec![Some(x); 3], vec![y]);
            n.attributes.insert("scale".into(), Attribute::Float(scale));
            g.insert_node(n);
            g.add_output(y);
            assert_eq!(
                p.parallel_plan(&g, ProjectionBudget::Target(8)),
                (spare, Default::default())
            );
        }
        let symbol = g.intern_symbol("rows");
        g.value_mut(x).set_dim(2, nxrt_ir::Dim::Symbolic(symbol));
        assert_eq!(
            p.parallel_plan(&g, ProjectionBudget::Target(8)),
            (0, Default::default())
        );
        assert_eq!(
            p.parallel_plan(&g, ProjectionBudget::Extra(8)),
            (8, Default::default())
        );
    }

    #[test]
    fn head_plan_prices_split_and_preserves_serial_fallback() {
        let p = super::super::tests::profile();
        assert_eq!(p.head_plan(8, 8, 1024, 64, false), (8, false));
        assert_eq!(p.head_plan(8, 8, 128, 64, true), (8, false));
        assert_eq!(p.head_plan(8, 8, 1024, 64, true), (4, true));
        assert_eq!(p.head_plan(9, 9, 1024, 64, true), (9, false));
        assert_eq!(p.head_plan(12, 4, 1024, 64, true), (4, true));
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn attention_splits_only_heads_and_reuses_bindings() -> Result<()> {
        for heads in [4, 6] {
            check_heads(heads)?;
        }
        Ok(())
    }

    fn check_heads(heads: usize) -> Result<()> {
        let row = heads * 24;
        let len = row * 32;
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let shape = [1, heads, 32, 24];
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
                dispatch_us: 0.001,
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
        let _host = make(&[1, heads, 3, 24])?;
        let kernels = [make(&shape)?, make(&shape)?];
        let strides = [len as i64, 24, row as i64, 1];
        let dense = [len as i64, 768, 24, 1];
        let zeros = vec![0f32; len];
        let q = TensorView::new(
            ep::DevicePtr(zeros.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &dense,
            DeviceId::cpu(),
        );
        for (index, kernel) in kernels.iter().enumerate() {
            let mut v = vec![0f32; len + 1];
            for (i, x) in v[1..].iter_mut().enumerate() {
                *x = (index * 128 + i % row + i / row) as f32;
            }
            let view = TensorView::new(
                ep::DevicePtr(v.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            let mut out = vec![f32::NAN; len + 2];
            let result = TensorMut::new(
                ep::DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            kernel.execute(&[q, q, view], &mut [result])?;
            assert!(out[0].is_nan() && out[len + 1].is_nan());
            for (i, &value) in out[1..len + 1].iter().enumerate() {
                assert_eq!(value, (index * 128 + i % row) as f32 + 15.5);
            }
        }
        assert_eq!(ep.counters.attention_calls(), 2);
        let parallel = usize::from(crate::engine_count()?.get() > 1);
        assert_eq!(ep.counters.parallel_attention_pairs(), 2 * parallel);
        assert_eq!(ep.counters.snapshot().0, 1 + parallel);
        assert_eq!(ep.counters.snapshot().1, heads);
        Ok(())
    }
}
