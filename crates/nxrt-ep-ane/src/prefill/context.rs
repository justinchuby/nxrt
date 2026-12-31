//! Compose a private masked attention with the projection that consumes it.
//! Only exact single-tile projections with profitable, supported masks
//! bind a device producer. All other layouts retain the original host kernel.
mod device;
use super::*;
use nxrt_ir::{NodeId, ValueId};

pub(super) const OPSET: &str = "input_attention_opset";

pub(super) fn match_input(
    g: &Graph,
    source: ValueId,
    fused: &mut Node,
) -> Option<(NodeId, ValueId)> {
    let id = heads::private(g, source, "Attention")?;
    let n = g.node(id);
    let [Some(q), Some(k), Some(v), Some(mask)] = n.inputs() else {
        return None;
    };
    let opset = g.effective_opset(n)?;
    if !(23..=nxrt_ir::TARGET_ONNX_OPSET).contains(&opset)
        || n.attributes
            .iter()
            .any(|(key, a)| key != "is_causal" || a.as_int() != Some(0))
        || g.value(*q).shape() != g.value(source).shape()
        || g.value(*k).shape().len() != 4
        || g.value(*k).shape() != g.value(*v).shape()
        || [q, k, v]
            .iter()
            .any(|&&x| g.value(x).dtype() != DataType::Float32)
        || g.value(*mask).dtype() != DataType::Bool
    {
        return None;
    }
    fused
        .attributes
        .insert(OPSET.into(), Attribute::Int(i64::try_from(opset).ok()?));
    fused.extend_inputs([Some(*k), Some(*v), Some(*mask)]);
    Some((id, *q))
}

// The original linear projection slots stay in place. K/V and the mask
// are bound after the residual for both host and accelerator execution.
pub(super) fn split<T>(inputs: &[T], has_attention: bool) -> Result<(&[T], &[T])> {
    if !has_attention {
        return Ok((inputs, &[]));
    }
    if inputs.len() != 6 {
        return Err(error(
            "masked projection requires Q, weight, residual, K, V and mask",
        ));
    }
    Ok(inputs.split_at(3))
}

pub(super) struct Attention {
    pub layout: heads::Heads,
    device: Option<Box<device::Device>>,
    kernel: Box<dyn Kernel>,
    shape: [usize; 4],
    query: [i64; 4],
    output: [i64; 4],
}

impl Attention {
    pub fn compile(host: &dyn ExecutionProvider, n: &Node, shapes: &[Vec<usize>]) -> Result<Self> {
        let invalid = || {
            error(
                "invalid attention projection. Expected packed Q, bank, residual, K, V and boolean mask",
            )
        };
        let [x, _, _, k, v, mask] = shapes else {
            return Err(invalid());
        };
        let [b, s, width] = x.as_slice() else {
            return Err(invalid());
        };
        let heads = n
            .attr(heads::HEADS)
            .and_then(Attribute::as_int)
            .ok_or_else(invalid)?;
        let layout = heads::Heads::checked(*b, *s, *width, heads)?;
        let shape = [*b, heads as usize, *s, layout.dim];
        let version = n
            .attr(OPSET)
            .and_then(Attribute::as_int)
            .and_then(|v| u64::try_from(v).ok())
            .filter(|v| (23..=nxrt_ir::TARGET_ONNX_OPSET).contains(v))
            .ok_or_else(invalid)?;
        if k != v
            || !matches!(
                k.as_slice(),
                [batch, kv_heads, _, d]
                    if batch == b && *kv_heads > 0
                        && shape[1].is_multiple_of(*kv_heads) && *d == layout.dim
            )
        {
            return Err(invalid());
        }
        let [Some(q), _, _, Some(key), Some(value), Some(attn_mask)] = n.inputs() else {
            return Err(invalid());
        };
        let node = Node::new(
            n.id(),
            "Attention",
            vec![Some(*q), Some(*key), Some(*value), Some(*attn_mask)],
            n.output_values().collect(),
        );
        // The projection records the incoming Attention revision. Restore
        // the equivalent current node before calling the native host kernel.
        // Decline conversions that would need extra nodes or different ports.
        let inputs = [shape.to_vec(), k.clone(), v.clone(), mask.clone()];
        let bind = |node: &Node, revision| host.get_kernel(node, &inputs, revision);
        let kernel = route(&node, version, host.name(), bind, |reason| {
            Err(error(reason))
        })
        .unwrap_or_else(|| bind(&node, version))?;
        if kernel.uses_workspace() {
            return Err(error(
                "attention projection requires a workspace-free host Attention kernel",
            ));
        }
        let d = layout.dim as i64;
        let slab = (s * width) as i64;
        Ok(Self {
            device: None,
            layout,
            kernel,
            shape,
            query: [slab, *s as i64 * d, d, 1],
            output: [slab, d, *width as i64, 1],
        })
    }

    pub(super) fn specialize(
        mut self,
        shapes: &[Vec<usize>],
        profile: Profile,
        counters: &Counters,
    ) -> Result<Self> {
        self.device = device::Device::compile(&self, shapes, profile)?.map(Box::new);
        if self.device.is_some() {
            counters.compiled.fetch_add(1, Ordering::Relaxed);
        }
        Ok(self)
    }

    pub(super) fn direct(
        &self,
        x: &TensorView,
        extra: &[TensorView],
        dst: &ane::TensorData,
    ) -> Result<Option<usize>> {
        self.layout.validate(x.shape)?;
        match &self.device {
            Some(device) => device.run(x, extra, dst),
            None => Ok(None),
        }
    }

    pub fn run(&self, x: &TensorView, extra: &[TensorView], dst: ep::DevicePtrMut) -> Result<()> {
        let [k, v, mask] = extra else {
            return Err(error("attention projection requires key, value and mask"));
        };
        self.layout.validate(x.shape)?;
        if k.shape != v.shape
            || k.shape.len() != 4
            || v.shape[3] != self.layout.dim
            || k.dtype != DataType::Float32
            || v.dtype != DataType::Float32
            || mask.dtype != DataType::Bool
        {
            return Err(error(
                "attention projection needs matching rank-four F32 key and value and a boolean mask",
            ));
        }
        let q = host::contiguous_f32_slice(x)?;
        let q = TensorView::new(
            ep::DevicePtr(q.as_ptr().cast()),
            DataType::Float32,
            &self.shape,
            &self.query,
            DeviceId::cpu(),
        );
        let y = TensorMut::new(
            dst,
            DataType::Float32,
            &self.shape,
            &self.output,
            DeviceId::cpu(),
        );
        self.kernel.execute(&[q, *k, *v, *mask], &mut [y])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_attention_replays_masked_rows_for_each_saved_revision() -> Result<()> {
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let mut n = Node::new(
            NodeId(0),
            residual::LINEAR,
            (0..6).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(6)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        n.attributes.insert(heads::HEADS.into(), Attribute::Int(4));
        let shapes = [
            vec![1, 2, 32],
            vec![32, 1, 34],
            vec![1, 2, 32],
            vec![1, 4, 2, 8],
            vec![1, 4, 2, 8],
            vec![2, 2],
        ];
        let strides = shapes
            .each_ref()
            .map(|s| nxrt_ir::compute_contiguous_strides(s).unwrap());
        let input = |i: usize, p, dtype| {
            TensorView::new(
                ep::DevicePtr(p),
                dtype,
                &shapes[i],
                &strides[i],
                DeviceId::cpu(),
            )
        };
        let zeros = [0f32; 64];
        let values = std::array::from_fn::<_, 64, _>(|i| i as f32);
        let mask = [0u8, 1, 1, 0];
        let x = input(0, zeros.as_ptr().cast(), DataType::Float32);
        let k = input(3, zeros.as_ptr().cast(), DataType::Float32);
        let v = input(4, values.as_ptr().cast(), DataType::Float32);
        let m = input(5, mask.as_ptr().cast(), DataType::Bool);
        for revision in 23..=nxrt_ir::TARGET_ONNX_OPSET {
            n.attributes
                .insert(OPSET.into(), Attribute::Int(revision as i64));
            let kernel = Attention::compile(&cpu, &n, &shapes)?;
            let mut out = [f32::NAN; 64];
            kernel.run(&x, &[k, v, m], ep::DevicePtrMut(out.as_mut_ptr().cast()))?;
            for (i, &value) in out.iter().enumerate() {
                let (row, head) = (i / 32, (i / 8) % 4);
                assert_eq!(
                    value,
                    values[head * 16 + (1 - row) * 8 + i % 8],
                    "revision {revision}, index {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn context_uses_input_surface_only_when_all_rows_fit() -> Result<()> {
        // Identity Q8 projection. Select alternating KV positions so an
        // incorrect transpose or reuse of the previous tile is observable.
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::new().unwrap();
        let mut bytes = vec![0u8; 32 * 34];
        for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            block[2 + i] = 1;
        }
        let bank = nxrt_ir::TensorBytes::from(bytes);
        let shared = Arc::new(SharedProgram {
            exact_prefill: None,
            banks: Arc::new([bank.clone()]),
            surfaces: Some(Arc::default()),
            compiled: Arc::default(),
            programs: Default::default(),
            pairing: None,
            tile: 64,
            blockwise: false,
            decode: false,
        });
        let mut n = Node::new(
            NodeId(0),
            residual::LINEAR,
            (0..6).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(6)],
        );
        n.attributes.insert(heads::HEADS.into(), Attribute::Int(4));
        n.attributes.insert(OPSET.into(), Attribute::Int(24));
        for (rows, keys) in [(64, 2), (69, 2), (37, 2), (64, 16)] {
            let shapes = [
                vec![1, rows, 32],
                vec![32, 1, 34],
                vec![1, rows, 32],
                vec![1, 4, keys, 8],
                vec![1, 4, keys, 8],
                vec![rows, keys],
            ];
            let counters = Arc::<Counters>::default();
            let kernel = Projection {
                region_staging: None,
                boundary: Boundary::Attention(Attention::compile(&cpu, &n, &shapes)?.specialize(
                    &shapes,
                    Profile {
                        host_gflops: 0.01,
                        dispatch_us: 1.,
                        tile_rows: std::num::NonZeroUsize::new(64).unwrap(),
                        ..super::super::tests::profile()
                    },
                    &counters,
                )?),
                layouts: Default::default(),
                post: None,
                region: Region {
                    rows,
                    k: 32,
                    n: 32,
                    op: Operation::Linear(Format::Q8_0),
                },
                shared: shared.clone(),
                immutable: true,
                counters: counters.clone(),
            };
            let bytes = kernel
                .workspace_requirement(&[], &[])?
                .require_ready()?
                .capacity
                .minimum() as usize;
            assert_eq!(bytes, if rows > 64 { rows * 32 * 4 } else { 0 });
            let mut scratch = vec![0f32; bytes / 4];
            let workspace = (bytes != 0).then(|| {
                ep::WorkspaceView::new(ep::DevicePtrMut(scratch.as_mut_ptr().cast()), bytes)
            });
            let q = vec![0f32; rows * 32];
            let v = (0..4 * keys * 8).map(|i| i as f32).collect::<Vec<_>>();
            let mask: Vec<_> = (0..rows)
                .flat_map(|i| (0..keys).map(move |j| u8::from(j == i % 2)))
                .collect();
            let strides = shapes
                .each_ref()
                .map(|s| nxrt_ir::compute_contiguous_strides(s).unwrap());
            let input = |i: usize, p, dtype| {
                TensorView::new(
                    ep::DevicePtr(p),
                    dtype,
                    &shapes[i],
                    &strides[i],
                    DeviceId::cpu(),
                )
            };
            let x = input(0, q.as_ptr().cast(), DataType::Float32);
            let kv = input(3, v.as_ptr().cast(), DataType::Float32);
            let w = input(1, bank.as_ptr().cast(), DataType::Uint8);
            let m = input(5, mask.as_ptr().cast(), DataType::Bool);
            let mut out = vec![f32::NAN; rows * 32];
            let y = TensorMut::new(
                ep::DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shapes[0],
                &strides[0],
                DeviceId::cpu(),
            );
            kernel.execute_in_context(
                &[x, w, x, kv, kv, m],
                &mut [y],
                ep::resources::KernelExecutionContext::new(workspace, None),
            )?;
            if keys == 16 {
                assert_eq!(counters.attention_calls(), 1);
                // A fully masked row requires host semantics. It must not
                // submit a second device attention request or keep stale data.
                let zeros = vec![0u8; mask.len()];
                let invalid = input(5, zeros.as_ptr().cast(), DataType::Bool);
                let Boundary::Attention(attention) = &kernel.boundary else {
                    unreachable!()
                };
                let dst = ane::TensorData::with_type([rows, 32], ane::DataType::Float32)
                    .map_err(error)?;
                assert!(attention.direct(&x, &[kv, kv, invalid], &dst)?.is_none());
                assert_eq!(
                    counters.staged_bytes(),
                    (q.len() + 2 * v.len() + mask.len()) * 4
                );
            } else {
                assert_eq!(counters.attention_calls(), 0);
                assert_eq!(counters.staged_bytes(), bytes);
            }
            for (i, row) in out.chunks_exact(32).enumerate() {
                for (h, head) in row.chunks_exact(8).enumerate() {
                    let start = (keys * h + i % 2) * 8;
                    assert_eq!(head, &v[start..start + 8]);
                }
            }
        }
        Ok(())
    }
}
