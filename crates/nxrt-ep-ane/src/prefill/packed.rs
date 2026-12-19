//! Single-row projections can be bandwidth bound even when batching is unprofitable.
//! Keep the packed bytes and initializer identity across the plugin boundary.
use super::*;

use nxrt_ir::{NodeId, WeightRef, static_shape};

#[derive(Clone)]
pub struct PackedTarget {
    pub provider: Arc<dyn ExecutionProvider>,
    pub host_gb_s: f64,
    pub device_gb_s: f64,
    pub dispatch_us: f64,
    pub staging_gb_s: f64,
}
impl PackedTarget {
    pub(super) fn validate(&self) -> Result<()> {
        if [
            self.host_gb_s,
            self.device_gb_s,
            self.dispatch_us,
            self.staging_gb_s,
        ]
        .into_iter()
        .all(|x| x.is_finite() && x > 0.)
        {
            Ok(())
        } else {
            Err(error(
                "invalid packed projection profile; use positive finite GB/s and dispatch microseconds",
            ))
        }
    }
    fn prefers(&self, k: usize, n: usize, bytes: usize) -> bool {
        let cost = self.dispatch_us
            + bytes as f64 / (1000. * self.device_gb_s)
            + 4. * (k as f64 + n as f64) / (1000. * self.staging_gb_s);
        cost < bytes as f64 / (1000. * self.host_gb_s)
    }

    /// Keep the original node available to the packed peer when a single
    /// row could be selected, even if this session first runs a long prefill.
    pub(super) fn preserve_boundary(&self, g: &Graph, node: &Node) -> bool {
        let Some(weight) = node
            .inputs()
            .get(1)
            .copied()
            .flatten()
            .and_then(|id| g.initializer(id))
        else {
            return true;
        };
        bank(node, weight.dims()).is_none_or(|bank| self.prefers(bank.k, bank.n, bank.bytes))
    }

    pub(super) fn compile(
        &self,
        req: &ep::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        counters: Arc<Counters>,
    ) -> Result<Option<Box<dyn Kernel>>> {
        let Some((k, n, bytes)) = geometry(req.node, shapes) else {
            return Ok(None);
        };
        if !self.prefers(k, n, bytes) {
            return Ok(None);
        }
        let mut graph = Graph::new();
        graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let mut out = shapes[0].clone();
        out[shapes[0].len() - 1] = n;
        let x = graph.create_named_value(
            "activation",
            DataType::Float32,
            static_shape(shapes[0].iter().copied()),
        );
        let w = graph.create_named_value("weight", DataType::Uint8, static_shape([bytes]));
        let y = graph.create_named_value("result", DataType::Float32, static_shape(out));
        graph.add_input(x);
        graph.add_output(y);
        let data = retained(req, 1)?;
        if data.len() != bytes {
            return Err(error(format!(
                "packed projection expected {bytes} weight bytes, received {}",
                data.len()
            )));
        }
        graph.set_initializer(
            w,
            WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                name: None,
                dtype: DataType::Uint8,
                dims: vec![bytes],
                data,
                strings: Default::default(),
            })),
        );
        let mut op = Node::new(
            NodeId(0),
            nxrt_ir::packed_matmul::OP,
            vec![Some(x), Some(w)],
            vec![y],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes
            .insert("format".into(), req.node.attributes["format"].clone());
        op.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        let node = graph.insert_node(op);
        let kernel = self
            .provider
            .get_tensor_body_kernel(ep::TensorBodyRequest {
                initializer_resolver: None,
                execution_resources: req.execution_resources,
                scope: req.scope,
                graph: &graph,
                nodes: &[node],
                inputs: &[x],
                outputs: &[y],
                output_storage: ep::TensorBodyOutputStorage::CallerProvided,
            })?;
        Ok(Some(Box::new(PackedKernel { kernel, counters })))
    }
}
pub(super) fn candidate(g: &Graph, n: &Node) -> bool {
    n.inputs().len() == 2 && prefill_candidate(g, n)
}

pub(super) fn prefill_candidate(g: &Graph, n: &Node) -> bool {
    let [Some(x), Some(w), rest @ ..] = n.inputs() else {
        return false;
    };
    n.domain() == nxrt_ir::RUNTIME_DOMAIN
        && n.overload.is_empty()
        && (rest.is_empty() || matches!(rest, [Some(b)] if g.value(*b).dtype()==DataType::Float32))
        && epilogue(n).is_some_and(|activation| {
            activation.is_none()
                || rest.is_empty()
                || matches!(rest,[Some(b)] if g.is_constant_initializer(*b))
        })
        && n.op_type == "BlockQuantizedMatMul"
        && g.effective_opset(n) == Some(1)
        && g.is_constant_initializer(*w)
        && g.value(*x).dtype() == DataType::Float32
        && g.value(*w).dtype() == DataType::Uint8
        && matches!(n.outputs(),[Some(y)] if g.value(*y).dtype()==DataType::Float32)
}
// The peer packed decoder accepts a bare bank only. Keep activation
// semantics in the ANE program key and never drop a post-bias epilogue.
pub(super) fn epilogue(node: &Node) -> Option<Option<crate::lower::Activation>> {
    use crate::lower::Activation;
    match node.attr("epilogue").map(Attribute::as_str) {
        None | Some(Some("none")) => Some(None),
        Some(Some("gelu_tanh")) => Some(Some(Activation::GeluTanh)),
        Some(Some("gelu_erf")) => Some(Some(Activation::Gelu)),
        Some(Some("silu")) => Some(Some(Activation::Silu)),
        _ => None,
    }
}
fn geometry(node: &Node, shapes: &[Vec<usize>]) -> Option<(usize, usize, usize)> {
    let [x, w] = shapes else {
        return None;
    };
    if epilogue(node)?.is_some() {
        return None;
    }
    let Bank { k, n, bytes, .. } = bank(node, w)?;
    (activation_rows(x, k)? == 1).then_some((k, n, bytes))
}

pub(super) fn matrix(node: &Node, shapes: &[Vec<usize>]) -> Option<(usize, usize, usize, Format)> {
    let [x, w, rest @ ..] = shapes else {
        return None;
    };
    let Bank { k, n, format, .. } = bank(node, w)?;
    if node.inputs().len() != shapes.len()
        || !(rest.is_empty() || matches!(rest, [bias] if bias.as_slice()==[n]))
    {
        return None;
    }
    Some((activation_rows(x, k)?, k, n, format))
}

pub(super) fn activation_rows(x: &[usize], k: usize) -> Option<usize> {
    let (&last, prefix) = x.split_last()?;
    if last != k {
        return None;
    }
    prefix.iter().try_fold(1usize, |p, d| p.checked_mul(*d))
}

struct Bank {
    k: usize,
    n: usize,
    format: Format,
    bytes: usize,
}
fn bank(node: &Node, w: &[usize]) -> Option<Bank> {
    use nxrt_ir::packed_arithmetic::{ActivationArithmetic, is_attribute};
    if ActivationArithmetic::from_node(node).ok()? != ActivationArithmetic::Float32
        || !node.attributes.keys().all(|key| {
            is_attribute(key)
                || matches!(
                    key.as_str(),
                    "K" | "N" | "format" | "epilogue" | "_nxrt_stream_decoded_rows"
                )
        })
    {
        return None;
    }
    let k = usize::try_from(node.attr("K")?.as_int()?).ok()?;
    let n = usize::try_from(node.attr("N")?.as_int()?).ok()?;
    let format = Format::parse(node.attr("format")?.as_str()?)?;
    let (block, size) = format.block();
    if k == 0 || n == 0 || !k.is_multiple_of(block) || w != [n, k / block, size] {
        return None;
    }
    Some(Bank {
        k,
        n,
        format,
        bytes: n.checked_mul(k / block)?.checked_mul(size)?,
    })
}

struct PackedKernel {
    kernel: Box<dyn Kernel>,
    counters: Arc<Counters>,
}
impl Kernel for PackedKernel {
    fn uses_workspace(&self) -> bool {
        false
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            ep::resources::KernelExecutionContext::new(None, None),
        )
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        ctx: ep::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [x, _] = inputs else {
            return Err(error("packed projection needs activation and weight"));
        };
        // Plugin compilation captures the immutable initializer. Only bind x.
        self.kernel
            .execute_in_context(std::slice::from_ref(x), outputs, ctx)?;
        self.counters.packed_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::ValueId;

    #[test]
    #[ignore = "requires Apple Neural Engine and IOSurface access"]
    fn activated_projections_preserve_bias_order() -> Result<()> {
        use crate::lower::Activation;
        let mut row = [0u8; 34];
        row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        row[2] = 1;
        let weight = nxrt_ir::TensorBytes::from(row.repeat(32));
        let mut keys = std::collections::HashSet::new();
        for (activation, expected) in [
            (Activation::Gelu, 0.8413447),
            (Activation::GeluTanh, 0.841192),
            (Activation::Silu, 0.7310586),
        ] {
            for bias in [false, true] {
                let mut banks = vec![weight.clone()];
                if bias {
                    banks.push(nxrt_ir::TensorBytes::from(1.5f32.to_le_bytes().repeat(32)));
                }
                let r = Region {
                    rows: 32,
                    k: 32,
                    n: 32,
                    op: Operation::Activated {
                        format: Format::Q8_0,
                        activation,
                        bias,
                        hidden: None,
                    },
                };
                assert!(keys.insert(BankKey::new(&r, &banks)));
                let shared = SharedProgram {
                    banks: banks.into(),
                    exact_prefill: None,
                    surfaces: Some(Arc::default()),
                    compiled: Arc::default(),
                    programs: Default::default(),
                    pairing: None,
                    tile: 32,
                    blockwise: false,
                    decode: false,
                };
                let bound = shared.bind_procedures(&r, &Counters::default())?;
                let p = &bound[0];
                p.input
                    .as_f32_slice_mut()
                    .map_err(error)?
                    .fill(if bias { -0.5 } else { 1. });
                p.run().map_err(error)?;
                for &value in p.outputs[0].as_f32_slice().map_err(error)?.iter() {
                    assert!(
                        (value - expected).abs() < 0.002,
                        "{activation:?} bias={bias}: {value} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_decode_requires_an_unmodified_single_row_and_exact_storage() {
        let mut op = Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes
            .insert("format".into(), Attribute::String(b"gguf:q8_0".to_vec()));
        op.attributes.insert("N".into(), Attribute::Int(128));
        op.attributes.insert("K".into(), Attribute::Int(64));
        let mut shapes = [vec![1, 1, 64], vec![128, 2, 34]];
        assert_eq!(geometry(&op, &shapes), Some((64, 128, 8704)));
        op.attributes
            .insert("epilogue".into(), Attribute::String(b"gelu_tanh".to_vec()));
        assert_eq!(geometry(&op, &shapes), None);
        op.attributes.remove("epilogue");
        shapes[0][1] = 2;
        assert_eq!(geometry(&op, &shapes), None);
        shapes[0][1] = 1;
        shapes[1][2] = 32;
        assert_eq!(geometry(&op, &shapes), None);
        shapes[1][2] = 34;
        op.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        assert_eq!(geometry(&op, &shapes), None);
    }
}
