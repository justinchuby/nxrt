//! Price single-row bandwidth and multi-row compute separately for a packed peer.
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
        let Some(Bank {
            k,
            n,
            format,
            bytes,
        }) = geometry(req.node, shapes)
        else {
            return Ok(None);
        };
        if !self.prefers(k, n, bytes) {
            return Ok(None);
        }
        let region = Region {
            rows: 1,
            k,
            n,
            op: Operation::Linear(format),
        };
        self.compile_banks(req, &shapes[0], &region, 2, counters)
            .map(Some)
    }

    fn compile_banks(
        &self,
        req: &ep::GraphKernelRequest<'_>,
        activation: &[usize],
        region: &Region,
        ports: usize,
        counters: Arc<Counters>,
    ) -> Result<Box<dyn Kernel>> {
        let (graph, nodes) = build_graph(req, activation, region, ports)?;
        let kernel = self
            .provider
            .get_tensor_body_kernel(ep::TensorBodyRequest {
                initializer_resolver: None,
                execution_resources: req.execution_resources,
                scope: req.scope,
                graph: &graph,
                nodes: &nodes,
                inputs: graph.inputs(),
                outputs: graph.outputs(),
                output_storage: ep::TensorBodyOutputStorage::CallerProvided,
            })?;
        Ok(Box::new(PackedKernel {
            kernel,
            counters,
            ports,
        }))
    }
}

// A grouped projection shares the activation and one dispatch. Only
// immutable banks enter this body. Residual and RMS ports stay outside.
pub(super) fn build_graph(
    req: &ep::GraphKernelRequest<'_>,
    activation: &[usize],
    region: &Region,
    ports: usize,
) -> Result<(Graph, Vec<NodeId>)> {
    let mut graph = Graph::new();
    graph.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    graph.set_opset_import("", 18);
    let x = graph.create_named_value(
        "activation",
        DataType::Float32,
        static_shape(activation.iter().copied()),
    );
    graph.add_input(x);
    let mut nodes = Vec::new();
    for (i, (&n, &format)) in region
        .output_widths()
        .iter()
        .zip(region.op.packed_formats())
        .enumerate()
    {
        let k = region.k;
        let slot = region.op.weight_slot(i);
        let (block, size) = format.block();
        let bytes = n * (k / block) * size;
        let weight = constant(&mut graph, req, slot, DataType::Uint8, bytes)?;
        let mut out = activation.to_vec();
        *out.last_mut()
            .ok_or_else(|| error("missing packed activation channel axis"))? = n;
        let mut y = graph.create_named_value(
            format!("product{i}"),
            DataType::Float32,
            static_shape(out.iter().copied()),
        );
        let mut op = Node::new(
            NodeId(0),
            nxrt_ir::packed_matmul::OP,
            vec![Some(x), Some(weight)],
            vec![y],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes.insert(
            "format".into(),
            Attribute::String(format.name().as_bytes().to_vec()),
        );
        op.attributes
            .insert("shape".into(), Attribute::Ints(vec![n as i64, k as i64]));
        nodes.push(graph.insert_node(op));
        if slot + 1 < ports && req.inputs[slot + 1].is_some() {
            let bias = constant(&mut graph, req, slot + 1, DataType::Float32, n)?;
            let sum = graph.create_named_value(
                format!("biased{i}"),
                DataType::Float32,
                static_shape(out),
            );
            nodes.push(graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(y), Some(bias)],
                vec![sum],
            )));
            y = sum;
        }
        graph.add_output(y);
    }
    Ok((graph, nodes))
}

fn constant(
    graph: &mut Graph,
    req: &ep::GraphKernelRequest<'_>,
    slot: usize,
    dtype: DataType,
    count: usize,
) -> Result<nxrt_ir::ValueId> {
    let data = retained(req, slot)?;
    let bytes = count * dtype.byte_size();
    if data.len() != bytes {
        return Err(error(format!(
            "packed projection input {slot} expected {bytes} bytes, received {}. Check the initializer shape",
            data.len()
        )));
    }
    let id = graph.create_named_value(format!("constant{slot}"), dtype, static_shape([count]));
    graph.set_initializer(
        id,
        WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
            name: None,
            dtype,
            dims: vec![count],
            data,
            strings: Default::default(),
        })),
    );
    Ok(id)
}

pub(super) struct Prefill {
    pub target: PackedTarget,
    pub gflops: f64,
    pub formats: &'static [Format],
}

impl Prefill {
    fn prefers(&self, profile: Profile, region: &Region) -> bool {
        self.savings_us(profile, region) > 0.
    }

    pub(super) fn savings_us(&self, profile: Profile, region: &Region) -> f64 {
        if region.rows < 2 || !matches!(region.op, Operation::Linear(_) | Operation::Multi(_)) {
            return 0.;
        }
        let mut bytes = 0.;
        for (&format, &n) in region
            .op
            .packed_formats()
            .iter()
            .zip(region.output_widths())
        {
            let (block, size) = format.block();
            let len = n * (region.k / block) * size;
            if !self.formats.contains(&format) || !len.is_multiple_of(4) {
                return 0.;
            }
            bytes += len as f64;
        }
        // A lower bound for each lane is the slower of compute and
        // weight reads. Only the peer pays dispatch and F32 movement.
        let rows = region.rows as f64;
        let work = 2. * rows * region.parameters() as f64 / 1000.;
        let host = if region.output_widths().len() > 1 {
            profile.host_multi_gflops
        } else {
            profile.host_gflops
        };
        let transfer =
            4. * rows * (region.k + region.n) as f64 / (1000. * self.target.staging_gb_s);
        let peer = self.target.dispatch_us
            + transfer
            + (work / self.gflops).max(bytes / (1000. * self.target.device_gb_s));
        ((work / host).max(bytes / (1000. * self.target.host_gb_s)) - peer).max(0.)
    }

    pub(super) fn compile(
        &self,
        req: &ep::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        profile: Profile,
        counters: Arc<Counters>,
    ) -> Result<Option<Box<dyn Kernel>>> {
        let Some(r) = Region::parse(req.node, shapes).filter(|r| self.prefers(profile, r)) else {
            return Ok(None);
        };
        let ports = residual::projection_inputs(req.node).unwrap_or(req.inputs.len());
        if req.inputs[1..ports]
            .iter()
            .flatten()
            .any(|&id| !req.graph.is_constant_initializer(id))
        {
            return Ok(None);
        }
        self.target
            .compile_banks(req, &shapes[0], &r, ports, counters)
            .map(Some)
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
fn geometry(node: &Node, shapes: &[Vec<usize>]) -> Option<Bank> {
    let [x, w] = shapes else {
        return None;
    };
    if epilogue(node)?.is_some() {
        return None;
    }
    let matrix = bank(node, w)?;
    (activation_rows(x, matrix.k)? == 1).then_some(matrix)
}

pub(super) fn matrix(node: &Node, shapes: &[Vec<usize>]) -> Option<(usize, usize, usize, Format)> {
    if node.inputs().len() != shapes.len() {
        return None;
    }
    matrix_geometry(node, shapes)
}

// Shared by a single projection and the packed prefix of a pair.
pub(super) fn matrix_geometry(
    node: &Node,
    shapes: &[Vec<usize>],
) -> Option<(usize, usize, usize, Format)> {
    let [x, w, rest @ ..] = shapes else {
        return None;
    };
    let Bank { k, n, format, .. } = bank(node, w)?;
    if !(rest.is_empty() || matches!(rest, [bias] if bias.as_slice()==[n])) {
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

#[derive(Debug, PartialEq, Eq)]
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
    ports: usize,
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
        if inputs.len() != self.ports {
            return Err(error(format!(
                "packed projection expected {} inputs, got {}. Bind the original activation and bank slots",
                self.ports,
                inputs.len()
            )));
        }
        let x = &inputs[0];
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
    fn peer_prefill_prices_rows_and_rejects_lossy_substitutions() {
        let mut peer = Prefill {
            target: PackedTarget {
                provider: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
                host_gb_s: 40.,
                device_gb_s: 200.,
                dispatch_us: 200.,
                staging_gb_s: 20.,
            },
            gflops: 5000.,
            formats: &[Format::Q4_0],
        };
        let profile = super::super::tests::profile();
        let mut r = Region {
            rows: 1,
            k: 1024,
            n: 1024,
            op: Operation::Linear(Format::Q4_0),
        };
        assert!(!peer.prefers(profile, &r));
        r.rows = 2;
        assert!(!peer.prefers(profile, &r));
        r.rows = 256;
        assert!(peer.prefers(profile, &r));
        peer.target.staging_gb_s = 0.1;
        assert!(!peer.prefers(profile, &r));
        peer.target.staging_gb_s = 20.;
        r.op = Operation::Linear(Format::Q8_0);
        assert!(!peer.prefers(profile, &r));
        r.op = Operation::Activated {
            format: Format::Q4_0,
            activation: crate::lower::Activation::Gelu,
            bias: false,
            hidden: None,
        };
        assert!(!peer.prefers(profile, &r));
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
        assert_eq!(
            geometry(&op, &shapes),
            Some(Bank {
                k: 64,
                n: 128,
                format: Format::Q8_0,
                bytes: 8704
            })
        );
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
