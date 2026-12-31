//! Shape-specialized ANE programs for opt-in FP16 compute.
use super::*;
use nxrt_ep_api::{TensorMetadata, provider::PartitionWeights};
use nxrt_ir::{Dim, SymbolId};
use std::{cell::RefCell, collections::HashMap};

type Bindings = HashMap<SymbolId, usize>;

pub(super) fn needed(g: &Graph) -> bool {
    g.inputs()
        .iter()
        .any(|&v| !nxrt_ir::is_fully_static(g.value(v).shape()))
}

// Work backwards through the spatial symbols. An output of length m needs
// (m-1)*stride + effective_kernel input elements, including padding.
// Branches sharing a dimension must satisfy the largest receptive field.
fn probe_minimum(g: &Graph) -> Result<Bindings> {
    let mut minimum = Bindings::new();
    for id in g.topological_order().map_err(error)?.into_iter().rev() {
        let n = g.node(id);
        if !n.is_default_domain() || !matches!(n.op_type.as_str(), "Conv" | "Pad") {
            continue;
        }
        let ([Some(x), ..], Some(y)) = (n.inputs(), n.output_values().next()) else {
            continue;
        };
        let input = g.value(*x).shape();
        let output = g.value(y).shape();
        if !matches!(input.len(), 3 | 4) {
            continue;
        }
        let mut pad = None;
        let descriptor = if n.op_type == "Conv" {
            let Some(Some(w)) = n.inputs().get(1) else {
                continue;
            };
            let Some(shape) = nxrt_ir::as_static_shape(g.value(*w).shape()) else {
                continue;
            };
            let weight = match shape[..] {
                [o, c, k] if input.len() == 3 => [o, c, 1, k],
                [o, c, h, w] if input.len() == 4 => [o, c, h, w],
                _ => continue,
            };
            let Ok(d) = lower::convolution_descriptor(n, input.len() == 3, weight) else {
                continue;
            };
            Some((weight, d))
        } else {
            pad = specialize::probe_padding(g, n, input.len());
            None
        };
        for (offset, &dim) in input[2..].iter().rev().enumerate() {
            let Dim::Symbolic(s) = dim else {
                continue;
            };
            let required = match output.iter().rev().nth(offset) {
                Some(Dim::Symbolic(out)) => minimum.get(out).copied().unwrap_or(1),
                _ => 1,
            };
            // For a separate nonnegative Pad, requesting the entire window
            // upstream also works when widths live in borrowed initializers.
            let size = if let Some((weight, d)) = &descriptor {
                let i = 1 - offset;
                let span = weight[2 + i]
                    .saturating_sub(1)
                    .checked_mul(d.dilations[i])
                    .and_then(|k| (required - 1).checked_mul(d.strides[i])?.checked_add(k))
                    .and_then(|n| n.checked_add(1))
                    .ok_or_else(|| error("ANE convolution probe extent overflow"))?;
                span.saturating_sub(d.padding[2 * i] + d.padding[2 * i + 1])
                    .max(1)
            } else {
                let extra = pad
                    .as_ref()
                    .map_or(0, |axes| axes[input.len() - 1 - offset].output - 1);
                required.saturating_sub(extra).max(1)
            };
            let extent = minimum.entry(s).or_insert(1);
            *extent = (*extent).max(size);
        }
    }
    Ok(minimum)
}

// Probe geometry never replaces actual invocation dimensions.
pub(super) fn probe_shape(g: &Graph) -> Result<Graph> {
    let minimum = probe_minimum(g)?;
    let mut bindings = Bindings::new();
    for &v in g.inputs() {
        for &d in g.value(v).shape() {
            if let Dim::Symbolic(s) = d {
                let mut size = minimum.get(&s).copied().unwrap_or(1);
                if let Some(bounds) = g.symbol_constraints.get(&s) {
                    size = size.max(bounds.min.unwrap_or(1));
                    if let Some(m) = bounds.divisible_by {
                        size = size
                            .checked_next_multiple_of(m)
                            .ok_or_else(|| error("invalid ANE probe dimension multiple"))?;
                    }
                }
                bind(g, &mut bindings, s, size)?;
            }
        }
    }
    let probe = concrete(g, &bindings)?;
    // A concatenated sequence can be longer than a unit probe of an
    // independent cache input. Use its inferred extent for admission only.
    // Re-fold with consistent bindings so all consumers see the same shape.
    let mut inferred = Bindings::new();
    for node in probe
        .nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == "RotaryEmbedding")
    {
        let [Some(x), Some(cos), Some(sin)] = node.inputs() else {
            continue;
        };
        let seq = match probe.value(*x).shape() {
            [_, Dim::Static(n), _] | [_, _, Dim::Static(n), _] => *n,
            _ => continue,
        };
        for cache in [*cos, *sin] {
            if g.inputs().contains(&cache)
                && let [_, Dim::Symbolic(s), _] = g.value(cache).shape()
            {
                bind(g, &mut inferred, *s, seq)?;
            }
        }
    }
    if inferred.iter().all(|(s, n)| bindings.get(s) == Some(n)) {
        return Ok(probe);
    }
    bindings.extend(inferred);
    concrete(g, &bindings)
}

fn bind(g: &Graph, bindings: &mut Bindings, symbol: SymbolId, n: usize) -> Result<()> {
    if n == 0
        || n > i32::MAX as usize
        || g.symbol_constraints
            .get(&symbol)
            .is_some_and(|c| !c.accepts(n))
        || *bindings.entry(symbol).or_insert(n) != n
    {
        return Err(error(format!(
            "inconsistent or unsupported ANE dimension {symbol:?} = {n}"
        )));
    }
    Ok(())
}

fn concrete(source: &Graph, bindings: &Bindings) -> Result<Graph> {
    let mut graph = source.clone();
    for mut v in graph.values_mut() {
        v.map_shape_dims(|d| match d {
            Dim::Symbolic(s) => bindings.get(&s).copied().map_or(d, Dim::Static),
            _ => d,
        });
    }
    nxrt_ep_ops::optimize::fold_static_partition(&mut graph, "ane").map_err(error)?;
    Ok(graph)
}

// A shape query may never be executed. It must not evict a compiled
// program or disturb execution recency. Keep at most two of each and
// release the folded graph once its program owns the output shapes.
struct Shapes<P> {
    pending: Vec<(Bindings, Graph)>,
    programs: Vec<(Bindings, P)>,
}

impl<P> Shapes<P> {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            programs: Vec::new(),
        }
    }

    fn prepare(&mut self, source: &Graph, bindings: Bindings) -> Result<&Graph> {
        if let Some(i) = self.pending.iter().position(|(key, _)| key == &bindings) {
            self.pending[..=i].rotate_right(1);
        } else {
            let graph = concrete(source, &bindings)?;
            self.pending.truncate(1);
            self.pending.insert(0, (bindings, graph));
        }
        Ok(&self.pending[0].1)
    }

    // A hit bypasses lowering. On a miss, finish all host-only checks while
    // both resident programs are still usable. Only device compilation can
    // require room for another set of IOSurfaces.
    fn program<T>(
        &mut self,
        source: &Graph,
        bindings: Bindings,
        preflight: impl FnOnce(&Graph) -> Result<T>,
        compile: impl FnOnce(&Graph, T) -> Result<P>,
    ) -> Result<usize> {
        if let Some(i) = self.programs.iter().position(|(key, _)| key == &bindings) {
            return Ok(i);
        }
        let prepared = preflight(self.prepare(source, bindings)?)?;
        self.programs.truncate(1);
        let program = compile(&self.pending[0].1, prepared)?;
        let (key, _) = self.pending.remove(0);
        self.programs.push((key, program));
        Ok(self.programs.len() - 1)
    }

    fn run<T>(&mut self, index: usize, execute: impl FnOnce(&P) -> Result<T>) -> Result<T> {
        let result = execute(&self.programs[index].1)?;
        // A rejected destination or failed submission is not a successful use.
        self.programs[..=index].rotate_right(1);
        Ok(result)
    }
}

pub(super) struct Dynamic {
    normalization: specialize::Normalization,
    program_policy: ProgramPolicy,
    source: Graph,
    weights: Vec<usize>,
    constants: Vec<bool>,
    shapes: RefCell<Shapes<Partition>>,
}

impl Dynamic {
    pub(super) fn new(
        graph: &Graph,
        weights: &PartitionWeights<'_>,
        provider: &AneExecutionProvider,
    ) -> Self {
        Self {
            normalization: provider.normalization,
            program_policy: provider.program_policy,
            source: graph.clone(),
            weights: graph
                .inputs()
                .iter()
                .enumerate()
                .filter_map(|(i, id)| weights.contains_key(id).then_some(i))
                .collect(),
            constants: vec![],
            shapes: RefCell::new(Shapes::new()),
        }
    }

    fn bindings<'a>(
        &self,
        inputs: impl ExactSizeIterator<Item = TensorMetadata<'a>>,
    ) -> Result<Bindings> {
        let g = &self.source;
        if inputs.len() != g.inputs().len() {
            return Err(error("wrong ANE partition input count"));
        }
        let mut bindings = Bindings::new();
        for (&id, input) in g.inputs().iter().zip(inputs) {
            let v = g.value(id);
            if !input.present || v.dtype() != input.dtype || v.shape().len() != input.shape.len() {
                return Err(error(format!("invalid ANE partition input {id:?}")));
            }
            for (&d, &n) in v.shape().iter().zip(input.shape) {
                match d {
                    Dim::Symbolic(s) => bind(g, &mut bindings, s, n)?,
                    Dim::Static(k) if k != n => {
                        return Err(error(format!("wrong ANE input extent {n}, expected {k}")));
                    }
                    _ => (),
                }
            }
        }
        Ok(bindings)
    }
}

impl Kernel for Dynamic {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let bindings = self.bindings(inputs.iter().copied())?;
        let mut shapes = self.shapes.borrow_mut();
        if let Some((_, p)) = shapes.programs.iter().find(|(key, _)| key == &bindings) {
            return Ok(Some(p.output_shapes.clone()));
        }
        let graph = shapes.prepare(&self.source, bindings)?;
        graph
            .outputs()
            .iter()
            .map(|&id| {
                nxrt_ir::as_static_shape(graph.value(id).shape())
                    .ok_or_else(|| error("unresolved ANE output shape"))
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.constants = flags.to_vec();
        *self.shapes.get_mut() = Shapes::new();
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let bindings = self.bindings(
            inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent())),
        )?;
        let mut shapes = self.shapes.borrow_mut();
        let index = shapes.program(
            &self.source,
            bindings,
            |graph| {
                for input in inputs {
                    input.validate()?;
                    if !input.device.is_host_accessible() {
                        return Err(error(HOST_ONLY));
                    }
                }
                if outputs.len() != graph.outputs().len() || outputs.is_empty() {
                    return Err(error("wrong ANE partition output count"));
                }
                // Only certified initializer slots can be embedded. Reborrow
                // from this invocation, never retain discovery pointers.
                let bytes = self
                    .weights
                    .iter()
                    .map(|&slot| {
                        if self.constants.get(slot) != Some(&true) {
                            return Err(error("ANE initializer is not immutable"));
                        }
                        host::dense_bytes(&inputs[slot])
                    })
                    .collect::<Result<Vec<_>>>()?;
                let weights = self
                    .weights
                    .iter()
                    .zip(&bytes)
                    .map(|(&slot, data)| (graph.inputs()[slot], data.as_ref()))
                    .collect();
                let plan = self.normalization.borrowed_plan(graph, &weights)?;
                validate_targets(&plan)?;
                // Only the bound shape and real weights identify the cached program.
                // Admission requires a nonempty, uniform output type.
                let dtype = graph.value(graph.outputs()[0]).dtype();
                if outputs.len() != plan.output_shapes.len() {
                    return Err(error("wrong ANE lowered output count"));
                }
                for (out, shape) in outputs.iter().zip(&plan.output_shapes) {
                    validate_output(out, dtype, shape)?;
                }
                // Dense gathers can own the bytes referenced by the borrowed plan.
                Ok((plan, dtype, bytes))
            },
            |graph, (plan, dtype, _bytes)| {
                let mut p = compile(graph, &plan, dtype, self.program_policy)?;
                p.set_constant_inputs(&self.constants);
                Ok(p)
            },
        )?;
        shapes.run(index, |partition| partition.execute(inputs, outputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::NodeId;

    #[test]
    fn short_norm_policy_follows_each_bound_width() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let width = Dim::Symbolic(g.intern_symbol("width"));
        let row = vec![Dim::Static(1), Dim::Static(2), width];
        let x = g.create_value(DataType::Float32, row.clone());
        let scale = g.create_value(DataType::Float32, vec![width]);
        let y = g.create_value(DataType::Float32, row);
        g.set_inputs(vec![x, scale]);
        g.set_outputs(vec![y]);
        g.insert_node(Node::new(
            NodeId(0),
            "LayerNormalization",
            vec![Some(x), Some(scale)],
            vec![y],
        ));
        use specialize::RowNorm;
        for (row_norm, limit) in [
            (RowNorm::Native, 0),
            (RowNorm::Short, 32),
            (RowNorm::Extended, 8192),
        ] {
            let policy = specialize::Normalization {
                row_norm,
                ..Default::default()
            };
            let kernel = Dynamic::new(
                &g,
                &Default::default(),
                &AneExecutionProvider {
                    normalization: policy,
                    ..Default::default()
                },
            );
            for n in [16, 512, 8193, 16] {
                let dims = [1, 2, n];
                let inputs = [
                    TensorMetadata::new(DataType::Float32, &dims, true),
                    TensorMetadata::new(DataType::Float32, &dims[2..], true),
                ];
                let bindings = kernel.bindings(inputs.into_iter())?;
                let mut shapes = kernel.shapes.borrow_mut();
                let graph = shapes.prepare(&g, bindings)?;
                let p = kernel
                    .normalization
                    .borrowed_plan(graph, &Default::default())?;
                let program = p
                    .graph
                    .program(&p.outputs, &[ane::DataType::Float32])
                    .map_err(error)?;
                assert_eq!(
                    program.operations().iter().any(|op| op == "reduce_min"),
                    n <= limit
                );
            }
        }
        Ok(())
    }

    #[test]
    fn probe_covers_one_unpadded_strided_window_without_freezing_the_input() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let batch = Dim::Symbolic(g.intern_symbol("batch"));
        let h = Dim::Symbolic(g.intern_symbol("height"));
        let w = Dim::Symbolic(g.intern_symbol("width"));
        let x = g.create_value(DataType::Float32, vec![batch, Dim::Static(2), h, w]);
        let filter = g.create_value(DataType::Float32, nxrt_ir::static_shape([8, 2, 2, 3]));
        let oh = Dim::Symbolic(g.intern_symbol("rows"));
        let ow = Dim::Symbolic(g.intern_symbol("columns"));
        let y = g.create_value(DataType::Float32, vec![batch, Dim::Static(8), oh, ow]);
        g.set_inputs(vec![x, filter]);
        g.set_outputs(vec![y]);
        let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(filter)], vec![y]);
        conv.attributes
            .insert("strides".into(), nxrt_ir::Attribute::Ints(vec![2, 3]));
        g.insert_node(conv);
        let probe = probe_shape(&g)?;
        assert_eq!(probe.value(x).shape(), nxrt_ir::static_shape([1, 2, 2, 3]));
        assert_eq!(probe.value(y).shape(), nxrt_ir::static_shape([1, 8, 1, 1]));
        assert!(needed(&g));
        let kernel = Dynamic::new(&g, &Default::default(), &Default::default());
        let shapes = kernel.resolve_output_shapes(&[
            TensorMetadata::new(DataType::Float32, &[2, 2, 8, 15], true),
            TensorMetadata::new(DataType::Float32, &[8, 2, 2, 3], true),
        ])?;
        assert_eq!(shapes, Some(vec![vec![2, 8, 4, 5]]));
        Ok(())
    }

    #[test]
    fn temporal_probe_uses_largest_dilated_window_across_branches() -> Result<()> {
        use nxrt_ir::Attribute;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let time = g.intern_symbol("time");
        let signal = |t| vec![Dim::Static(1), Dim::Static(4), Dim::Symbolic(t)];
        let x = g.create_value(DataType::Float32, signal(time));
        let w = g.create_value(DataType::Float32, nxrt_ir::static_shape([4, 4, 3]));
        g.set_inputs(vec![x, w]);
        for dilation in [1, 4] {
            let out = g.intern_symbol(&format!("out{dilation}"));
            let y = g.create_value(DataType::Float32, signal(out));
            let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
            conv.attributes
                .insert("pads".into(), Attribute::Ints(vec![1, 0]));
            conv.attributes
                .insert("dilations".into(), Attribute::Ints(vec![dilation]));
            g.insert_node(conv);
            g.add_output(y);
        }
        assert_eq!(probe_minimum(&g)?[&time], 8);
        Ok(())
    }

    #[test]
    fn probe_tracks_padded_downsampling_and_checks_real_extents() -> Result<()> {
        use nxrt_ir::{Attribute, SymbolConstraints, TensorData, WeightRef};
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let height = g.intern_symbol("h");
        let width = g.intern_symbol("w");
        let shape = |h, w| {
            vec![
                Dim::Static(1),
                Dim::Static(2),
                Dim::Symbolic(h),
                Dim::Symbolic(w),
            ]
        };
        let x = g.create_value(DataType::Float32, shape(height, width));
        let filter = g.create_value(DataType::Float32, nxrt_ir::static_shape([2, 2, 3, 3]));
        let pads = g.create_value(DataType::Int64, nxrt_ir::static_shape([8]));
        g.set_initializer(
            pads,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![8],
                    bytemuck::cast_slice(&[0i64, 0, 0, 0, 0, 0, 1, 1]).to_vec(),
                )
                .into(),
            ),
        );
        g.set_inputs(vec![x, filter]);
        let mut y = x;
        for i in 0..3 {
            let stage = |g: &mut Graph, name: &str| {
                let h = g.intern_symbol(&format!("{name}{i}h"));
                let w = g.intern_symbol(&format!("{name}{i}w"));
                g.create_value(DataType::Float32, shape(h, w))
            };
            let padded = stage(&mut g, "pad");
            g.insert_node(Node::new(
                NodeId(0),
                "Pad",
                vec![Some(y), Some(pads)],
                vec![padded],
            ));
            y = stage(&mut g, "conv");
            let mut conv = Node::new(NodeId(0), "Conv", vec![Some(padded), Some(filter)], vec![y]);
            conv.attributes
                .insert("strides".into(), Attribute::Ints(vec![2, 2]));
            g.insert_node(conv);
        }
        g.add_output(y);
        g.symbol_constraints.insert(
            height,
            SymbolConstraints {
                max: Some(8),
                ..Default::default()
            },
        );
        let probe = probe_shape(&g)?;
        assert_eq!(probe.value(x).shape(), nxrt_ir::static_shape([1, 2, 8, 8]));
        assert_eq!(probe.value(y).shape(), nxrt_ir::static_shape([1, 2, 1, 1]));
        g.symbol_constraints.remove(&height);
        g.symbol_constraints.insert(
            width,
            SymbolConstraints {
                divisible_by: Some(16),
                ..Default::default()
            },
        );
        let probe = probe_shape(&g)?;
        assert_eq!(probe.value(y).shape(), nxrt_ir::static_shape([1, 2, 1, 2]));
        let kernel = Dynamic::new(&g, &Default::default(), &Default::default());
        let infer = |w| {
            kernel.resolve_output_shapes(&[
                TensorMetadata::new(DataType::Float32, &[1, 2, 40, w], true),
                TensorMetadata::new(DataType::Float32, &[2, 2, 3, 3], true),
            ])
        };
        assert_eq!(infer(64)?, Some(vec![vec![1, 2, 5, 8]]));
        assert!(infer(63).is_err());
        assert!(needed(&g));
        Ok(())
    }

    #[test]
    fn rotary_probe_follows_concatenation_without_relaxing_runtime_checks() -> Result<()> {
        for packed in [false, true] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let batch = Dim::Symbolic(g.intern_symbol("batch"));
            let left = Dim::Symbolic(g.intern_symbol("left"));
            let right = Dim::Symbolic(g.intern_symbol("right"));
            let joined = Dim::Symbolic(g.intern_symbol("joined"));
            let cache = Dim::Symbolic(g.intern_symbol("cache"));
            let shape = |seq| {
                if packed {
                    vec![batch, seq, Dim::Static(16)]
                } else {
                    vec![batch, Dim::Static(2), seq, Dim::Static(8)]
                }
            };
            let [a, b, x, y] = [left, right, joined, joined]
                .map(|seq| g.create_value(DataType::Float32, shape(seq)));
            let [cos, sin] = std::array::from_fn(|_| {
                g.create_value(DataType::Float32, vec![batch, cache, Dim::Static(4)])
            });
            g.set_inputs(vec![a, b, cos, sin]);
            g.set_outputs(vec![y]);
            let mut concat = Node::new(NodeId(0), "Concat", vec![Some(a), Some(b)], vec![x]);
            concat.attributes.insert(
                "axis".into(),
                nxrt_ir::Attribute::Int(if packed { 1 } else { 2 }),
            );
            g.insert_node(concat);
            let mut rope = Node::new(
                NodeId(1),
                "RotaryEmbedding",
                vec![Some(x), Some(cos), Some(sin)],
                vec![y],
            );
            rope.attributes
                .insert("num_heads".into(), nxrt_ir::Attribute::Int(2));
            g.insert_node(rope);
            let probe = probe_shape(&g)?;
            assert_eq!(probe.value(cos).shape(), nxrt_ir::static_shape([1, 2, 4]));
            specialize::borrowed_plan(&probe, &Default::default())?;
            assert_eq!(g.value(cos).shape()[1], cache);
            let kernel = Dynamic::new(&g, &Default::default(), &Default::default());
            for length in [8, 7, 8] {
                let input = |n| {
                    if packed {
                        vec![2, n, 16]
                    } else {
                        vec![2, 2, n, 8]
                    }
                };
                let shapes = [input(3), input(5), vec![2, length, 4], vec![2, length, 4]];
                let feeds = shapes
                    .iter()
                    .map(|s| TensorMetadata::new(DataType::Float32, s, true));
                let bindings = kernel.bindings(feeds)?;
                let mut shapes = kernel.shapes.borrow_mut();
                let actual = shapes
                    .prepare(&g, bindings)
                    .and_then(|graph| specialize::borrowed_plan(graph, &Default::default()));
                assert_eq!(actual.is_ok(), length == 8);
            }
        }
        Ok(())
    }

    fn biased_add(bias: [f32; 16], rows: Option<usize>) -> Graph {
        use nxrt_ir::{TensorData, WeightRef};
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let rows = rows
            .map(Dim::Static)
            .unwrap_or_else(|| Dim::Symbolic(g.intern_symbol("rows")));
        let [x, y] = std::array::from_fn(|_| {
            g.create_value(
                DataType::Float32,
                vec![Dim::Static(1), rows, Dim::Static(16)],
            )
        });
        let b = g.create_value(DataType::Float32, nxrt_ir::static_shape([16]));
        g.set_initializer(
            b,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![16],
                    bytemuck::cast_slice(&bias).to_vec(),
                )
                .into(),
            ),
        );
        g.add_input(x);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(b)], vec![y]));
        g
    }

    fn check_add(kernel: &dyn Kernel, n: usize, value: f32, bias: &[f32; 16]) -> Result<()> {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        let shape = [1, n, 16];
        let strides = [(n * 16) as i64, 16, 1];
        let input = vec![value; n * 16];
        let mut out = vec![0f32; n * 16];
        kernel.execute(
            &[TensorView::new(
                DevicePtr(input.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            )],
        )?;
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, value + bias[i % 16]);
        }
        Ok::<_, EpError>(())
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn native_share_only_identical_live_models() -> Result<()> {
        let build = |bias, policy| {
            let g = biased_add([bias; 16], Some(3));
            let plan = specialize::plan(&g)?;
            compile(&g, &plan, DataType::Float32, policy)
        };
        let shared = ProgramPolicy::ShareLoaded;
        let other = std::thread::spawn(move || build(0.25, shared));
        let a = build(0.25, shared)?;
        let b = other.join().unwrap()?;
        assert!(a.program.shares_loaded_program_with(&b.program));
        let changed = build(0.5, shared)?;
        assert!(!a.program.shares_loaded_program_with(&changed.program));
        let separate = build(0.25, ProgramPolicy::Independent)?;
        assert!(!a.program.shares_loaded_program_with(&separate.program));
        check_add(&a, 3, 1., &[0.25; 16])?;
        check_add(&changed, 3, 2., &[0.5; 16])?;
        drop(a);
        check_add(&b, 3, 3., &[0.25; 16])
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn strict_cache_checks_each_concrete_shape_and_retries_misses() -> Result<()> {
        // Isolate the test without purging another session's cached program.
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let bias: [f32; 16] = std::array::from_fn(|i| ((nonce >> (4 * i)) & 15) as f32 / 16.);
        let g = biased_add(bias, None);
        let build = |require_cached_model| {
            AneExecutionProvider {
                allow_fp16_compute: true,
                program_policy: if require_cached_model {
                    ProgramPolicy::RequireCached
                } else {
                    ProgramPolicy::Independent
                },
                ..Default::default()
            }
            .compile_claimed_partition(&g, &Default::default())
            .map(|k| k.unwrap())
        };
        let run = |kernel: &dyn Kernel, n, value| check_add(kernel, n, value, &bias);
        let strict = build(true)?;
        for rows in [3, 7] {
            for _ in 0..2 {
                let err = run(&*strict, rows, 1.).unwrap_err();
                assert!(err.to_string().contains("no cached ANE model"), "{err}");
            }
            run(&*build(false)?, rows, 2.)?;
            run(&*strict, rows, 3.)?;
        }
        for n in [11, 3, 7, 3] {
            let shape = [1, n, 16];
            assert_eq!(
                strict.resolve_output_shapes(&[TensorMetadata::new(
                    DataType::Float32,
                    &shape,
                    true
                )])?,
                Some(vec![shape.to_vec()])
            );
            if n != 11 {
                run(&*strict, n, 4.)?;
            }
        }
        Ok(())
    }

    #[test]
    fn dynamic_host_guards_precede_device_compilation() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        let graph = biased_add([1.; 16], None);
        let kernel = Dynamic::new(
            &graph,
            &Default::default(),
            &AneExecutionProvider {
                allow_fp16_compute: true,
                ..Default::default()
            },
        );
        let data = [0f32; 48];
        let mut dest = [13f32; 48];
        let shape = [1, 3, 16];
        let strides = [48, 16, 1];
        for (input_device, output_device, output_shape, reason) in [
            (DeviceId::cuda(0), DeviceId::cpu(), shape, HOST_ONLY),
            (DeviceId::cpu(), DeviceId::cuda(0), shape, "Host-accessible"),
            (
                DeviceId::cpu(),
                DeviceId::cpu(),
                [1, 2, 16],
                "expected Float32 output",
            ),
        ] {
            let input = TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                input_device,
            );
            let output = TensorMut::new(
                DevicePtrMut(dest.as_mut_ptr().cast()),
                DataType::Float32,
                &output_shape,
                &strides,
                output_device,
            );
            let err = kernel.execute(&[input], &mut [output]).unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
            assert_eq!(dest, [13.; 48]);
            assert!(kernel.shapes.borrow().programs.is_empty());
        }
        assert_eq!(kernel.shapes.borrow().pending.len(), 1);
    }

    #[test]
    fn metadata_probes_do_not_evict_programs_or_pin_compiled_graphs() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let t = g.intern_symbol("time");
        let [x, y] = std::array::from_fn(|_| {
            g.create_value(DataType::Float32, vec![Dim::Symbolic(t), Dim::Static(8)])
        });
        g.add_input(x);
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        let key = |n| Bindings::from([(t, n)]);
        let mut shapes = Shapes::new();
        let mut compiled = Vec::new();
        for n in [3, 7, 3, 7, 3, 11, 3, 7] {
            for probe in [13, 17, 19] {
                shapes.prepare(&g, key(probe))?;
            }
            assert_eq!(shapes.pending.len(), 2);
            let slot = shapes.program(
                &g,
                key(n),
                |_| Ok(()),
                |graph, ()| {
                    let actual = nxrt_ir::as_static_shape(graph.value(y).shape()).unwrap();
                    compiled.push(actual[0]);
                    Ok(actual)
                },
            )?;
            shapes.run(slot, |result| {
                assert_eq!(result, &[n, 8]);
                Ok(())
            })?;
            assert!(shapes.pending.iter().all(|(k, _)| k != &key(n)));
            assert!(shapes.programs.len() <= 2);
        }
        assert_eq!(compiled, [3, 7, 11, 7]);
        // Neither a cold guard refusal nor a failed warm dispatch changes
        // the execution order or evicts either live program.
        let before = shapes.programs.clone();
        assert!(
            shapes
                .program(
                    &g,
                    key(23),
                    |_| Err::<(), _>(error("guard")),
                    |_, _| unreachable!()
                )
                .is_err()
        );
        let slot = shapes.program(&g, key(3), |_| unreachable!(), |_, ()| unreachable!())?;
        assert!(
            shapes
                .run(slot, |_| Err::<(), _>(error("bad destination")))
                .is_err()
        );
        assert_eq!(shapes.programs, before);
        // Device compilation may need the older surfaces. Retain the last
        // successful execution and the prepared graph on failure.
        assert!(
            shapes
                .program(&g, key(23), |_| Ok(()), |_, ()| Err(error("cache miss")))
                .is_err()
        );
        assert_eq!(shapes.programs, before[..1]);
        assert_eq!(shapes.pending[0].0, key(23));
        let slot = shapes.program(&g, key(23), |_| Ok(()), |_, ()| Ok(vec![23, 8]))?;
        assert_eq!(shapes.run(slot, |p| Ok(p.clone()))?, [23, 8]);
        Ok(())
    }

    #[test]
    fn shared_dimensions_and_lru_are_resolved_without_device_or_payloads() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let b = g.intern_symbol("batch");
        let t = g.intern_symbol("time");
        let [x, y, z] = std::array::from_fn(|_| {
            g.create_value(
                DataType::Float32,
                vec![Dim::Symbolic(b), Dim::Symbolic(t), Dim::Static(8)],
            )
        });
        g.set_inputs(vec![x, y]);
        g.set_outputs(vec![z]);
        g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(y)], vec![z]));
        let provider = AneExecutionProvider {
            allow_fp16_compute: true,
            program_policy: ProgramPolicy::RequireCached,
            ..Default::default()
        };
        assert!(provider.borrow_partition_initializers(&g));
        let kernel = Dynamic::new(&g, &Default::default(), &provider);
        assert_eq!(kernel.program_policy, ProgramPolicy::RequireCached);
        assert!(crate::has_explicit_state_ports(&kernel));
        let resolve = |a: &[usize], b: &[usize]| {
            kernel.resolve_output_shapes(&[
                TensorMetadata::new(DataType::Float32, a, true),
                TensorMetadata::new(DataType::Float32, b, true),
            ])
        };
        for n in [3, 7, 3, 5] {
            let shape = [2, n, 8];
            assert_eq!(resolve(&shape, &shape)?, Some(vec![shape.to_vec()]));
        }
        for bad in [&[1, 5, 8][..], &[2, 4, 8], &[2, 5, 7], &[2, 5]] {
            assert!(resolve(&[2, 5, 8], bad).is_err());
        }
        assert!(resolve(&[2, 0, 8], &[2, 0, 8]).is_err());
        assert_eq!(
            kernel
                .shapes
                .borrow()
                .pending
                .iter()
                .map(|(key, _)| key[&t])
                .collect::<Vec<_>>(),
            [5, 3]
        );
        assert!(needed(&kernel.source));
        Ok(())
    }
}
