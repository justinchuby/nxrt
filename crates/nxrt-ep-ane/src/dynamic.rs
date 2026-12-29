//! Shape-specialized ANE programs for opt-in FP32 ports.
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

// Probe a single receptive field for unpadded, non-overlapping convolutions.
// Unit extents would produce an empty grid for any larger kernel. Never publish this
// geometry or use it in place of the invocation's actual input dimensions.
pub(super) fn probe_shape(g: &Graph) -> Result<Graph> {
    let mut minimum = Bindings::new();
    for n in g
        .nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == "Conv")
    {
        let [Some(x), Some(w), ..] = n.inputs() else {
            continue;
        };
        let Some(strides) = n.attr("strides").and_then(|a| a.as_ints()) else {
            continue;
        };
        let input = g.value(*x).shape();
        let kernel = g.value(*w).shape();
        if input.len() != strides.len() + 2
            || kernel.len() != input.len()
            || n.attr("auto_pad").is_some()
            || n.attr("pads")
                .is_some_and(|a| a.as_ints().is_none_or(|p| p.iter().any(|&v| v != 0)))
            || n.attr("dilations")
                .is_some_and(|a| a.as_ints().is_none_or(|p| p.iter().any(|&v| v != 1)))
        {
            continue;
        }
        for ((&axis, &k), &stride) in input[2..].iter().zip(&kernel[2..]).zip(strides) {
            if let (Dim::Symbolic(s), Dim::Static(size)) = (axis, k)
                && i64::try_from(size) == Ok(stride)
            {
                let extent = minimum.entry(s).or_insert(1);
                *extent = (*extent).max(size);
            }
        }
    }
    let mut bindings = Bindings::new();
    for &v in g.inputs() {
        for &d in g.value(v).shape() {
            if let Dim::Symbolic(s) = d {
                bind(g, &mut bindings, s, minimum.get(&s).copied().unwrap_or(1))?;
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

struct Entry {
    bindings: Bindings,
    graph: Graph,
    partition: Option<Partition>,
}

pub(super) struct Dynamic {
    group_norm: specialize::GroupNorm,
    source: Graph,
    weights: Vec<usize>,
    constants: Vec<bool>,
    entries: RefCell<Vec<Entry>>,
}

impl Dynamic {
    pub(super) fn new(
        graph: &Graph,
        weights: &PartitionWeights<'_>,
        group_norm: specialize::GroupNorm,
    ) -> Self {
        Self {
            group_norm,
            source: graph.clone(),
            weights: graph
                .inputs()
                .iter()
                .enumerate()
                .filter_map(|(i, id)| weights.contains_key(id).then_some(i))
                .collect(),
            constants: vec![],
            entries: RefCell::default(),
        }
    }

    fn select<'a, T>(
        &self,
        inputs: impl ExactSizeIterator<Item = TensorMetadata<'a>>,
        f: impl FnOnce(&mut Entry) -> Result<T>,
    ) -> Result<T> {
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
        // Keep the two most recent shapes for alternating requests. Each
        // program owns its own IOSurfaces and immutable feed residency.
        let mut entries = self.entries.borrow_mut();
        if let Some(i) = entries.iter().position(|e| e.bindings == bindings) {
            entries[..=i].rotate_right(1);
        } else {
            let graph = concrete(g, &bindings)?;
            entries.truncate(1);
            entries.insert(
                0,
                Entry {
                    bindings,
                    graph,
                    partition: None,
                },
            );
        }
        f(&mut entries[0])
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
        self.select(inputs.iter().copied(), |e| {
            e.graph
                .outputs()
                .iter()
                .map(|&id| {
                    nxrt_ir::as_static_shape(e.graph.value(id).shape())
                        .ok_or_else(|| error("unresolved ANE output shape"))
                })
                .collect::<Result<Vec<_>>>()
                .map(Some)
        })
    }

    fn set_constant_inputs(&mut self, flags: &[bool]) {
        self.constants = flags.to_vec();
        self.entries.get_mut().clear();
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.select(
            inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true)),
            |e| {
                if e.partition.is_none() {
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
                        .map(|(&slot, data)| (e.graph.inputs()[slot], data.as_ref()))
                        .collect();
                    let plan = self.group_norm.borrowed_plan(&e.graph, &weights)?;
                    validate_targets(&plan)?;
                    let mut p = compile(&e.graph, &plan, DataType::Float32, false)?;
                    p.set_constant_inputs(&self.constants);
                    e.partition = Some(p);
                }
                e.partition
                    .as_ref()
                    .ok_or_else(|| error("missing specialized ANE partition"))?
                    .execute(inputs, outputs)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::NodeId;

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
        let kernel = Dynamic::new(&g, &Default::default(), Default::default());
        let shapes = kernel.resolve_output_shapes(&[
            TensorMetadata::new(DataType::Float32, &[2, 2, 8, 15], true),
            TensorMetadata::new(DataType::Float32, &[8, 2, 2, 3], true),
        ])?;
        assert_eq!(shapes, Some(vec![vec![2, 8, 4, 5]]));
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
            let kernel = Dynamic::new(&g, &Default::default(), Default::default());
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
                let actual = kernel.select(feeds, |entry| {
                    specialize::borrowed_plan(&entry.graph, &Default::default())
                });
                assert_eq!(actual.is_ok(), length == 8);
            }
        }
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
        let kernel = Dynamic::new(&g, &Default::default(), Default::default());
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
                .entries
                .borrow()
                .iter()
                .map(|e| e.bindings[&t])
                .collect::<Vec<_>>(),
            [5, 3]
        );
        assert!(needed(&kernel.source));
        Ok(())
    }
}
