//! Two flat single-row projections share one activation load. Apply Swish
//! and the product before publishing the reduced output.
use super::*;

static NATIVE_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, gw, uw) => {
            gate_proj = MatMul(x, gw)
            up_proj = MatMul(x, uw)
            out = SwiGLU(gate_proj, up_proj)
            return out
        }",
    )
});

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, gw, uw) => {
            gate_proj = MatMul(x, gw)
            swish = Swish(gate_proj)
            up_proj = MatMul(x, uw)
            out = Mul(swish, up_proj) | Mul(up_proj, swish)
            return out
        }",
    )
});

pub(super) struct Pair {
    pub activation: ValueId,
    pub gate: ValueId,
    pub up: ValueId,
    pub output: ValueId,
    pub private: [NodeId; 2],
    pub swish: Option<NodeId>,
}

pub(super) fn recognize(
    graph: &Graph,
    matcher: &MatchSession<'_>,
    mul: &Node,
    layouts: &HashMap<ValueId, Tensor>,
    skipped: &std::collections::HashSet<NodeId>,
) -> Option<Pair> {
    let native = nxrt_ir::standard_math::is_unit_swiglu(graph, mul);
    if !native
        && (mul.op_type != "Mul"
            || !mul.is_default_domain()
            || !mul.attributes.is_empty()
            || graph.effective_opset(mul)? < 7)
    {
        return None;
    }
    let mut found = None;
    let _ = matcher.visit_at(
        if native { &NATIVE_PATTERN } else { &PATTERN },
        mul.id(),
        closed_options(),
        |matched| {
            if !no_artifacts_or_overload(graph, &matched)
                || matched.nodes().iter().any(|id| skipped.contains(id))
            {
                return Ok(true);
            }
            let gate = capture_node(&matched, "gate_proj")?;
            let up = capture_node(&matched, "up_proj")?;
            let sw = if native {
                None
            } else {
                let id = capture_node(&matched, "swish")?;
                let swish = graph.node(id);
                if crate::elementwise::swish_alpha(swish, graph.effective_opset(swish).unwrap_or(0))
                    != Some(1.0)
                {
                    return Ok(true);
                }
                Some(id)
            };
            if gate == up
                || ![gate, up]
                    .iter()
                    .all(|&n| graph_float_matmul_fits_primitive(graph, graph.node(n)))
            {
                return Ok(true);
            }
            let x = capture_value(&matched, "x")?;
            let gw = capture_value(&matched, "gw")?;
            let uw = capture_value(&matched, "uw")?;
            let y = capture_value(&matched, "out")?;
            // Single-use K × N banks must already qualify for direct flat binding.
            let shape = |v| tensor(graph, v).ok().map(|t| t.shape());
            let Some([1, 1, k, n]) = shape(gw) else {
                return Ok(true);
            };
            let Some(words) = k.checked_mul(n) else {
                return Ok(true);
            };
            if k < 256
                || k % 64 != 0
                || n < 128
                || n % 128 != 0
                || shape(uw) != shape(gw)
                || shape(x) != Some([1, 1, 1, k])
                || ![gw, uw].iter().all(|w| {
                    layouts
                        .get(w)
                        .is_some_and(|t| t.shape() == [1, 1, 1, words])
                })
                || !matched.nodes().iter().all(|&id| {
                    graph.node(id).output_values().all(|v| {
                        graph.value(v).dtype() == DataType::Float32
                            && shape(v) == Some([1, 1, 1, n])
                    })
                })
            {
                return Ok(true);
            }
            found = Some(Pair {
                activation: x,
                gate: gw,
                up: uw,
                output: y,
                private: [gate, up],
                swish: sw,
            });
            Ok(false)
        },
    );
    found
}

pub(super) fn emit(
    builder: &mut Builder,
    a: &Value,
    gate_weights: &Value,
    up_weights: &Value,
    target: Tensor,
) -> Result<Value> {
    let inner = a.shape()[3];
    let cols = target.shape()[3];
    if inner < 256
        || inner % 64 != 0
        || cols < 128
        || cols % 128 != 0
        || a.shape() != [1, 1, 1, inner]
        || target.shape() != [1, 1, 1, cols]
        || !inner.checked_mul(cols).is_some_and(|words| {
            [gate_weights, up_weights]
                .iter()
                .all(|w| w.shape() == [1, 1, 1, words])
        })
    {
        return Err(invalid(format!(
            "flat SwiGLU requires one row and two flat K × N weight banks with K divisible by 64 and N by 128, got {:?} × ({:?}, {:?}) -> {:?}. Check the projection storage views",
            a.shape(),
            gate_weights.shape(),
            up_weights.shape(),
            target.shape()
        )));
    }
    let tiles = inner / 64;
    let partial = Tensor::new([1, 1, tiles, cols], Scalar::F32)?;
    let source = r#"
MAIN_FUNCTION($0) {
   int col=ucl::GetGlobalId<0>();
   int tile=ucl::GetGlobalId<1>();
   int pitch=args.output.Slices();
   if(col>=pitch || tile>=args.output.Width()) return;
   float4 sum=ucl::Init<float4>(0.0f);
   float4 acc=ucl::Init<float4>(0.0f);
   for(int j=0;j<16;++j) {
     int i=tile*16+j;
     float4 x=args.x.Read(0,0,i,0);
     int offset=4*i*pitch+col;
     sum+=x.x*args.gate_weights.Read(0,0,offset,0);
     acc+=x.x*args.up_weights.Read(0,0,offset,0);
     sum+=x.y*args.gate_weights.Read(0,0,offset+pitch,0);
     acc+=x.y*args.up_weights.Read(0,0,offset+pitch,0);
     sum+=x.z*args.gate_weights.Read(0,0,offset+2*pitch,0);
     acc+=x.z*args.up_weights.Read(0,0,offset+2*pitch,0);
     sum+=x.w*args.gate_weights.Read(0,0,offset+3*pitch,0);
     acc+=x.w*args.up_weights.Read(0,0,offset+3*pitch,0);
   }
   args.output.Write(sum,tile,0,col,0);
   args.up_tiles.Write(acc,tile,0,col,0);
}
"#;
    let reduce = r#"
MAIN_FUNCTION($0) {
   int lane=ucl::GetGlobalId<0>(),col=ucl::GetGlobalId<1>();
   if(col>=args.output.Slices()) return;
   float4 sum=ucl::Init<float4>(0.0f);
   float4 acc=ucl::Init<float4>(0.0f);
   for(int k=lane;k<args.gate_parts.Width();k+=32) sum+=args.gate_parts.Read(k,0,col,0);
   for(int k=lane;k<args.up_parts.Width();k+=32) acc+=args.up_parts.Read(k,0,col,0);
   sum.x=ucl::SubGroupReduceAdd(sum.x);
   acc.x=ucl::SubGroupReduceAdd(acc.x);
   sum.y=ucl::SubGroupReduceAdd(sum.y);
   acc.y=ucl::SubGroupReduceAdd(acc.y);
   sum.z=ucl::SubGroupReduceAdd(sum.z);
   acc.z=ucl::SubGroupReduceAdd(acc.z);
   sum.w=ucl::SubGroupReduceAdd(sum.w);
   acc.w=ucl::SubGroupReduceAdd(acc.w);
   if(lane==0) {
     float4 e=exp(-abs(sum));
     float4 gate=select(e/(1.0f+e),1.0f/(1.0f+e),sum>=0.0f);
     args.output.Write((sum*gate)*acc,0,0,col,0);
   }
}
"#;
    // SAFETY: K is divisible by 64 and N by 128. Each tile reads exactly
    // 64 rows of N weights. Reduction has one 32-lane group per output slice.
    unsafe {
        let p = builder.shader(
            source,
            &[
                (c"x", a),
                (c"gate_weights", gate_weights),
                (c"up_weights", up_weights),
            ],
            &[(c"output", partial), (c"up_tiles", partial)],
            Some([cols as u32 / 4, tiles as u32, 1]),
            Some([32, 1, 1]),
        )?;
        let out = builder.shader(
            reduce,
            &[(c"gate_parts", &p[0]), (c"up_parts", &p[1])],
            &[(c"output", target)],
            Some([32, cols as u32 / 4, 1]),
            Some([32, 1, 1]),
        )?;
        Ok(out[0].clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    fn graph(k: usize, n: usize, reverse: bool, alpha: f32) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, gw, uw, gate, up, sw, y] = [[1, k], [k, n], [k, n], [1, n], [1, n], [1, n], [1, n]]
            .map(|s| g.create_value(DataType::Float32, static_shape(s)));
        g.set_inputs(vec![x, gw, uw]);
        g.set_outputs(vec![y]);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(gw)],
            vec![gate],
        ));
        g.insert_node(Node::new(
            NodeId(1),
            "MatMul",
            vec![Some(x), Some(uw)],
            vec![up],
        ));
        let mut act = Node::new(NodeId(2), "Swish", vec![Some(gate)], vec![sw]);
        if alpha != 1. {
            act.attributes
                .insert("alpha".into(), Attribute::Float(alpha));
        }
        g.insert_node(act);
        let inputs = if reverse { [up, sw] } else { [sw, up] };
        g.insert_node(Node::new(
            NodeId(3),
            "Mul",
            inputs.map(Some).to_vec(),
            vec![y],
        ));
        g.validate().unwrap();
        g
    }

    fn native_graph(k: usize, n: usize, alpha: f32) -> Graph {
        let mut g = graph(k, n, false, 1.);
        let gate = g.node(NodeId(2)).inputs()[0];
        g.replace_input(NodeId(3), 0, gate);
        g.remove_node(NodeId(2));
        let mut node = g.node_mut(NodeId(3));
        node.set_op_type("SwiGLU");
        node.attributes_mut()
            .insert("alpha".into(), Attribute::Float(alpha));
        g.validate().unwrap();
        g
    }

    #[test]
    fn only_closed_flat_unit_swish_pairs_fuse() {
        let flat = Tensor::new([1, 1, 1, 320 * 384], Scalar::F32).unwrap();
        let matches = |g: &Graph, layout: Tensor| {
            let banks = HashMap::from([(g.inputs()[1], flat), (g.inputs()[2], layout)]);
            recognize(
                g,
                &MatchSession::new(g).unwrap(),
                g.node(g.value(g.outputs()[0]).producer().unwrap()),
                &banks,
                &Default::default(),
            )
            .is_some()
        };
        assert!(matches(&native_graph(320, 384, 1.), flat));
        assert!(!matches(&native_graph(320, 384, 0.5), flat));
        for reverse in [false, true] {
            let g = graph(320, 384, reverse, 1.);
            // A producer may supply the original product, a standardized
            // Swish, or the entire SwiGLU. Verify the final compound match
            // after the real shared passes, including both operand orders.
            let mut decomposed = g.clone();
            let gate = decomposed.node(NodeId(2)).inputs()[0].unwrap();
            let out = decomposed.node(NodeId(2)).outputs()[0].unwrap();
            let sig = decomposed.create_value(DataType::Float32, static_shape([1, 384]));
            decomposed.replace_node(
                NodeId(2),
                Node::new(NodeId(2), "Sigmoid", vec![Some(gate)], vec![sig]),
            );
            let args = if reverse { [sig, gate] } else { [gate, sig] };
            decomposed.insert_node(Node::new(
                NodeId(0),
                "Mul",
                args.map(Some).to_vec(),
                vec![out],
            ));
            decomposed.validate().unwrap();
            use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
            assert!(nxrt_optimizer::standard_fusion::LocalSwish::applicable(
                &decomposed
            ));
            nxrt_optimizer::standard_fusion::LocalSwish
                .run(&mut decomposed, &PassContext::new())
                .unwrap();
            assert!(matches(&decomposed, flat));
            nxrt_optimizer::StandardOpFusion::new()
                .run(&mut decomposed, &PassContext::new())
                .unwrap();
            assert!(decomposed.nodes().values().any(|n| n.op_type == "SwiGLU"));
            assert!(matches(&decomposed, flat));
            assert!(matches(&g, flat));
            assert!(!matches(
                &g,
                Tensor::new([1, 1, 320, 384], Scalar::F32).unwrap()
            ));
            assert!(!matches(&graph(320, 384, reverse, 0.5), flat));
            for id in 0..3 {
                let mut g = graph(320, 384, reverse, 1.);
                let extra = g.node(NodeId(id)).outputs()[0].unwrap();
                g.add_output(extra);
                assert!(!matches(&g, flat));
            }
        }
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_flat_swiglu_matches_dense_reference() -> anyhow::Result<()> {
        for (k, n, reverse) in [(320, 384, false), (2112, 128, true)] {
            let g = if reverse {
                graph(k, n, reverse, 1.)
            } else {
                native_graph(k, n, 1.)
            };
            let data = |len: usize, modulus: usize| {
                (0..len)
                    .map(|i| ((i % modulus) as f32 - (modulus / 2) as f32) / 16.)
                    .collect::<Vec<_>>()
            };
            let x = data(k, 11);
            let gate = data(k * n, 17);
            let up = data(k * n, 13);
            let result = run_static_metal(&g, &[&x, &gate, &up])?;
            for (j, v) in result.into_iter().enumerate() {
                let dot = |w: &[f32]| {
                    x.iter()
                        .enumerate()
                        .map(|(i, &a)| a * w[i * n + j])
                        .sum::<f32>()
                };
                let z = dot(&gate);
                let expected = z / (1. + (-z).exp()) * dot(&up);
                assert!(
                    (v - expected).abs() <= 1e-5 * (1. + expected.abs()),
                    "K={k} N={n} column {j}: {v} vs {expected}"
                );
            }
        }
        Ok(())
    }
}
