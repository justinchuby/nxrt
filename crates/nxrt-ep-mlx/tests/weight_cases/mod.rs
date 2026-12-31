//! Standard source graphs and independently authored one-node MLX equivalents.
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape};
use std::sync::Arc;

pub const CASES: [&str; 8] = [
    "PackedMatMul",
    "PackedGemm",
    "PackedGroupedMatMul",
    "PackedConv",
    "PackedGather",
    "QdqMatMul",
    "QdqGemm",
    "QdqGroupedMatMul",
];

pub fn graph(op: &str, direct: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let packed = op.starts_with("Packed");
    let grouped = op.ends_with("GroupedMatMul");
    let conv = op == "PackedConv";
    let gather = op == "PackedGather";
    let gemm = op.ends_with("Gemm");
    let transpose = matches!(op, "PackedMatMul" | "QdqMatMul");
    let shape = if grouped {
        vec![2, 32, 32]
    } else if conv {
        vec![32, 32, 1, 1]
    } else {
        vec![32, 32]
    };
    let mut bank = shape.clone();
    if conv {
        bank.truncate(2);
    }
    let input_shape = if gather {
        vec![1]
    } else if conv {
        vec![1, 32, 1, 1]
    } else {
        vec![1, 32]
    };
    let x = g.create_named_value(
        "x",
        if gather {
            DataType::Int64
        } else {
            DataType::Float32
        },
        static_shape(input_shape),
    );
    g.add_input(x);
    let y_shape = if grouped {
        vec![1, 2, 32]
    } else if conv {
        vec![1, 32, 1, 1]
    } else {
        vec![1, 32]
    };
    let y = g.create_named_value("y", DataType::Float32, static_shape(y_shape));
    g.add_output(y);
    let mut init = |name: &str, dtype, dims: Vec<usize>, data| {
        let v = g.create_named_value(name, dtype, static_shape(dims.iter().copied()));
        g.set_initializer(
            v,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, dims, data))),
        );
        v
    };
    // W[e,r,c] = e*32 + 2*r + c, with a zero point of 1 in the QDQ case.
    let mut bytes = Vec::new();
    for row in 0..if grouped { 64 } else { 32 } {
        if packed {
            bytes.extend(half::f16::ONE.to_le_bytes());
        }
        bytes.extend((0..32).map(|col| row / 32 * 32 + (row % 32) * 2 + col + u8::from(!packed)));
    }
    let w = if packed {
        init("bank", DataType::Uint8, vec![bytes.len()], bytes)
    } else {
        init("codes", DataType::Int8, bank.clone(), bytes)
    };
    let mut args = vec![Some(x), Some(w)];
    if gather {
        args.swap(0, 1);
    }
    let mut params = Vec::new();
    if !packed {
        params.push(Some(init(
            "scale",
            DataType::Float32,
            vec![],
            1f32.to_le_bytes().to_vec(),
        )));
        params.push(Some(init("zero", DataType::Int8, vec![], vec![1])));
        if direct {
            args.extend(&params);
            if !transpose {
                args.extend([None, None]);
            }
        }
    }
    if grouped {
        args.push(Some(init(
            "ids",
            DataType::Int64,
            vec![1, 2],
            [1i64, 0].into_iter().flat_map(i64::to_le_bytes).collect(),
        )));
    }
    if gemm {
        args.push(Some(init(
            "bias",
            DataType::Float32,
            vec![32],
            2f32.to_le_bytes().repeat(32),
        )));
    }
    let logical: Vec<_> = shape.iter().map(|&d| d as i64).collect();
    let dims = (conv && !direct).then(|| {
        init(
            "dims",
            DataType::Int64,
            vec![4],
            logical.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    });
    let mut call = if direct {
        let domain = "pkg.nxrt._private.mlx";
        g.set_opset_import(domain, 1);
        let mut node = Node::new(NodeId(0), op, args, vec![y]).with_domain(domain);
        if packed {
            node.attributes
                .insert("bank_format".into(), Attribute::String("gguf:q8_0".into()));
            node.attributes.insert(
                "bank_shape".into(),
                Attribute::Ints(bank.iter().map(|&d| d as i64).collect()),
            );
            node.attributes
                .insert("weight_shape".into(), Attribute::Ints(logical));
            if transpose {
                node.attributes.insert(
                    "weight_views".into(),
                    Attribute::Ints(vec![2, 32, 32, 1, 0]),
                );
            }
        } else {
            node.attributes.insert(
                "weight_transposed".into(),
                Attribute::Int(i64::from(transpose)),
            );
        }
        node
    } else {
        let decoded = g.create_named_value(
            "decoded",
            DataType::Float32,
            static_shape(bank.iter().copied()),
        );
        let mut ports = vec![Some(w)];
        ports.extend(params);
        let mut dq = Node::new(
            NodeId(0),
            if packed {
                "DequantizePacked"
            } else {
                "DequantizeLinear"
            },
            ports,
            vec![decoded],
        );
        if packed {
            dq.attributes
                .insert("format".into(), Attribute::String("gguf:q8_0".into()));
            dq.attributes.insert(
                "shape".into(),
                Attribute::Ints(bank.iter().map(|&d| d as i64).collect()),
            );
        }
        g.insert_node(dq);
        let weight = if let Some(dims) = dims {
            let view = g.create_named_value("view", DataType::Float32, static_shape(shape));
            g.insert_node(Node::new(
                NodeId(1),
                "Reshape",
                vec![Some(decoded), Some(dims)],
                vec![view],
            ));
            view
        } else if transpose {
            let view = g.create_named_value("view", DataType::Float32, static_shape(shape));
            let mut t = Node::new(NodeId(1), "Transpose", vec![Some(decoded)], vec![view]);
            t.attributes
                .insert("perm".into(), Attribute::Ints(vec![1, 0]));
            g.insert_node(t);
            view
        } else {
            decoded
        };
        args[usize::from(!gather)] = Some(weight);
        Node::new(
            NodeId(2),
            op.trim_start_matches("Packed").trim_start_matches("Qdq"),
            args,
            vec![y],
        )
    };
    if gemm {
        call.attributes.insert("transB".into(), Attribute::Int(1));
    }
    g.insert_node(call);
    g
}

pub fn expected(op: &str) -> Vec<f32> {
    if op.ends_with("GroupedMatMul") {
        return (32..64).chain(0..32).map(|v| v as f32).collect();
    }
    if op == "PackedGather" {
        return (62..94).map(|v| v as f32).collect();
    }
    let bias = if op.ends_with("Gemm") { 2 } else { 0 };
    (0..32).map(|i| (i * 2 + bias) as f32).collect()
}
