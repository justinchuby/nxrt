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

use crate::blocks;
use nxrt_ir::dequantize_packed::Format;

#[derive(Debug, Clone, Copy)]
pub enum Bank {
    Gguf(Format),
    Qdq(DataType),
    Dual(DataType, DataType),
}

pub fn cases() -> impl Iterator<Item = (&'static str, Bank)> {
    use DataType::*;
    let quant = [
        Int8,
        Uint8,
        Int4,
        Uint4,
        Float8E4M3FN,
        Float8E4M3FNUZ,
        Float8E5M2,
        Float8E5M2FNUZ,
    ];
    CASES.into_iter().flat_map(move |op| {
        Format::ALL
            .iter()
            .copied()
            .map(Bank::Gguf)
            .chain(quant.into_iter().map(Bank::Qdq))
            .chain(
                quant
                    .into_iter()
                    .flat_map(move |x| quant.into_iter().map(move |w| Bank::Dual(x, w))),
            )
            .filter(move |b| matches!(b, Bank::Gguf(_)) == op.starts_with("Packed"))
            .map(move |b| (op, b))
    })
}

impl Bank {
    /// Encode the basis vector with scale 1/2. Use nonzero integer zero
    /// points and independent FP8 biases so swapping decoder formats fails.
    pub fn activation(self) -> Option<(DataType, Vec<u8>, u8)> {
        use DataType::*;
        let Self::Dual(x, _) = self else { return None };
        let mut bytes = vec![0; self.side()];
        let zero = match x {
            Int4 | Uint4 => {
                bytes = vec![0x11; self.side() / 2];
                bytes[0] = if x == Int4 { 0x1f } else { 0x13 };
                1
            }
            Int8 | Uint8 => {
                bytes.fill(1);
                bytes[0] = if x == Int8 { 0xff } else { 3 };
                1
            }
            _ => {
                bytes[0] = match x {
                    Float8E4M3FN => 0xc4,
                    Float8E5M2 => 0xc2,
                    Float8E4M3FNUZ => 0xcc,
                    Float8E5M2FNUZ => 0xc6,
                    _ => unreachable!(),
                };
                0
            }
        };
        Some((x, bytes, zero))
    }

    pub fn side(self) -> usize {
        match self {
            Self::Gguf(f) => f.block().0.max(32),
            Self::Qdq(_) | Self::Dual(..) => 32,
        }
    }
    fn payload(self) -> (DataType, Vec<u8>, u8) {
        let side = self.side();
        let count = side * side * 2;
        match self {
            Self::Gguf(f) => {
                let (n, size) = f.block();
                let mut block = blocks::reference_payload(f.name(), size);
                let mut payload = Vec::with_capacity(count / n * size);
                for i in 0..count / n {
                    // Vary a code lane per block without touching scale bytes.
                    let offset = match f {
                        Format::F8E4M3 => 0,
                        Format::Q8K => 4,
                        Format::Q2K => 16,
                        Format::Q3K
                        | Format::Q6K
                        | Format::Tq1_0
                        | Format::Tq2_0
                        | Format::Iq1M => 0,
                        Format::Q4K => 16,
                        Format::Q5K => 48,
                        Format::Q4_1 | Format::Q5_1 | Format::Q8_1 | Format::Nvfp4 => 4,
                        Format::Iq4Xs => 8,
                        Format::Mxfp4 => 1,
                        _ => 2,
                    };
                    block[offset] = ((i % side * 7 + i / side * 3) % 91 + 11) as u8;
                    payload.extend(&block);
                }
                (DataType::Uint8, payload, 0)
            }
            Self::Qdq(dtype) | Self::Dual(_, dtype) => {
                let codes = (0..count)
                    .map(|i| ((i / side * 3 + i % side * 5 + i / (side * side)) % 16) as u8);
                let (bytes, zero) = match dtype {
                    DataType::Int4 | DataType::Uint4 => {
                        let lanes = codes.collect::<Vec<_>>();
                        (lanes.chunks_exact(2).map(|p| p[0] | p[1] << 4).collect(), 1)
                    }
                    DataType::Int8 | DataType::Uint8 => {
                        (codes.map(|q| q.wrapping_sub(8)).collect(), 1)
                    }
                    _ => (codes.map(|q| 0x30 + q + (q % 2) * 128).collect(), 0),
                };
                (dtype, bytes, zero)
            }
        }
    }
}

pub fn graph(op: &str, direct: bool, encoding: Bank) -> Graph {
    let side = encoding.side();
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let packed = op.starts_with("Packed");
    let grouped = op.ends_with("GroupedMatMul");
    let conv = op == "PackedConv";
    let gather = op == "PackedGather";
    let gemm = op.ends_with("Gemm");
    let transpose = matches!(op, "PackedMatMul" | "QdqMatMul");
    let shape = if grouped {
        vec![2, side, side]
    } else if conv {
        vec![side, side, 1, 1]
    } else {
        vec![side, side]
    };
    let mut bank = shape.clone();
    if conv {
        bank.truncate(2);
    }
    let input_shape = if gather {
        vec![1]
    } else if conv {
        vec![1, side, 1, 1]
    } else {
        vec![1, side]
    };
    let x = g.create_named_value(
        "x",
        if let Bank::Dual(dtype, _) = encoding {
            dtype
        } else if gather {
            DataType::Int64
        } else {
            DataType::Float32
        },
        static_shape(input_shape),
    );
    g.add_input(x);
    let y_shape = if grouped {
        vec![1, 2, side]
    } else if conv {
        vec![1, side, 1, 1]
    } else {
        vec![1, side]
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
    let (dtype, mut bytes, zero) = encoding.payload();
    if !grouped {
        bytes.truncate(bytes.len() / 2);
    }
    let format = match encoding {
        Bank::Gguf(f) => f.name(),
        Bank::Qdq(_) | Bank::Dual(..) => "",
    };
    let w = if packed {
        init("bank", dtype, vec![bytes.len()], bytes)
    } else {
        init("codes", dtype, bank.clone(), bytes)
    };
    let mut args = vec![Some(x), Some(w)];
    if gather {
        args.swap(0, 1);
    }
    let activation = encoding.activation().map(|(dtype, _, zero)| {
        [
            Some(init(
                "x_scale",
                DataType::Float32,
                vec![],
                0.5f32.to_le_bytes().to_vec(),
            )),
            Some(init("x_zero", dtype, vec![], vec![zero])),
        ]
    });
    let mut params = Vec::new();
    if !packed {
        params.push(Some(init(
            "scale",
            DataType::Float32,
            vec![],
            1f32.to_le_bytes().to_vec(),
        )));
        params.push(Some(init("zero", dtype, vec![], vec![zero])));
        if direct {
            args.extend(&params);
            if let Some(ports) = activation {
                args.extend(ports);
            } else if !transpose {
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
            vec![side],
            2f32.to_le_bytes().repeat(side),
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
                .insert("bank_format".into(), Attribute::String(format.into()));
            node.attributes.insert(
                "bank_shape".into(),
                Attribute::Ints(bank.iter().map(|&d| d as i64).collect()),
            );
            node.attributes
                .insert("weight_shape".into(), Attribute::Ints(logical));
            if transpose {
                node.attributes.insert(
                    "weight_views".into(),
                    Attribute::Ints(vec![2, side as i64, side as i64, 1, 0]),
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
                .insert("format".into(), Attribute::String(format.into()));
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
        if let Some([scale, zero]) = activation {
            let a = g.create_named_value("activation", DataType::Float32, static_shape([1, side]));
            g.insert_node(Node::new(
                NodeId(2),
                "DequantizeLinear",
                vec![Some(x), scale, zero],
                vec![a],
            ));
            args[0] = Some(a);
        }
        args[usize::from(!gather)] = Some(weight);
        Node::new(
            NodeId(if activation.is_some() { 3 } else { 2 }),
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

/// Compute the dense table on a separate CPU provider from the same bytes.
/// A basis input then selects exactly one row or column without dot-product
/// tolerance, including both expert offsets in reversed order.
pub fn expected(op: &str, bank: Bank) -> anyhow::Result<Vec<f32>> {
    use nxrt_session::{InferenceSession, Tensor};
    let side = bank.side();
    let (dtype, payload, zero) = bank.payload();
    let dense: Vec<f32> = match bank {
        Bank::Gguf(f) => {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let x = g.create_named_value("bytes", DataType::Uint8, static_shape([payload.len()]));
            let y = g.create_named_value("out", DataType::Float32, static_shape([side * 2, side]));
            g.add_input(x);
            g.add_output(y);
            let mut dq = Node::new(NodeId(0), "DequantizePacked", vec![Some(x)], vec![y]);
            dq.attributes
                .insert("format".into(), Attribute::String(f.name().into()));
            dq.attributes.insert(
                "shape".into(),
                Attribute::Ints(vec![(2 * side) as i64, side as i64]),
            );
            g.insert_node(dq);
            let mut cpu = InferenceSession::builder()
                .model_graph(g, Arc::new(Default::default()))
                .execution_provider(Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?))
                .build()?;
            let bytes = Tensor::from_raw(dtype, vec![payload.len()], &payload)?;
            cpu.run(&[("bytes", &bytes)])?[0].to_vec_f32()
        }
        Bank::Qdq(dtype) | Bank::Dual(_, dtype) => (0..2 * side * side)
            .map(|i| {
                let b = payload[if matches!(dtype, DataType::Int4 | DataType::Uint4) {
                    i / 2
                } else {
                    i
                }];
                let q = match dtype {
                    DataType::Int4 => ((b << (4 * (1 - i % 2))) as i8 >> 4) as f32,
                    DataType::Uint4 => ((b >> (4 * (i % 2))) & 15) as f32,
                    DataType::Int8 => (b as i8) as f32,
                    DataType::Uint8 => b as f32,
                    _ => {
                        let (mantissa, bias) = match dtype {
                            DataType::Float8E4M3FN => (3, 7),
                            DataType::Float8E4M3FNUZ => (3, 8),
                            DataType::Float8E5M2 => (2, 15),
                            DataType::Float8E5M2FNUZ => (2, 16),
                            _ => unreachable!(),
                        };
                        let base = 1u8 << mantissa;
                        let sign = if b & 128 != 0 { -1.0 } else { 1.0 };
                        sign * (1. + f32::from(b % base) / f32::from(base))
                            * 2f32.powi(i32::from((b & 127) >> mantissa) - bias)
                    }
                };
                q - f32::from(zero)
            })
            .collect(),
    };
    let amplitude = match bank {
        Bank::Dual(DataType::Int4 | DataType::Int8, _) => -1.,
        Bank::Dual(DataType::Uint4 | DataType::Uint8, _) => 1.,
        Bank::Dual(_, _) => -1.5,
        _ => 1.,
    };
    let values = if op.ends_with("GroupedMatMul") {
        [&dense[side * side..side * side + side], &dense[..side]]
            .concat()
            .into_iter()
            .map(|v| amplitude * v)
            .collect()
    } else if op == "PackedGather" {
        dense[side * (side - 1)..side * side].to_vec()
    } else {
        let bias = if op.ends_with("Gemm") { 2. } else { 0. };
        (0..side)
            .map(|i| amplitude * dense[i * side] + bias)
            .collect()
    };
    Ok(values)
}
