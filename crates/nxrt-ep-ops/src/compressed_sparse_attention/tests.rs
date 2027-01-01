use super::*;
use crate::block_dequant::{decode_e2m1, decode_e4m3fn, decode_e8m0_scale};
use crate::testutil::Owned;
use nxrt_ir::{Attribute, Graph, NodeId, static_shape};

fn kernel(
    ratio: i64,
    cache_format: Option<&str>,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    kernel_with_rope_dim(ratio, cache_format, 0, shapes)
}

fn kernel_with_rope_dim(
    ratio: i64,
    cache_format: Option<&str>,
    qk_rope_head_dim: usize,
    shapes: &[Vec<usize>],
) -> Result<Box<dyn Kernel>> {
    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let cache_dtype = if cache_format.unwrap_or("f32") == "f32" {
        DataType::Float32
    } else {
        DataType::Uint8
    };
    let input_specs = [
        ("query", DataType::Float32),
        ("cache", cache_dtype),
        ("indices", DataType::Int32),
        ("head_sink", DataType::Float32),
    ];
    let inputs = input_specs
        .iter()
        .zip(shapes)
        .map(|((name, dtype), shape)| {
            Some(graph.create_named_value(*name, *dtype, static_shape(shape.iter().copied())))
        })
        .collect();
    let output = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(shapes[0].iter().copied()),
    );
    let mut node = nxrt_ir::Node::new(NodeId(0), OP, inputs, vec![output]);
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(shapes[0][2] as i64));
    node.attributes
        .insert("head_dim".into(), Attribute::Int(shapes[0][3] as i64));
    node.attributes.insert(
        "qk_rope_head_dim".into(),
        Attribute::Int(qk_rope_head_dim as i64),
    );
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(ratio));
    if ratio == 4 {
        node.attributes
            .insert("index_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("index_head_dim".into(), Attribute::Int(128));
        node.attributes
            .insert("index_topk".into(), Attribute::Int(512));
    }
    if let Some(format) = cache_format {
        node.attributes
            .insert("cache_format".into(), Attribute::String(format.into()));
    }
    CompressedSparseAttentionFactory.create_assembled_cache_reference(&node, shapes)
}

fn stateful_node(graph: &mut Graph, ratio: i64, input_count: usize, output_count: usize) -> Node {
    let inputs = (0..input_count)
        .map(|index| {
            Some(graph.create_named_value(
                format!("input_{index}"),
                DataType::Float32,
                static_shape([]),
            ))
        })
        .collect();
    let outputs = (0..output_count)
        .map(|index| {
            graph.create_named_value(
                format!("output_{index}"),
                DataType::Float32,
                static_shape([]),
            )
        })
        .collect();
    let mut node = Node::new(NodeId(0), OP, inputs, outputs);
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(1));
    node.attributes
        .insert("head_dim".into(), Attribute::Int(512));
    node.attributes
        .insert("qk_rope_head_dim".into(), Attribute::Int(64));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(ratio));
    if ratio == 4 {
        node.attributes
            .insert("index_num_heads".into(), Attribute::Int(1));
        node.attributes
            .insert("index_head_dim".into(), Attribute::Int(128));
        node.attributes
            .insert("index_topk".into(), Attribute::Int(1));
    }
    node
}

fn run_reference(
    ratio: i64,
    cache_format: Option<&str>,
    query: &Owned,
    cache: &Owned,
    indices: &Owned,
    sink: &Owned,
) -> Vec<f32> {
    let shapes = vec![
        query.shape.clone(),
        cache.shape.clone(),
        indices.shape.clone(),
        sink.shape.clone(),
    ];
    let kernel = kernel(ratio, cache_format, &shapes).unwrap();
    let mut output = Owned::zeros_f32(&query.shape);
    kernel
        .execute(
            &[query.view(), cache.view(), indices.view(), sink.view()],
            &mut [output.view_mut()],
        )
        .unwrap();
    output.to_f32()
}

struct StatefulOutputs {
    y: Owned,
    cache: Owned,
    carry: Owned,
}

struct Ratio4Outputs {
    y: Owned,
    cache: Owned,
    carry: Owned,
    index: Owned,
    index_carry: Owned,
    selected: Owned,
}

#[allow(clippy::too_many_arguments)]
fn run_ratio128_stateful(
    query: &Owned,
    current_kv: &Owned,
    compressor_kv: &Owned,
    compressor_gate: &Owned,
    compressor_ape: &Owned,
    compressor_norm: &Owned,
    past_cache: &Owned,
    past_carry: &Owned,
    seqlens: &Owned,
    total: &Owned,
    sink: &Owned,
) -> StatefulOutputs {
    let inputs = [
        query,
        current_kv,
        compressor_kv,
        compressor_gate,
        compressor_ape,
        compressor_norm,
        past_cache,
        past_carry,
        seqlens,
        total,
        sink,
    ];
    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let node_inputs = FROZEN_V1_REQUIRED_INPUT_NAMES
        .iter()
        .zip(inputs)
        .map(|(name, input)| {
            Some(graph.create_named_value(
                *name,
                input.dtype,
                static_shape(input.shape.iter().copied()),
            ))
        })
        .collect();
    let next_records = usize::try_from(total.to_i64()[0]).unwrap() / 128;
    let outputs = [
        graph.create_named_value(
            "Y",
            DataType::Float32,
            static_shape(query.shape.iter().copied()),
        ),
        graph.create_named_value(
            "present_compressed_kv",
            DataType::Uint8,
            static_shape([query.shape[0], next_records, past_cache.shape[2]]),
        ),
        graph.create_named_value(
            "present_compression_carry",
            DataType::Float32,
            static_shape(past_carry.shape.iter().copied()),
        ),
    ];
    let mut node = Node::new(NodeId(0), OP, node_inputs, outputs.to_vec());
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(query.shape[2] as i64));
    node.attributes
        .insert("head_dim".into(), Attribute::Int(query.shape[3] as i64));
    node.attributes
        .insert("qk_rope_head_dim".into(), Attribute::Int(64));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(128));
    node.attributes.insert(
        "cache_format".into(),
        Attribute::String("fp8_e4m3_block64".into()),
    );
    let input_shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = CompressedSparseAttentionFactory
        .create(&node, &input_shapes)
        .unwrap();
    let mut result = StatefulOutputs {
        y: Owned::zeros_f32(&query.shape),
        cache: Owned::zeros(
            DataType::Uint8,
            &[query.shape[0], next_records, past_cache.shape[2]],
        ),
        carry: Owned::zeros(DataType::Float32, &past_carry.shape),
    };
    let input_views = inputs.iter().map(|input| input.view()).collect::<Vec<_>>();
    kernel
        .execute(
            &input_views,
            &mut [
                result.y.view_mut(),
                result.cache.view_mut(),
                result.carry.view_mut(),
            ],
        )
        .unwrap();
    result
}

#[allow(clippy::too_many_arguments)]
fn run_ratio4_stateful(
    query: &Owned,
    current_kv: &Owned,
    compressor_kv: &Owned,
    compressor_gate: &Owned,
    compressor_ape: &Owned,
    compressor_norm: &Owned,
    past_cache: &Owned,
    past_carry: &Owned,
    seqlens: &Owned,
    total: &Owned,
    sink: &Owned,
    index_query: &Owned,
    index_weight: &Owned,
    index_compressor_kv: &Owned,
    index_compressor_gate: &Owned,
    index_compressor_ape: &Owned,
    index_compressor_norm: &Owned,
    past_index: &Owned,
    past_index_carry: &Owned,
    topk: usize,
) -> Ratio4Outputs {
    let inputs = [
        query,
        current_kv,
        compressor_kv,
        compressor_gate,
        compressor_ape,
        compressor_norm,
        past_cache,
        past_carry,
        seqlens,
        total,
        sink,
        index_query,
        index_weight,
        index_compressor_kv,
        index_compressor_gate,
        index_compressor_ape,
        index_compressor_norm,
        past_index,
        past_index_carry,
    ];
    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let names = [
        "query",
        "current_kv",
        "compressor_kv",
        "compressor_gate",
        "compressor_ape",
        "compressor_norm",
        "past_compressed_kv",
        "past_compression_carry",
        "seqlens_k",
        "total_sequence_length",
        "head_sink",
        "index_query",
        "index_weight",
        "index_compressor_kv",
        "index_compressor_gate",
        "index_compressor_ape",
        "index_compressor_norm",
        "past_index_key",
        "past_index_carry",
    ];
    let node_inputs = names
        .iter()
        .zip(inputs)
        .map(|(name, input)| {
            Some(graph.create_named_value(
                *name,
                input.dtype,
                static_shape(input.shape.iter().copied()),
            ))
        })
        .collect();
    let next_records = usize::try_from(total.to_i64()[0]).unwrap() / 4;
    let selected_width = topk.min(next_records);
    let outputs = [
        graph.create_named_value(
            "Y",
            DataType::Float32,
            static_shape(query.shape.iter().copied()),
        ),
        graph.create_named_value(
            "present_compressed_kv",
            DataType::Uint8,
            static_shape([query.shape[0], next_records, past_cache.shape[2]]),
        ),
        graph.create_named_value(
            "present_compression_carry",
            DataType::Float32,
            static_shape(past_carry.shape.iter().copied()),
        ),
        graph.create_named_value(
            "present_index_key",
            DataType::Uint8,
            static_shape([query.shape[0], next_records, past_index.shape[2]]),
        ),
        graph.create_named_value(
            "present_index_carry",
            DataType::Float32,
            static_shape(past_index_carry.shape.iter().copied()),
        ),
        graph.create_named_value(
            "selected_indices",
            DataType::Int32,
            static_shape([
                query.shape[0],
                index_query.shape[2],
                query.shape[1],
                selected_width,
            ]),
        ),
    ];
    let mut node = Node::new(NodeId(0), OP, node_inputs, outputs.to_vec());
    node.set_domain("pkg.nxrt._private");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(query.shape[2] as i64));
    node.attributes
        .insert("head_dim".into(), Attribute::Int(query.shape[3] as i64));
    node.attributes
        .insert("qk_rope_head_dim".into(), Attribute::Int(64));
    node.attributes
        .insert("compression_ratio".into(), Attribute::Int(4));
    node.attributes.insert(
        "index_num_heads".into(),
        Attribute::Int(index_query.shape[2] as i64),
    );
    node.attributes.insert(
        "index_head_dim".into(),
        Attribute::Int(index_query.shape[3] as i64),
    );
    node.attributes
        .insert("index_topk".into(), Attribute::Int(topk as i64));
    node.attributes.insert(
        "cache_format".into(),
        Attribute::String("fp8_e4m3_block64".into()),
    );
    let input_shapes = inputs
        .iter()
        .map(|input| input.shape.clone())
        .collect::<Vec<_>>();
    let kernel = CompressedSparseAttentionFactory
        .create(&node, &input_shapes)
        .unwrap();
    let mut result = Ratio4Outputs {
        y: Owned::zeros_f32(&query.shape),
        cache: Owned::zeros(
            DataType::Uint8,
            &[query.shape[0], next_records, past_cache.shape[2]],
        ),
        carry: Owned::zeros(DataType::Float32, &past_carry.shape),
        index: Owned::zeros(
            DataType::Uint8,
            &[query.shape[0], next_records, past_index.shape[2]],
        ),
        index_carry: Owned::zeros(DataType::Float32, &past_index_carry.shape),
        selected: Owned::zeros(
            DataType::Int32,
            &[
                query.shape[0],
                index_query.shape[2],
                query.shape[1],
                selected_width,
            ],
        ),
    };
    let input_views = inputs.iter().map(|input| input.view()).collect::<Vec<_>>();
    kernel
        .execute(
            &input_views,
            &mut [
                result.y.view_mut(),
                result.cache.view_mut(),
                result.carry.view_mut(),
                result.index.view_mut(),
                result.index_carry.view_mut(),
                result.selected.view_mut(),
            ],
        )
        .unwrap();
    result
}

fn ratio128_f32_claim_metadata() -> (Vec<Shape>, Vec<DataType>) {
    let shapes = vec![
        static_shape([1, 1, 1, 512]),
        static_shape([1, 1, 512]),
        static_shape([1, 1, 512]),
        static_shape([1, 1, 512]),
        static_shape([128, 512]),
        static_shape([512]),
        static_shape([1, 0, 512]),
        static_shape([1, 128, 2, 512]),
        static_shape([1]),
        static_shape([]),
        static_shape([1]),
    ];
    let mut dtypes = vec![DataType::Float32; 11];
    dtypes[8] = DataType::Int32;
    dtypes[9] = DataType::Int64;
    (shapes, dtypes)
}

mod attention;
mod geometry;
mod state;
