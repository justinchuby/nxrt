//! A stateless Linear whose original weights can be bound or packaged externally.
use nxrt_ir::{DataType, Graph};
use nxrt_mobius::{
    builder::{GraphBuilder, Limits, Module, Parameter},
    component::{ComponentArtifact, TensorBinding},
    nn::Linear,
};

pub const INPUT: [f32; 6] = [2., -1., 3., -3., 4., 1.];
pub const WEIGHT: [f32; 12] = [1., 2., -1., -2., 1., 3., 0., -3., 2., 4., -1., 1.];
pub const BIAS: [f32; 4] = [0.5, -1.5, 2., -0.25];

pub fn expected(with_bias: bool) -> [f32; 8] {
    match with_bias {
        false => [-3., 4., 9., 12., 4., 13., -10., -15.],
        true => [-2.5, 2.5, 11., 11.75, 4.5, 11.5, -8., -15.25],
    }
}

pub fn parameters(
    with_bias: bool,
) -> impl Iterator<Item = (&'static str, &'static [usize], &'static [f32])> {
    [("weight", &[4, 3][..], WEIGHT.as_slice())]
        .into_iter()
        .chain(with_bias.then_some(("bias", &[4][..], BIAS.as_slice())))
}

pub fn graph(with_bias: bool) -> Graph {
    component(with_bias).into_parts().0
}

pub fn component(with_bias: bool) -> ComponentArtifact {
    let parameter = |(name, shape, _): (&str, &[usize], &[f32])| {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        })
    };
    let mut parameters = parameters(with_bias).map(parameter);
    let linear = Linear::new(
        parameters.next().unwrap(),
        parameters.next(),
        DataType::Float32,
    )
    .unwrap();
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 0,
    });
    let x = graph
        .input("x", DataType::Float32, vec![2.into(), 3.into()])
        .unwrap();
    let out = linear.forward(&mut graph.ops(), x).unwrap();
    graph.output("out", &out).unwrap();
    graph.finish_component().unwrap()
}

pub fn safetensors(with_bias: bool) -> Vec<u8> {
    safetensors_from(parameters(with_bias))
}

pub fn safetensors_from<'a>(
    parameters: impl IntoIterator<Item = (&'a str, &'a [usize], &'a [f32])>,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in parameters {
        let start = data.len();
        data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.into(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(data);
    bytes
}
