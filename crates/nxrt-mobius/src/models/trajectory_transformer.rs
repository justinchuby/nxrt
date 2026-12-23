//! Stateless causal transformer over interleaved return, observation and action steps.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, read_parameter_rows},
};
use nxrt_ir::{Attribute, DataType, Graph};

const DTYPE: DataType = DataType::Float32;

pub struct TrajectoryLayer {
    pub attention_norm: LayerNorm,
    pub qkv: Linear,
    pub attention_output: Linear,
    pub attention_scale: f32,
    pub ffn_norm: LayerNorm,
    pub up: Linear,
    pub down: Linear,
}

pub struct TrajectoryTransformer {
    pub state_width: usize,
    pub action_width: usize,
    pub hidden: usize,
    pub heads: usize,
    pub max_steps: usize,
    pub timestep_embedding: Parameter,
    pub position_embedding: Parameter,
    pub return_embedding: Linear,
    pub state_embedding: Linear,
    pub action_embedding: Linear,
    pub embedding_norm: LayerNorm,
    pub layers: Vec<TrajectoryLayer>,
    pub activation: Activation,
    pub output_norm: LayerNorm,
    pub state_head: Linear,
    pub action_head: Linear,
    pub return_head: Linear,
    pub action_tanh: bool,
}

impl TrajectoryTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let hidden = i64::try_from(self.hidden)
            .ok()
            .filter(|n| *n > 0 && *n <= i64::MAX / 3);
        let heads = i64::try_from(self.heads).ok().filter(|n| *n > 0);
        let (Some(hidden), Some(heads)) = (hidden, heads) else {
            return Err(MobiusError::InvalidArgument(
                "trajectory hidden and head dimensions must be positive and fit Int64 triplets"
                    .into(),
            ));
        };
        if hidden % heads != 0
            || self.layers.is_empty()
            || self.state_width == 0
            || self.action_width == 0
        {
            return Err(MobiusError::InvalidArgument("trajectory transformer needs input widths, layers, and hidden size divisible by the number of heads".into()));
        }
        let max_steps = i64::try_from(self.max_steps)
            .ok()
            .filter(|n| *n > 0 && *n <= i64::MAX / 3)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "trajectory max_steps must be positive and fit Int64 triplets".into(),
                )
            })?;
        let time_count = self
            .timestep_embedding
            .binding()
            .logical_shape
            .first()
            .copied()
            .and_then(|n| i64::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "trajectory timestep embedding needs a positive Int64 row count".into(),
                )
            })?;
        let mut graph = GraphBuilder::new(limits);
        let steps = graph.symbol("steps")?;
        let shape = vec![1usize.into(), steps];
        let input_shape = |width: usize| {
            let mut s = shape.clone();
            s.push(width.into());
            s
        };
        let states = graph.input("states", DTYPE, input_shape(self.state_width))?;
        let actions = graph.input("actions", DTYPE, input_shape(self.action_width))?;
        let returns = graph.input("returns_to_go", DTYPE, input_shape(1))?;
        let timesteps = graph.input("timesteps", DataType::Int64, shape.clone())?;
        let mask = graph.input("attention_mask", DataType::Int64, shape)?;
        let (mut x, keep) = graph.ops().with_scope("trajectory_embeddings", |op| {
            let shape = op.shape(&timesteps)?;
            let count = gather(op, &shape, 1, 0)?;
            let steps = op.onnx(
                "Range",
                &[Input::I64(0), (&count).into(), Input::I64(1)],
                &[],
            )?;
            let within = op.onnx("Less", &[(&steps).into(), Input::I64(max_steps)], &[])?;
            let nonnegative =
                op.onnx("GreaterOrEqual", &[(&timesteps).into(), Input::I64(0)], &[])?;
            let valid = op.onnx("And", &[(&within).into(), (&nonnegative).into()], &[])?;
            // Gather accepts negative indices, but trajectory timestep IDs must be nonnegative.
            let ids = op.onnx(
                "Where",
                &[(&valid).into(), (&timesteps).into(), Input::I64(time_count)],
                &[],
            )?;
            let time = read_parameter_rows(op, &self.timestep_embedding, &ids, DTYPE)?;
            let returns = self.return_embedding.forward(op, returns)?;
            let states = self.state_embedding.forward(op, states)?;
            let actions = self.action_embedding.forward(op, actions)?;
            let mut rows = Vec::new();
            for x in [&returns, &states, &actions] {
                let x = op.add(x, &time)?;
                rows.push(unsqueeze(op, &x, &[2])?);
            }
            let args = rows.iter().map(Input::Value).collect::<Vec<_>>();
            let x = op.onnx("Concat", &args, &[("axis", Attribute::Int(2))])?;
            let x = op.reshape_to(&x, &[1, -1, hidden])?;
            let x = self.embedding_norm.forward(op, x)?;
            let table = op.parameter(&self.position_embedding)?;
            let zero = gather(op, &table, 0, 0)?;
            let zero = op.cast(&zero, DTYPE)?;
            let x = op.add(&x, &zero)?;

            let mask = unsqueeze(op, &mask, &[2])?;
            let mask = op.onnx(
                "Concat",
                &[(&mask).into(), (&mask).into(), (&mask).into()],
                &[("axis", Attribute::Int(2))],
            )?;
            let mask = op.reshape_to(&mask, &[-1])?;
            let len = op.shape(&mask)?;
            let len = gather(op, &len, 0, 0)?;
            let ordinals = op.onnx("Range", &[Input::I64(0), (&len).into(), Input::I64(1)], &[])?;
            let queries = unsqueeze(op, &ordinals, &[1])?;
            let keys = unsqueeze(op, &ordinals, &[0])?;
            let causal = op.onnx("GreaterOrEqual", &[(&queries).into(), (&keys).into()], &[])?;
            let valid = op.onnx("Equal", &[(&mask).into(), Input::I64(1)], &[])?;
            let keep = op.onnx("And", &[(&causal).into(), (&valid).into()], &[])?;
            Ok((x, keep))
        })?;
        let head_width = hidden / heads;
        for (index, layer) in self.layers.iter().enumerate() {
            x = graph
                .ops()
                .with_scope(format!("trajectory_layers/{index}"), |op| {
                    let norm = layer.attention_norm.forward(op, x.clone())?;
                    let packed = layer.qkv.forward(op, norm)?;
                    let packed = op.reshape_to(&packed, &[1, -1, 3, heads, head_width])?;
                    let q = gather(op, &packed, 0, 2)?;
                    let k = gather(op, &packed, 1, 2)?;
                    let v = gather(op, &packed, 2, 2)?;
                    let q = op.transpose(&q, &[0, 2, 1, 3])?;
                    let k = op.transpose(&k, &[0, 2, 3, 1])?;
                    let v = op.transpose(&v, &[0, 2, 1, 3])?;
                    let scores = op.matmul(&q, &k)?;
                    let scores = op.onnx(
                        "Mul",
                        &[(&scores).into(), Input::F32(layer.attention_scale)],
                        &[],
                    )?;
                    let scores = op.onnx(
                        "Where",
                        &[(&keep).into(), (&scores).into(), Input::F32(f32::MIN)],
                        &[],
                    )?;
                    let probs = op.onnx(
                        "Softmax",
                        &[(&scores).into()],
                        &[("axis", Attribute::Int(-1))],
                    )?;
                    let values = op.matmul(&probs, &v)?;
                    let values = op.transpose(&values, &[0, 2, 1, 3])?;
                    let values = op.reshape_to(&values, &[1, -1, hidden])?;
                    let y = layer.attention_output.forward(op, values)?;
                    let x = op.add(&x, &y)?;
                    let norm = layer.ffn_norm.forward(op, x.clone())?;
                    let y = layer.up.forward(op, norm)?;
                    let y = self.activation.forward(op, y)?;
                    let y = layer.down.forward(op, y)?;
                    op.add(&x, &y)
                })?;
        }
        let (x, state, action, ret) = graph.ops().with_scope("trajectory_outputs", |op| {
            let x = self.output_norm.forward(op, x)?;
            let packed = op.reshape_to(&x, &[1, -1, 3, hidden])?;
            let state_row = gather(op, &packed, 1, 2)?;
            let action_row = gather(op, &packed, 2, 2)?;
            let state = self.state_head.forward(op, action_row.clone())?;
            let action = self.action_head.forward(op, state_row)?;
            let action = if self.action_tanh {
                op.onnx("Tanh", &[(&action).into()], &[])?
            } else {
                action
            };
            let ret = self.return_head.forward(op, action_row)?;
            Ok((x, state, action, ret))
        })?;
        graph.output("last_hidden_state", &x)?;
        graph.output("state_preds", &state)?;
        graph.output("action_preds", &action)?;
        graph.output("return_preds", &ret)?;
        graph.finish()
    }
}

fn unsqueeze(op: &mut OpBuilder<'_>, value: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[value.into(), Input::Ints(axes)], &[])
}
fn gather(op: &mut OpBuilder<'_>, value: &Value, index: i64, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[value.into(), Input::I64(index)],
        &[("axis", Attribute::Int(axis))],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::component::TensorBinding;

    fn parameter(name: &str, dims: &[usize]) -> Parameter {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DTYPE,
            storage_shape: dims.to_vec(),
            logical_shape: dims.to_vec(),
            packed_format: None,
        })
    }
    fn norm(name: &str) -> Result<LayerNorm> {
        LayerNorm::new(
            parameter(&format!("{name}.w"), &[4]),
            Some(parameter(&format!("{name}.b"), &[4])),
            1e-5,
            DTYPE,
        )
    }
    fn linear(name: &str, output: usize, input: usize) -> Result<Linear> {
        Linear::new(
            parameter(&format!("{name}.w"), &[output, input]),
            Some(parameter(&format!("{name}.b"), &[output])),
            DTYPE,
        )
    }
    fn stored_columns(name: &str, input: usize, output: usize) -> Result<Linear> {
        Linear::with_orientation(
            parameter(&format!("{name}.w"), &[input, output]),
            Some(parameter(&format!("{name}.b"), &[output])),
            DTYPE,
            crate::functional::WeightOrientation::InputOutput,
        )
    }

    #[test]
    fn trajectory_graph_exposes_distinct_prediction_dims_without_cache() -> Result<()> {
        let tower = TrajectoryTransformer {
            state_width: 3,
            action_width: 2,
            hidden: 4,
            heads: 2,
            max_steps: 4,
            timestep_embedding: parameter("time", &[8, 4]),
            position_embedding: parameter("position", &[12, 4]),
            return_embedding: linear("return_embed", 4, 1)?,
            state_embedding: linear("state_embed", 4, 3)?,
            action_embedding: linear("action_embed", 4, 2)?,
            embedding_norm: norm("embedding_norm")?,
            layers: vec![TrajectoryLayer {
                attention_norm: norm("attention_norm")?,
                qkv: stored_columns("qkv", 4, 12)?,
                attention_output: stored_columns("attention_out", 4, 4)?,
                attention_scale: 2f32.sqrt().recip(),
                ffn_norm: norm("ffn_norm")?,
                up: stored_columns("ffn_up", 4, 6)?,
                down: stored_columns("ffn_down", 6, 4)?,
            }],
            activation: Activation::Relu,
            output_norm: norm("output_norm")?,
            state_head: linear("state_out", 3, 4)?,
            action_head: linear("action_out", 2, 4)?,
            return_head: linear("return_out", 1, 4)?,
            action_tanh: true,
        };
        let graph = tower.build(Limits {
            max_nodes: 1024,
            max_inline_bytes: 4096,
        })?;
        assert_eq!(graph.inputs().len(), 5);
        assert_eq!(graph.outputs().len(), 4);
        for (i, (name, width)) in [
            ("last_hidden_state", 4usize),
            ("state_preds", 3),
            ("action_preds", 2),
            ("return_preds", 1),
        ]
        .into_iter()
        .enumerate()
        {
            let out = graph.value(graph.outputs()[i]);
            assert_eq!(out.name.as_deref(), Some(name));
            assert_eq!(out.shape().last(), Some(&width.into()));
        }
        Ok(())
    }
}
