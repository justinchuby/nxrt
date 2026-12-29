use super::{CausalDepthwiseConv, ShortConvInputs};
use crate::{
    Result,
    builder::{Module, OpBuilder, Value},
    state::{
        ConvHistory, LinearAttentionInputs, LinearAttentionOptions, MambaState, RecurrentState,
        emit_linear_attention,
    },
};

pub(crate) trait MambaFeedback {
    type History;
    type Matrix;

    fn convolve(
        &self,
        op: &mut OpBuilder<'_>,
        conv: &CausalDepthwiseConv,
        input: Value,
    ) -> Result<(Value, Self::History)>;

    fn recur(
        &self,
        op: &mut OpBuilder<'_>,
        input: LinearAttentionInputs<'_>,
        options: LinearAttentionOptions,
    ) -> Result<(Value, Self::Matrix)>;
}

pub(crate) struct RawMambaFeedback {
    pub convolution: Option<Value>,
    pub recurrent: Option<Value>,
}

impl MambaFeedback for RawMambaFeedback {
    type History = Value;
    type Matrix = Value;

    fn convolve(
        &self,
        op: &mut OpBuilder<'_>,
        conv: &CausalDepthwiseConv,
        input: Value,
    ) -> Result<(Value, Value)> {
        let step = conv.forward(
            op,
            ShortConvInputs {
                input,
                past: self.convolution.clone(),
            },
        )?;
        Ok((step.output, step.present))
    }

    fn recur(
        &self,
        op: &mut OpBuilder<'_>,
        input: LinearAttentionInputs<'_>,
        options: LinearAttentionOptions,
    ) -> Result<(Value, Value)> {
        let (output, matrix, _) =
            emit_linear_attention(op, input, self.recurrent.as_ref(), options)?;
        Ok((output, matrix))
    }
}

impl MambaFeedback for MambaState {
    type History = ConvHistory;
    type Matrix = RecurrentState;

    fn convolve(
        &self,
        op: &mut OpBuilder<'_>,
        conv: &CausalDepthwiseConv,
        input: Value,
    ) -> Result<(Value, ConvHistory)> {
        conv.forward_with_history(op, &input, &self.convolution)
    }

    fn recur(
        &self,
        op: &mut OpBuilder<'_>,
        input: LinearAttentionInputs<'_>,
        options: LinearAttentionOptions,
    ) -> Result<(Value, RecurrentState)> {
        let step = op.linear_attention(input, &self.recurrent, options)?;
        Ok((step.output, step.next))
    }
}

pub(crate) trait MambaMixer {
    fn forward_step<F: MambaFeedback>(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: &F,
    ) -> Result<(Value, F::History, F::Matrix)>;

    fn forward_with_raw(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: RawMambaFeedback,
    ) -> Result<(Value, Value, Value)> {
        self.forward_step(op, hidden, &state)
    }

    fn forward_with_state(
        &self,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        state: &MambaState,
    ) -> Result<(Value, MambaState)> {
        let (output, convolution, recurrent) = self.forward_step(op, hidden, state)?;
        Ok((
            output,
            MambaState {
                convolution,
                recurrent,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        builder::{GraphBuilder, Limits, Parameter},
        component::TensorBinding,
        nn::{
            Linear, Mamba1Mixer, Mamba1MixerConfig, Mamba1MixerWeights, Mamba2Mixer,
            Mamba2MixerConfig, Mamba2MixerWeights,
        },
        state::{ConvHistorySpec, RecurrentStateSpec},
    };
    use nxrt_ir::{Attribute, DataType};
    use std::num::NonZeroUsize;

    fn parameter(name: &str, shape: &[usize]) -> Parameter {
        Parameter::new(TensorBinding {
            name: name.into(),
            storage_dtype: DataType::Float32,
            storage_shape: shape.to_vec(),
            logical_shape: shape.to_vec(),
            packed_format: None,
        })
    }

    fn linear(name: &str, shape: &[usize]) -> Linear {
        Linear::new(parameter(name, shape), None, DataType::Float32).unwrap()
    }

    fn assert_feedback(mixer: &impl MambaMixer, channels: usize, value_width: usize) {
        let dtype = DataType::Float32;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 256,
            max_inline_bytes: 4096,
        });
        let first = builder
            .input("prefill", dtype, vec![1.into(), 2.into(), 4.into()])
            .unwrap();
        let second = builder
            .input("decode", dtype, vec![1.into(), 1.into(), 4.into()])
            .unwrap();
        let past = builder
            .declare_mamba_state(
                "mamba",
                [("history", "next_history"), ("matrix", "next_matrix")],
                Some(0),
                ConvHistorySpec {
                    batch: 1.into(),
                    channels: nz(channels),
                    kernel: nz(3),
                    dilation: nz(1),
                    dtype,
                },
                RecurrentStateSpec {
                    batch: 1.into(),
                    heads: nz(2),
                    key_width: nz(3),
                    value_width: nz(value_width),
                    dtype,
                },
            )
            .unwrap();
        let (output, next) = mixer
            .forward_with_state(&mut builder.ops(), first, &past)
            .unwrap();
        let (history, matrix) = next.operands().unwrap();
        builder.output("prefill_output", &output).unwrap();
        builder.output("prefill_history", history).unwrap();
        builder.output("prefill_matrix", matrix).unwrap();
        let (output, next) = mixer
            .forward_with_state(&mut builder.ops(), second, &next)
            .unwrap();
        builder.output("decode_output", &output).unwrap();
        builder.mamba_state_output(&past, &next).unwrap();
        let (graph, groups) = builder.finish_component().unwrap().into_parts();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].name, "mamba");
        let [history, matrix] = groups[0].ports.as_slice() else {
            panic!("Mamba conv history and matrix must be bound together");
        };
        assert_eq!(
            (&*history.input, &*history.output),
            ("history", "next_history")
        );
        assert_eq!((&*matrix.input, &*matrix.output), ("matrix", "next_matrix"));
        crate::quality::assert_clean(&graph);
        for (op, input, first_present, last_present) in [
            (
                "CausalConvWithState",
                "history",
                "prefill_history",
                "next_history",
            ),
            ("LinearAttention", "matrix", "prefill_matrix", "next_matrix"),
        ] {
            let name = |id| graph.value(id).name.as_deref().unwrap();
            let steps: Vec<_> = graph.nodes().values().filter(|n| n.op_type == op).collect();
            let [a, b] = steps.as_slice() else {
                panic!("expected two {op} steps");
            };
            let (prefill, decode) = if name(a.inputs()[3].unwrap()) == input {
                (a, b)
            } else {
                (b, a)
            };
            assert_eq!(name(prefill.inputs()[3].unwrap()), input);
            assert_eq!(name(prefill.outputs()[1].unwrap()), first_present);
            assert_eq!(decode.inputs()[3], prefill.outputs()[1]);
            assert_eq!(name(decode.outputs()[1].unwrap()), last_present);
            if op == "CausalConvWithState" {
                assert_eq!(
                    prefill.inputs()[1],
                    decode.inputs()[1],
                    "reuse the same filter view"
                );
            }
            if op == "LinearAttention" {
                assert_eq!(
                    prefill.attr("update_rule").and_then(Attribute::as_str),
                    Some("gated")
                );
            }
        }
    }

    #[test]
    fn mamba_mixer_feedback_uses_actual_successors() {
        let dtype = DataType::Float32;
        let ssm1 = Mamba1Mixer::new(
            Mamba1MixerConfig {
                hidden: 4,
                d_inner: 2,
                d_state: 3,
                dt_rank: 1,
                epsilon: 1e-5,
                dt_b_c_rms: false,
                dtype,
            },
            Mamba1MixerWeights {
                in_proj: linear("in", &[4, 4]),
                conv_weight: parameter("conv", &[2, 3]),
                conv_bias: None,
                x_proj: linear("x", &[7, 2]),
                dt_norm: None,
                b_norm: None,
                c_norm: None,
                dt_proj: linear("dt", &[2, 1]),
                a_neg: parameter("a", &[2, 3]),
                d_skip: parameter("d", &[2]),
                out_proj: linear("out", &[4, 2]),
            },
        )
        .unwrap();
        let ssm2 = Mamba2Mixer::new(
            Mamba2MixerConfig {
                hidden: 4,
                d_inner: 4,
                d_state: 3,
                n_groups: 1,
                n_heads: 2,
                d_head: 2,
                epsilon: 1e-5,
                norm_before_gate: true,
                dtype,
            },
            Mamba2MixerWeights {
                in_proj: linear("in", &[16, 4]),
                conv_weight: parameter("conv", &[10, 3]),
                conv_bias: None,
                dt_bias: parameter("dt", &[2]),
                a_neg: parameter("a", &[2]),
                d_skip: None,
                norm: None,
                out_proj: linear("out", &[4, 4]),
            },
        )
        .unwrap();
        assert_feedback(&ssm1, 2, 1);
        assert_feedback(&ssm2, 10, 2);
    }
}
