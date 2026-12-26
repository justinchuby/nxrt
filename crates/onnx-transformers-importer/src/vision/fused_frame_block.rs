use crate::Roles;
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        affine_frame_block::{AffineFrameBlock, FrameQkv},
        segmented::PackedAttentionPrecision,
    },
    nn::{Activation, LayerNorm, Linear},
};

pub(super) struct FusedFrameBlockSpec {
    pub(super) width: usize,
    pub(super) heads: usize,
    pub(super) intermediate: usize,
    pub(super) epsilon: f32,
    pub(super) activation: Activation,
    pub(super) mlp: [&'static str; 2],
}

impl FusedFrameBlockSpec {
    pub(super) fn roles(mlp: [&str; 2], namespace: &str) -> [String; 12] {
        let stems = ["norm1", "attn.qkv", "attn.proj", "norm2", mlp[0], mlp[1]];
        std::array::from_fn(|i| {
            let suffix = if i % 2 == 0 { "weight" } else { "bias" };
            format!("{namespace}{}.{suffix}", stems[i / 2])
        })
    }

    pub(super) fn bind(
        &self,
        source: &AdmittedSafeTensors,
        namespace: &str,
        declared_dtype: Option<DataType>,
    ) -> Result<AffineFrameBlock> {
        let width = self.width;
        let triple = width
            .checked_mul(3)
            .filter(|&w| i64::try_from(w).is_ok())
            .with_context(|| {
                format!(
                    "fused QKV width under {namespace} must fit Int64; restore original hidden_size"
                )
            })?;
        let mut roles = Roles::in_namespace(source, namespace, "attn.qkv.weight", declared_dtype)?;
        let dtype = roles.dtype;
        let norm = |roles: &mut Roles<'_>, name| -> Result<_> {
            Ok(LayerNorm::new(
                roles.take_parameter(&format!("{name}.weight"), &[width])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
                self.epsilon,
                DataType::Float32,
            )?)
        };
        let linear = |roles: &mut Roles<'_>, name, input, output| -> Result<_> {
            Ok(Linear::new(
                roles.take_parameter(&format!("{name}.weight"), &[output, input])?,
                Some(roles.take_parameter(&format!("{name}.bias"), &[output])?),
                DataType::Float32,
            )?)
        };
        let block = AffineFrameBlock {
            attention_norm: norm(&mut roles, "norm1")?,
            qkv: FrameQkv::Fused(linear(&mut roles, "attn.qkv", width, triple)?),
            attention_out: linear(&mut roles, "attn.proj", width, width)?,
            ffn_norm: norm(&mut roles, "norm2")?,
            ffn_in: linear(&mut roles, self.mlp[0], width, self.intermediate)?,
            ffn_out: linear(&mut roles, self.mlp[1], self.intermediate, width)?,
            activation: self.activation,
            attention_precision: PackedAttentionPrecision::Source,
            heads: self.heads,
            dtype,
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected packed vision block tensor {:?} under {namespace}; restore original checkpoint tensors",
            roles.source.keys().next()
        );
        Ok(block)
    }
}
