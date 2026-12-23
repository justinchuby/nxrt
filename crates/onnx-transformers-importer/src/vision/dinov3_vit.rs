//! Unmasked DINOv3ViTModel eval, pinned to Transformers 7c10499824af65dad91c0f7e0122ab6282d5994c.
//! The feature route returns `last_hidden_state` as `hidden_states`; its CLS row is the pooler.

use super::{PreparedVision, Size, VisionDefinition, VisionKind};
use crate::{Roles, config::declared_dtype, family_registry::FamilyRegistration};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::AdmittedSafeTensors;
use nxrt_mobius::{
    models::rotary_register_vision::{
        RotaryRegisterVision, RotaryVisionGeometry, RotaryVisionLayer,
    },
    nn::Activation,
};
use serde::{Deserialize, de::IgnoredAny};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("dinov3_vit").with_vision(prepare);

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Vec<String>,
    image_size: Size,
    patch_size: Size,
    num_channels: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_register_tokens: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    rope_theta: f32,
    query_bias: bool,
    key_bias: bool,
    value_bias: bool,
    proj_bias: bool,
    mlp_bias: bool,
    use_gated_mlp: bool,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    output_hidden_states: bool,
    output_attentions: bool,
    return_class_token: bool,
    #[serde(rename = "_attn_implementation")]
    attn_implementation: Option<String>,
    // These affect training, backbone outputs, or metadata only, not base-model eval.
    #[serde(rename = "attention_dropout")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "drop_path_rate")]
    _drop_path_rate: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer_range: Option<IgnoredAny>,
    #[serde(rename = "layerscale_value")]
    _layerscale_value: Option<IgnoredAny>,
    #[serde(rename = "pos_embed_shift")]
    _pos_embed_shift: Option<IgnoredAny>,
    #[serde(rename = "pos_embed_jitter")]
    _pos_embed_jitter: Option<IgnoredAny>,
    #[serde(rename = "pos_embed_rescale")]
    _pos_embed_rescale: Option<IgnoredAny>,
    #[serde(rename = "apply_layernorm")]
    _apply_layernorm: Option<IgnoredAny>,
    #[serde(rename = "reshape_hidden_states")]
    _reshape_hidden_states: Option<IgnoredAny>,
    #[serde(rename = "stage_names")]
    _stage_names: Option<IgnoredAny>,
    #[serde(rename = "_out_features", alias = "out_features")]
    _out_features: Option<IgnoredAny>,
    #[serde(rename = "_out_indices", alias = "out_indices")]
    _out_indices: Option<IgnoredAny>,
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
    #[serde(rename = "return_dict")]
    _return_dict: Option<IgnoredAny>,
    #[serde(rename = "id2label")]
    _id2label: Option<IgnoredAny>,
    #[serde(rename = "label2id")]
    _label2id: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: Vec::new(),
            image_size: Size::Scalar(224),
            patch_size: Size::Scalar(16),
            num_channels: 3,
            hidden_size: 384,
            intermediate_size: 1536,
            num_hidden_layers: 12,
            num_attention_heads: 6,
            num_register_tokens: 0,
            hidden_act: "gelu".into(),
            layer_norm_eps: 1e-5,
            rope_theta: 100.,
            query_bias: true,
            key_bias: false,
            value_bias: true,
            proj_bias: true,
            mlp_bias: true,
            use_gated_mlp: false,
            dtype: None,
            torch_dtype: None,
            output_hidden_states: false,
            output_attentions: false,
            return_class_token: false,
            attn_implementation: None,
            _attention_dropout: None,
            _drop_path_rate: None,
            _initializer_range: None,
            _layerscale_value: None,
            _pos_embed_shift: None,
            _pos_embed_jitter: None,
            _pos_embed_rescale: None,
            _apply_layernorm: None,
            _reshape_hidden_states: None,
            _stage_names: None,
            _out_features: None,
            _out_indices: None,
            _name_or_path: None,
            _transformers_version: None,
            _return_dict: None,
            _id2label: None,
            _label2id: None,
        }
    }
}

fn dimensions(size: &Size) -> [usize; 2] {
    match *size {
        Size::Scalar(n) => [n, n],
        Size::Pair(hw) => hw,
    }
}

pub(crate) fn prepare(bytes: &[u8], kind: VisionKind) -> Result<PreparedVision> {
    let c: Config = serde_json::from_slice(bytes)
        .context("read DINOv3 ViT config.json; supply the original data-only checkpoint config")?;
    ensure!(
        c.model_type == "dinov3_vit"
            && matches!(c.architectures.as_slice(), [name] if name == "DINOv3ViTModel")
            && kind == VisionKind::Features,
        "dinov3_vit supports only DINOv3ViTModel image features, not backbone or classification; got model_type {:?} and architectures {:?}",
        c.model_type,
        c.architectures
    );
    ensure!(
        !c.output_attentions && !c.output_hidden_states && !c.return_class_token,
        "DINOv3 ViT image features expose the final normalized tokens only; turn off output_attentions, output_hidden_states and return_class_token (CLS is token 0)"
    );
    ensure!(
        matches!(
            c.attn_implementation.as_deref(),
            None | Some("eager" | "sdpa")
        ),
        "DINOv3 ViT _attn_implementation={:?} is unsupported; use the standard unmasked eager/SDPA attention profile",
        c.attn_implementation
    );
    ensure!(
        c.num_channels == 3
            && (1..=512).contains(&c.num_hidden_layers)
            && c.intermediate_size > 0
            && i64::try_from(c.intermediate_size).is_ok()
            && c.layer_norm_eps.is_finite()
            && c.layer_norm_eps > 0.
            && c.rope_theta.is_finite()
            && c.rope_theta >= 1.,
        "DINOv3 ViT needs RGB input, 1..=512 layers, positive ONNX Int64 intermediate_size and layer_norm_eps, and finite rope_theta >= 1; got channels {}, layers {}, intermediate_size {}, layer_norm_eps {}, rope_theta {}",
        c.num_channels,
        c.num_hidden_layers,
        c.intermediate_size,
        c.layer_norm_eps,
        c.rope_theta
    );
    let activation = match (c.use_gated_mlp, c.hidden_act.as_str()) {
        (false, "gelu") => Activation::GeluErf,
        (true, "silu") => Activation::Silu,
        (gated, act) => anyhow::bail!(
            "DINOv3 ViT use_gated_mlp={gated} with hidden_act={act:?} is unsupported; use the original GELU or gated SiLU profile"
        ),
    };
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "DINOv3 ViT requires original homogeneous, explicitly declared float32 SafeTensors; found config dtype {dtype:?}. Supply the original float32 checkpoint, not a converted checkpoint"
    );
    let geometry = RotaryVisionGeometry::new(
        dimensions(&c.image_size),
        dimensions(&c.patch_size),
        c.num_channels,
        c.hidden_size,
        c.num_attention_heads,
        c.num_register_tokens,
    )
    .context(
        "validate DINOv3 ViT image_size, patch_size, attention heads and num_register_tokens",
    )?;
    Ok(Box::new(move |source| {
        let model = definition(c, geometry, activation, dtype, source)?;
        Ok(VisionDefinition::from_builder(move |limits| {
            let dims = model.geometry.pixel_dimensions();
            let (graph, tokens, width) = model.build(limits)?;
            Ok(super::VisionGeometry::projected(
                graph,
                dims,
                Some(tokens),
                width,
            ))
        }))
    }))
}

fn norm(roles: &mut Roles<'_>, stem: &str, width: usize) -> Result<[String; 2]> {
    Ok([
        roles.take(&format!("{stem}.weight"), &[width])?,
        roles.take(&format!("{stem}.bias"), &[width])?,
    ])
}

fn definition(
    c: Config,
    geometry: RotaryVisionGeometry,
    activation: Activation,
    dtype: Option<DataType>,
    source: &AdmittedSafeTensors,
) -> Result<RotaryRegisterVision> {
    const PATCH: &str = "embeddings.patch_embeddings.weight";
    ensure!(
        source.tensors().count() <= 16_384,
        "DINOv3 ViT checkpoint exceeds the 16384-tensor limit; select a supported model"
    );
    // The pinned Transformers converter renames `layer.*` to `model.layer.*`.
    // Accept one complete namespace and retain whichever names are physically present.
    let old = source.tensors().any(|(name, _)| name.starts_with("layer."));
    let new = source
        .tensors()
        .any(|(name, _)| name.starts_with("model.layer."));
    ensure!(
        old != new,
        "DINOv3 ViT requires exactly one original encoder namespace (layer.* or model.layer.*); do not mix the two revisions"
    );
    let namespace = if old { "layer" } else { "model.layer" };
    let mut roles = Roles::new(source, PATCH, dtype)?;
    let [ph, pw] = dimensions(&c.patch_size);
    let hidden = c.hidden_size;
    let inner = c.intermediate_size;
    let patch_weight = roles.take(PATCH, &[hidden, c.num_channels, ph, pw])?;
    let patch_bias = roles.take("embeddings.patch_embeddings.bias", &[hidden])?;
    let class_token = roles.take("embeddings.cls_token", &[1, 1, hidden])?;
    let register_tokens = roles.take(
        "embeddings.register_tokens",
        &[1, c.num_register_tokens, hidden],
    )?;
    let mask_token = roles.take("embeddings.mask_token", &[1, 1, hidden])?;
    roles.bindings.remove(&mask_token); // The selected route has no masked patches.
    let final_norm = norm(&mut roles, "norm", hidden)?;
    let mut layers = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let path = |role| format!("{namespace}.{i}.{role}");
        layers.push(RotaryVisionLayer {
            attention_norm: norm(&mut roles, &path("norm1"), hidden)?,
            query: roles.linear(&path("attention.q_proj"), hidden, hidden, c.query_bias)?,
            key: roles.linear(&path("attention.k_proj"), hidden, hidden, c.key_bias)?,
            value: roles.linear(&path("attention.v_proj"), hidden, hidden, c.value_bias)?,
            attention_output: roles.linear(
                &path("attention.o_proj"),
                hidden,
                hidden,
                c.proj_bias,
            )?,
            attention_scale: roles.take(&path("layer_scale1.lambda1"), &[hidden])?,
            ff_norm: norm(&mut roles, &path("norm2"), hidden)?,
            up: roles.linear(&path("mlp.up_proj"), inner, hidden, c.mlp_bias)?,
            gate: c
                .use_gated_mlp
                .then(|| roles.linear(&path("mlp.gate_proj"), inner, hidden, c.mlp_bias))
                .transpose()?,
            down: roles.linear(&path("mlp.down_proj"), hidden, inner, c.mlp_bias)?,
            ff_scale: roles.take(&path("layer_scale2.lambda1"), &[hidden])?,
        });
    }
    if let Some(name) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected DINOv3 ViT tensor {name:?}; restore the declared base-model namespace and bias profile with no backbone or classification tensors"
        );
    }
    Ok(RotaryRegisterVision {
        geometry,
        intermediate: inner,
        epsilon: c.layer_norm_eps,
        theta: c.rope_theta,
        activation,
        patch_weight,
        patch_bias,
        class_token,
        register_tokens,
        final_norm,
        layers,
        tensors: roles.bindings,
    })
}
