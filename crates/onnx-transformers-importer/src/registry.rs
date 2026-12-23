use crate::config::{
    AffineEpsilon, AttentionBias, ClipQkv, ExpertPolicy, FeedForwardPolicy, MlpBias, Normalization,
    QkNorm, ResidualPolicy, RopeLayers, RopePolicy, ScorePolicy, WindowPolicy,
};
use crate::encoder::{
    EncoderTask, PreparedEncoder, albert, bert, deberta_v2, distilbert, electra, fnet, modernbert,
    mpnet, roberta, roformer,
};
use crate::{
    bloom, falcon, gpt, gpt_neo, gpt_neox, mpt, openai_gpt, opt,
    resolver::PreparedDecoder,
    t5::{self, PreparedEncoderDecoder},
    vision::{PreparedVision, VisionKind, convnext, dinov2, mobilenet, poolformer, resnet, vit},
};
use anyhow::Result;
use nxrt_mobius::models::dense::RotaryLayout;
use std::num::NonZeroUsize;

/// Source-side policies for one built-in checkpoint class. Lowering remains in Mobius.
pub(crate) struct ModelProfile {
    model_type: &'static str,
    pub class: &'static str,
    pub qk_norm: QkNorm,
    pub normalization: Normalization,
    pub attention_bias: AttentionBias,
    pub windows: WindowPolicy,
    pub scores: ScorePolicy,
    pub experts: ExpertPolicy,
    pub rope: RopePolicy,
    pub rotary_layout: RotaryLayout,
    pub default_rope_base: f64,
    pub rope_layers: RopeLayers,
    pub default_kv_heads: Option<usize>,
    pub default_head_dim: Option<usize>,
    pub require_head_dim: bool,
    pub clip_qkv: ClipQkv,
    pub granite_gains: bool,
    pub default_logit_scale: Option<f32>,
    pub storage_embedding_scale: bool,
    pub mlp_bias: MlpBias,
    pub feed_forward: FeedForwardPolicy,
    pub default_hidden_act: bool,
    pub residual: ResidualPolicy,
    pub admits_qk_layernorm_flag: bool,
    pub admits_legacy_pre_norm_flags: bool,
    pub tensor_roles: TensorRoles,
    pub tied_head_by_default: bool,
    pub pretraining_tp_is_metadata: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct TensorRoles {
    pub attention_output: &'static str,
    pub final_norm: &'static str,
    pub attention_input_norm: &'static str,
    pub ffn_input_norm: &'static str,
    pub head_bias: bool,
    pub fused_qkv: Option<&'static str>,
    pub fused_gate_up: Option<&'static str>,
}

const DENSE_TENSOR_ROLES: TensorRoles = TensorRoles {
    attention_output: "self_attn.o_proj",
    final_norm: "model.norm",
    attention_input_norm: "input_layernorm",
    ffn_input_norm: "post_attention_layernorm",
    head_bias: false,
    fused_qkv: None,
    fused_gate_up: None,
};
const GEMMA_SANDWICH: Normalization = Normalization::SandwichRms {
    offset: Some(1.),
    post_attention: "post_attention_layernorm",
    pre_ffn: "pre_feedforward_layernorm",
    post_ffn: "post_feedforward_layernorm",
};

impl ModelProfile {
    const fn dense(model_type: &'static str, class: &'static str) -> Self {
        Self {
            model_type,
            class,
            qk_norm: QkNorm::None,
            normalization: Normalization::PreRms,
            attention_bias: AttentionBias::Forbidden,
            windows: WindowPolicy::Full,
            scores: ScorePolicy::Default,
            experts: ExpertPolicy::None,
            rope: RopePolicy::Default,
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 10_000.,
            rope_layers: RopeLayers::All,
            default_kv_heads: None,
            default_head_dim: None,
            require_head_dim: false,
            clip_qkv: ClipQkv::Forbidden,
            granite_gains: false,
            default_logit_scale: None,
            storage_embedding_scale: false,
            mlp_bias: MlpBias::Forbidden,
            feed_forward: FeedForwardPolicy::GatedSilu,
            default_hidden_act: false,
            residual: ResidualPolicy::Sequential,
            admits_qk_layernorm_flag: false,
            admits_legacy_pre_norm_flags: false,
            tensor_roles: DENSE_TENSOR_ROLES,
            tied_head_by_default: false,
            pretraining_tp_is_metadata: false,
        }
    }
    const fn cohere(model_type: &'static str, class: &'static str) -> Self {
        Self {
            normalization: Normalization::PreScaleLayer(AffineEpsilon::LayerNormEps),
            attention_bias: AttentionBias::DeclaredAll,
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_logit_scale: Some(0.0625),
            residual: ResidualPolicy::ParallelShared,
            tied_head_by_default: true,
            default_hidden_act: true,
            ..Self::dense(model_type, class)
        }
    }
    const fn glm(model_type: &'static str, class: &'static str) -> Self {
        Self {
            attention_bias: AttentionBias::DeclaredQkv { default: true },
            rope: RopePolicy::Partial { default: 0.5 },
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_kv_heads: Some(2),
            default_hidden_act: true,
            tensor_roles: TensorRoles {
                fused_gate_up: Some("mlp.gate_up_proj"),
                ..DENSE_TENSOR_ROLES
            },
            ..Self::dense(model_type, class)
        }
    }
}

static BUILT_INS: &[ModelProfile] = &[
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::PerHead,
        rope: RopePolicy::WavelengthRamp,
        feed_forward: FeedForwardPolicy::XIelu,
        default_hidden_act: true,
        admits_legacy_pre_norm_flags: true,
        tensor_roles: TensorRoles {
            attention_input_norm: "attention_layernorm",
            ffn_input_norm: "feedforward_layernorm",
            ..DENSE_TENSOR_ROLES
        },
        ..ModelProfile::dense("apertus", "ApertusForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        mlp_bias: MlpBias::Declared,
        feed_forward: FeedForwardPolicy::PlainReluSquared,
        default_hidden_act: true,
        rope: RopePolicy::Yarn,
        ..ModelProfile::dense("arcee", "ArceeForCausalLM")
    },
    ModelProfile {
        qk_norm: QkNorm::PerHeadLayer,
        default_rope_base: 500_000.,
        ..ModelProfile::cohere("cohere", "CohereForCausalLM")
    },
    ModelProfile {
        windows: WindowPolicy::Periodic {
            default_width: 4096,
            default_every: 4,
        },
        rope_layers: RopeLayers::SlidingOnly,
        ..ModelProfile::cohere("cohere2", "Cohere2ForCausalLM")
    },
    ModelProfile {
        qk_norm: QkNorm::PerHead,
        normalization: Normalization::PostRms,
        windows: WindowPolicy::LocalRope,
        rope: RopePolicy::WavelengthRamp,
        default_kv_heads: Some(32),
        ..ModelProfile::dense("exaone4", "Exaone4ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        normalization: Normalization::PreOffsetRms(1.),
        feed_forward: FeedForwardPolicy::GatedGeluTanh,
        default_kv_heads: Some(16),
        default_head_dim: Some(256),
        storage_embedding_scale: true,
        tied_head_by_default: true,
        ..ModelProfile::dense("gemma", "GemmaForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        normalization: GEMMA_SANDWICH,
        windows: WindowPolicy::Periodic {
            default_width: 4096,
            default_every: 2,
        },
        scores: ScorePolicy::Softcapped {
            query_scalar: 256.,
            attention_cap: Some(50.),
            final_cap: Some(30.),
        },
        feed_forward: FeedForwardPolicy::GatedGeluTanh,
        default_kv_heads: Some(4),
        default_head_dim: Some(256),
        storage_embedding_scale: true,
        tied_head_by_default: true,
        ..ModelProfile::dense("gemma2", "Gemma2ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        normalization: GEMMA_SANDWICH,
        qk_norm: QkNorm::PerHeadOffset(1.),
        windows: WindowPolicy::Periodic {
            default_width: 4096,
            default_every: 6,
        },
        scores: ScorePolicy::Softcapped {
            query_scalar: 256.,
            attention_cap: None,
            final_cap: None,
        },
        feed_forward: FeedForwardPolicy::GatedGeluTanh,
        rope: RopePolicy::GlobalLocal {
            global: 1_000_000.,
            local: 10_000.,
            full_yarn: false,
        },
        default_kv_heads: Some(4),
        default_head_dim: Some(256),
        storage_embedding_scale: true,
        tied_head_by_default: true,
        ..ModelProfile::dense("gemma3_text", "Gemma3ForCausalLM")
    },
    ModelProfile::glm("glm", "GlmForCausalLM"),
    ModelProfile {
        normalization: Normalization::SandwichRms {
            offset: None,
            post_attention: "post_self_attn_layernorm",
            pre_ffn: "post_attention_layernorm",
            post_ffn: "post_mlp_layernorm",
        },
        ..ModelProfile::glm("glm4", "Glm4ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        granite_gains: true,
        mlp_bias: MlpBias::Declared,
        ..ModelProfile::dense("granite", "GraniteForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        granite_gains: true,
        default_hidden_act: true,
        experts: ExpertPolicy::Granite { shared: false },
        ..ModelProfile::dense("granitemoe", "GraniteMoeForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        granite_gains: true,
        default_hidden_act: true,
        experts: ExpertPolicy::Granite { shared: true },
        ..ModelProfile::dense("granitemoeshared", "GraniteMoeSharedForCausalLM")
    },
    ModelProfile {
        rope: RopePolicy::WavelengthRamp,
        ..ModelProfile::dense("llama", "LlamaForCausalLM")
    },
    ModelProfile {
        windows: WindowPolicy::Uniform { required: true },
        default_kv_heads: Some(8),
        ..ModelProfile::dense("mistral", "MistralForCausalLM")
    },
    ModelProfile {
        normalization: Normalization::PreOffsetLayer {
            epsilon: AffineEpsilon::NormEpsilon,
            offset: 1.,
        },
        attention_bias: AttentionBias::DeclaredAll,
        rope: RopePolicy::Partial { default: 0.5 },
        mlp_bias: MlpBias::Declared,
        feed_forward: FeedForwardPolicy::PlainReluSquared,
        default_hidden_act: true,
        ..ModelProfile::dense("nemotron", "NemotronForCausalLM")
    },
    ModelProfile {
        windows: WindowPolicy::Uniform { required: false },
        experts: ExpertPolicy::Mixtral,
        default_kv_heads: Some(8),
        ..ModelProfile::dense("mixtral", "MixtralForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        normalization: Normalization::PreLayerWithoutAffine,
        clip_qkv: ClipQkv::BeforeNorm,
        ..ModelProfile::dense("olmo", "OlmoForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::FullProjection,
        normalization: Normalization::PostRms,
        ..ModelProfile::dense("olmo2", "Olmo2ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::FullProjection,
        normalization: Normalization::PostRms,
        windows: WindowPolicy::Periodic {
            default_width: 4096,
            default_every: 4,
        },
        rope: RopePolicy::GlobalLocal {
            global: 500_000.,
            local: 500_000.,
            full_yarn: true,
        },
        ..ModelProfile::dense("olmo3", "Olmo3ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::FullProjection,
        experts: ExpertPolicy::Olmoe,
        clip_qkv: ClipQkv::AfterNorm,
        ..ModelProfile::dense("olmoe", "OlmoeForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::RequiredAll,
        normalization: Normalization::PreAffineLayer(AffineEpsilon::LayerNormEps),
        rope: RopePolicy::Partial { default: 0.5 },
        mlp_bias: MlpBias::Required,
        feed_forward: FeedForwardPolicy::PlainGeluTanh {
            activation_name: "gelu_new",
            up: "mlp.fc1",
            down: "mlp.fc2",
        },
        residual: ResidualPolicy::ParallelShared,
        admits_qk_layernorm_flag: true,
        tensor_roles: TensorRoles {
            attention_output: "self_attn.dense",
            final_norm: "model.final_layernorm",
            head_bias: true,
            ..DENSE_TENSOR_ROLES
        },
        ..ModelProfile::dense("phi", "PhiForCausalLM")
    },
    ModelProfile {
        windows: WindowPolicy::Uniform { required: false },
        rope: RopePolicy::DefaultWithTrainingContext,
        default_hidden_act: true,
        tensor_roles: TensorRoles {
            fused_qkv: Some("self_attn.qkv_proj"),
            fused_gate_up: Some("mlp.gate_up_proj"),
            ..DENSE_TENSOR_ROLES
        },
        ..ModelProfile::dense("phi3", "Phi3ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::RequiredQkv,
        windows: WindowPolicy::OptInPerLayer {
            derive_for_nope: false,
        },
        ..ModelProfile::dense("qwen2", "Qwen2ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::QkvBiasField,
        windows: WindowPolicy::OptInPerLayer {
            derive_for_nope: false,
        },
        experts: ExpertPolicy::Qwen { shared: true },
        default_kv_heads: Some(16),
        default_hidden_act: true,
        ..ModelProfile::dense("qwen2_moe", "Qwen2MoeForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::PerHead,
        windows: WindowPolicy::OptInPerLayer {
            derive_for_nope: false,
        },
        require_head_dim: true,
        ..ModelProfile::dense("qwen3", "Qwen3ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        qk_norm: QkNorm::PerHead,
        windows: WindowPolicy::OptInGlobal,
        experts: ExpertPolicy::Qwen { shared: false },
        default_kv_heads: Some(4),
        ..ModelProfile::dense("qwen3_moe", "Qwen3MoeForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::DeclaredAll,
        windows: WindowPolicy::OptInPerLayer {
            derive_for_nope: true,
        },
        rope_layers: RopeLayers::PeriodicNoPe { default_every: 4 },
        default_kv_heads: Some(4),
        mlp_bias: MlpBias::Declared,
        tied_head_by_default: true,
        pretraining_tp_is_metadata: true,
        ..ModelProfile::dense("smollm3", "SmolLM3ForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::ExplicitQkv,
        normalization: Normalization::PreAffineLayer(AffineEpsilon::LayerNormEps),
        rope: RopePolicy::Partial { default: 0.25 },
        default_kv_heads: Some(32),
        residual: ResidualPolicy::Declared,
        admits_qk_layernorm_flag: true,
        ..ModelProfile::dense("stablelm", "StableLmForCausalLM")
    },
    ModelProfile {
        attention_bias: AttentionBias::Unified,
        normalization: Normalization::PreAffineLayer(AffineEpsilon::NormEpsilon),
        windows: WindowPolicy::Uniform { required: false },
        feed_forward: FeedForwardPolicy::PlainGeluTanh {
            activation_name: "gelu_pytorch_tanh",
            up: "mlp.c_fc",
            down: "mlp.c_proj",
        },
        mlp_bias: MlpBias::FollowAttention,
        default_kv_heads: Some(2),
        tied_head_by_default: true,
        ..ModelProfile::dense("starcoder2", "Starcoder2ForCausalLM")
    },
];

pub(crate) fn built_in(model_type: &str) -> Option<&'static ModelProfile> {
    BUILT_INS
        .iter()
        .find(|profile| profile.model_type == model_type)
}

type CausalPrepare = fn(&[u8], Option<NonZeroUsize>) -> Result<PreparedDecoder>;

const CAUSAL_PREPARERS: &[(&str, CausalPrepare)] = &[
    ("bloom", bloom::prepare),
    ("openai-gpt", |bytes, _| openai_gpt::prepare(bytes)),
    ("gpt2", |bytes, _| gpt::prepare_gpt2(bytes)),
    ("gpt_neo", |bytes, _| gpt_neo::prepare(bytes)),
    ("gptj", |bytes, _| gpt::prepare_gptj(bytes)),
    ("gpt_bigcode", |bytes, _| gpt::prepare_bigcode(bytes)),
    ("gpt_neox", |bytes, _| gpt_neox::prepare(bytes)),
    ("falcon", |bytes, _| falcon::prepare(bytes)),
    ("mpt", |bytes, _| mpt::prepare(bytes)),
    ("opt", |bytes, _| opt::prepare(bytes)),
];

pub(crate) fn causal_prepare(model_type: &str) -> Option<CausalPrepare> {
    CAUSAL_PREPARERS
        .iter()
        .find(|(key, _)| *key == model_type)
        .map(|(_, prepare)| *prepare)
}

type VisionPrepare = fn(&[u8], VisionKind) -> Result<PreparedVision>;
const VISION_PREPARERS: &[(&str, VisionPrepare)] = &[
    ("convnext", convnext::prepare),
    ("convnextv2", convnext::prepare_v2),
    ("vit", vit::prepare),
    ("vit_msn", vit::prepare_msn),
    ("deit", vit::prepare_deit),
    ("ijepa", vit::prepare_ijepa),
    ("resnet", resnet::prepare),
    ("mobilenet_v2", mobilenet::prepare),
    ("poolformer", poolformer::prepare),
    ("dinov2", dinov2::prepare),
    ("dinov2_with_registers", dinov2::prepare_with_registers),
];

pub(crate) fn vision_prepare(model_type: &str) -> Option<VisionPrepare> {
    VISION_PREPARERS
        .iter()
        .find(|(key, _)| *key == model_type)
        .map(|(_, prepare)| *prepare)
}

type EncoderPrepare = fn(&[u8], EncoderTask) -> Result<PreparedEncoder>;

pub(crate) struct EncoderProfile {
    model_type: &'static str,
    pub prepare: EncoderPrepare,
    pub attention_mask: bool,
    pub token_type_ids: bool,
}

static ENCODERS: &[EncoderProfile] = &[
    EncoderProfile {
        model_type: "albert",
        prepare: albert::prepare,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "modernbert",
        prepare: modernbert::prepare,
        attention_mask: true,
        token_type_ids: false,
    },
    EncoderProfile {
        model_type: "mpnet",
        prepare: mpnet::prepare,
        attention_mask: true,
        token_type_ids: false,
    },
    EncoderProfile {
        model_type: "bert",
        prepare: bert::prepare,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "rembert",
        prepare: bert::prepare_rembert,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "megatron-bert",
        prepare: bert::prepare_megatron,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "distilbert",
        prepare: distilbert::prepare,
        attention_mask: true,
        token_type_ids: false,
    },
    EncoderProfile {
        model_type: "electra",
        prepare: electra::prepare,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "deberta-v2",
        prepare: deberta_v2::prepare,
        attention_mask: true,
        token_type_ids: false,
    },
    EncoderProfile {
        model_type: "fnet",
        prepare: fnet::prepare,
        attention_mask: false,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "roformer",
        prepare: roformer::prepare,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "roberta",
        prepare: roberta::prepare,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "data2vec-text",
        prepare: roberta::prepare_data2vec_text,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "roberta-prelayernorm",
        prepare: roberta::prepare_prelayernorm,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "camembert",
        prepare: roberta::prepare_camembert,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "xlm-roberta",
        prepare: roberta::prepare_xlm,
        attention_mask: true,
        token_type_ids: true,
    },
    EncoderProfile {
        model_type: "xlm-roberta-xl",
        prepare: roberta::prepare_xlm_xl,
        attention_mask: true,
        token_type_ids: true,
    },
];

pub(crate) fn encoder(model_type: &str) -> Option<&'static EncoderProfile> {
    ENCODERS
        .iter()
        .find(|profile| profile.model_type == model_type)
}

type EncoderDecoderPrepare = fn(&[u8], Option<NonZeroUsize>) -> Result<PreparedEncoderDecoder>;

const ENCODER_DECODERS: &[(&str, EncoderDecoderPrepare)] =
    &[("t5", t5::prepare), ("mt5", t5::prepare_mt5)];

pub(crate) fn encoder_decoder(model_type: &str) -> Option<EncoderDecoderPrepare> {
    ENCODER_DECODERS
        .iter()
        .find(|(key, _)| *key == model_type)
        .map(|(_, prepare)| *prepare)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeSet, num::NonZeroU32};

    #[test]
    fn every_built_in_key_is_unique_and_reserved_from_registration() {
        let mut keys = BTreeSet::new();
        let mut resolvers = crate::ArchitectureResolvers::default();
        for profile in BUILT_INS {
            assert!(
                keys.insert(profile.model_type),
                "duplicate {}",
                profile.model_type
            );
            assert_eq!(built_in(profile.model_type).unwrap().class, profile.class);
            let error = resolvers
                .register(profile.model_type, NonZeroU32::MIN, |_, _| unreachable!())
                .unwrap_err();
            assert!(error.to_string().contains("non-built-in"));
        }
        for profile in ENCODERS {
            let key = profile.model_type;
            assert!(keys.insert(key), "duplicate {key}");
            assert!(encoder(key).is_some());
            assert!(
                resolvers
                    .register(key, NonZeroU32::MIN, |_, _| unreachable!())
                    .is_err()
            );
        }
        for key in ENCODER_DECODERS
            .iter()
            .map(|(key, _)| *key)
            .chain(CAUSAL_PREPARERS.iter().map(|(key, _)| *key))
        {
            assert!(keys.insert(key), "duplicate {key}");
            assert!(
                resolvers
                    .register(key, NonZeroU32::MIN, |_, _| unreachable!())
                    .is_err()
            );
        }
        resolvers
            .register("custom_decoder", NonZeroU32::MIN, |_, _| unreachable!())
            .unwrap();
    }
}
