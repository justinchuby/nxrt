use crate::{
    absolute_seq2seq, bloom, clip, dac, encodec,
    encoder::{
        EncoderTask, PreparedEncoder, albert, bert, bert_generation, clip_text, convbert, deberta,
        distilbert, electra, fnet, layoutlm, longformer, modernbert, mpnet, roberta, roformer,
        siglip_text, squeezebert, xlm,
    },
    falcon, gpt, gpt_neo, gpt_neox, hifi_gan, idefics3, mpt, openai_gpt, opt, qwen3_5,
    resolver::{PreparedComponentDecoder, PreparedDecoder},
    siglip,
    t5::{self, PreparedEncoderDecoder},
    vision::{
        PreparedVision, VisionKind, clip_vision, convnext, dinov2, dinov3_vit, efficientnet, levit,
        mobilenet, mobilevit, poolformer, qwen2_vl_tower, regnet, relative_bias, resnet,
        siglip_vision, siglip2_vision, spatial_reduction, swin, vit,
    },
    waveform, whisper,
};
use anyhow::Result;
use nxrt_mobius::models::encoder::EmbeddingSumOrder;
use std::num::NonZeroUsize;

pub(crate) type EncoderPrepare = fn(&[u8], EncoderTask) -> Result<PreparedEncoder>;
type DensePrepare = fn(&[u8], Option<NonZeroUsize>) -> Result<PreparedDecoder>;
type ComponentPrepare = fn(&[u8], Option<NonZeroUsize>) -> Result<PreparedComponentDecoder>;
pub(crate) type EncoderDecoderPrepare =
    fn(&[u8], Option<NonZeroUsize>) -> Result<PreparedEncoderDecoder>;
pub(crate) type VisionPrepare = fn(&[u8], VisionKind) -> Result<PreparedVision>;

pub(crate) struct EncoderProfile {
    pub prepare: EncoderPrepare,
    pub attention_mask: bool,
    pub embedding_sum_order: EmbeddingSumOrder,
}

#[derive(Clone, Copy)]
pub(crate) enum CausalPrepare {
    Dense(DensePrepare),
    Component(ComponentPrepare),
}

pub(crate) type TaskExport = fn(
    &std::path::Path,
    std::sync::Arc<dyn nxrt_memory_api::source_mapping::ExternalMappingAdmission>,
    nxrt_mobius::builder::Limits,
    &[u8],
    crate::ExportTarget<'_>,
) -> Result<crate::CheckpointExport>;

pub(crate) struct FamilyRegistration {
    export: Option<TaskExport>,
    pub model_type: &'static str,
    pub encoder: Option<EncoderProfile>,
    pub causal: Option<CausalPrepare>,
    pub encoder_decoder: Option<EncoderDecoderPrepare>,
    pub vision: Option<VisionPrepare>,
    pub explicit_component: Option<&'static str>,
}

impl FamilyRegistration {
    pub const fn new(model_type: &'static str) -> Self {
        Self {
            model_type,
            export: None,
            encoder: None,
            causal: None,
            encoder_decoder: None,
            vision: None,
            explicit_component: None,
        }
    }

    pub const fn with_encoder(self, prepare: EncoderPrepare, attention_mask: bool) -> Self {
        self.with_encoder_order(
            prepare,
            attention_mask,
            EmbeddingSumOrder::SegmentsThenPositions,
        )
    }

    pub const fn with_encoder_order(
        mut self,
        prepare: EncoderPrepare,
        attention_mask: bool,
        embedding_sum_order: EmbeddingSumOrder,
    ) -> Self {
        self.encoder = Some(EncoderProfile {
            prepare,
            attention_mask,
            embedding_sum_order,
        });
        self
    }

    pub const fn with_causal(mut self, prepare: DensePrepare) -> Self {
        self.causal = Some(CausalPrepare::Dense(prepare));
        self
    }

    pub const fn with_component_decoder(mut self, prepare: ComponentPrepare) -> Self {
        self.causal = Some(CausalPrepare::Component(prepare));
        self
    }

    pub const fn with_encoder_decoder(mut self, prepare: EncoderDecoderPrepare) -> Self {
        self.encoder_decoder = Some(prepare);
        self
    }

    pub const fn with_vision(mut self, prepare: VisionPrepare) -> Self {
        self.vision = Some(prepare);
        self
    }

    pub const fn with_export(mut self, export: TaskExport) -> Self {
        self.export = Some(export);
        self.with_explicit_component("import_for_export")
    }

    pub const fn with_explicit_component(mut self, entry_point: &'static str) -> Self {
        self.explicit_component = Some(entry_point);
        self
    }
}

pub(crate) static REGISTRATIONS: &[FamilyRegistration] = &[
    crate::vision::sam3::VIT,
    crate::vision::sam3::VISION,
    crate::vision::sam3::IMAGE,
    crate::vision::sam3::TRACKER,
    crate::vision::sam3::TRACKER_VIDEO,
    crate::vision::sam3::VIDEO,
    crate::encoder::sam3_lite_text::TEXT,
    crate::encoder::sam3_lite_text::IMAGE,
    crate::moonshine_streaming::MODEL,
    crate::moonshine_streaming::ENCODER,
    crate::lxmert::REGISTRATION,
    crate::vision::vitpose::POSE,
    crate::vision::vitpose::BACKBONE,
    crate::lilt::REGISTRATION,
    crate::vision::uvdoc::REGISTRATION,
    crate::vision::uvdoc::BACKBONE,
    crate::vision::superpoint::REGISTRATION,
    crate::cohere_compass_text::REGISTRATION,
    crate::voxtral::REGISTRATION,
    crate::voxtral::ENCODER_REGISTRATION,
    crate::voxtral::REALTIME_REGISTRATION,
    FamilyRegistration::new("albert").with_encoder(albert::prepare, true),
    crate::ast::REGISTRATION,
    absolute_seq2seq::BART,
    relative_bias::BEIT,
    FamilyRegistration::new("bert").with_encoder(bert::prepare, true),
    bert_generation::REGISTRATION,
    absolute_seq2seq::BLENDERBOT,
    absolute_seq2seq::BLENDERBOT_SMALL,
    FamilyRegistration::new("bloom").with_causal(bloom::prepare),
    FamilyRegistration::new("camembert").with_encoder(roberta::prepare_camembert, true),
    clip::REGISTRATION,
    clip_text::REGISTRATION,
    clip_vision::REGISTRATION,
    clip_vision::CHINESE,
    convbert::REGISTRATION,
    FamilyRegistration::new("convnext").with_vision(convnext::prepare),
    FamilyRegistration::new("convnextv2").with_vision(convnext::prepare_v2),
    dac::REGISTRATION,
    crate::decision_transformer::REGISTRATION,
    crate::jev_head::REGISTRATION,
    crate::jev_head::TINY_REGISTRATION,
    crate::higgs_audio::REGISTRATION,
    FamilyRegistration::new("data2vec-text").with_encoder(roberta::prepare_data2vec_text, true),
    waveform::DATA2VEC_AUDIO,
    relative_bias::DATA2VEC_VISION,
    FamilyRegistration::new("deberta").with_encoder(deberta::prepare_original, true),
    FamilyRegistration::new("deberta-v2").with_encoder(deberta::prepare_v2, true),
    FamilyRegistration::new("deit").with_vision(vit::prepare_deit),
    FamilyRegistration::new("dinov2").with_vision(dinov2::prepare),
    FamilyRegistration::new("dinov2_with_registers").with_vision(dinov2::prepare_with_registers),
    crate::vision::dinov3_convnext::REGISTRATION,
    dinov3_vit::REGISTRATION,
    FamilyRegistration::new("distilbert").with_encoder(distilbert::prepare, true),
    crate::encoder::dpr::REGISTRATION,
    efficientnet::REGISTRATION,
    FamilyRegistration::new("electra").with_encoder(electra::prepare, true),
    crate::encoder::embedding_gemma2::TEXT,
    crate::encoder::embedding_gemma2::COMPOSITE,
    crate::vision::gemma4::REGISTRATION,
    encodec::REGISTRATION,
    FamilyRegistration::new("falcon").with_causal(|bytes, _| falcon::prepare(bytes)),
    hifi_gan::FASTSPEECH2_REGISTRATION,
    hifi_gan::FASTSPEECH2_PAIRED,
    FamilyRegistration::new("fnet").with_encoder(fnet::prepare, false),
    FamilyRegistration::new("gpt2").with_causal(|bytes, _| gpt::prepare_gpt2(bytes)),
    FamilyRegistration::new("gpt_bigcode").with_causal(|bytes, _| gpt::prepare_bigcode(bytes)),
    FamilyRegistration::new("gpt_neo").with_causal(|bytes, _| gpt_neo::prepare(bytes)),
    FamilyRegistration::new("gpt_neox").with_causal(|bytes, _| gpt_neox::prepare(bytes)),
    FamilyRegistration::new("gptj").with_causal(|bytes, _| gpt::prepare_gptj(bytes)),
    crate::glm_image_vq::REGISTRATION,
    crate::vision::glm_axial_vision::NEXT,
    crate::vision::glm_axial_vision::PARENT,
    crate::encoder::postnorm_rotary::GTE,
    crate::encoder::postnorm_rotary::JINA,
    crate::encoder::postnorm_rotary::NOMIC,
    hifi_gan::LEGACY,
    waveform::HUBERT,
    idefics3::REGISTRATION,
    crate::vision::internvl_vision::REGISTRATION,
    crate::muse_spark_audio::REGISTRATION,
    crate::muse_spark_audio::PARENT,
    crate::muse_vision::GLIMMER,
    crate::muse_vision::SPARK,
    crate::muse_vision_projector::GLIMMER,
    crate::nemotron_rotary_audio::ASR,
    crate::nemotron_rotary_audio::DIARIZATION,
    crate::nemotron_rotary_audio::TIMESTAMP,
    crate::nemotron_rotary_audio::PARENT,
    crate::nemotron_speaker_fusion::REGISTRATION,
    FamilyRegistration::new("ijepa").with_vision(vit::prepare_ijepa),
    layoutlm::REGISTRATION,
    crate::lfm3::REGISTRATION,
    crate::minimax_m3_projector::REGISTRATION,
    crate::mistral_large4_projector::REGISTRATION,
    crate::mistral_large4_indexer::REGISTRATION,
    crate::cohere_asr_v2::REGISTRATION,
    crate::cohere_asr_v2::ENCODER_REGISTRATION,
    crate::fun_asr_nano_encoder::REGISTRATION,
    crate::fun_asr_nano_encoder::ENCODER_REGISTRATION,
    crate::omniasr_audio::REGISTRATION,
    crate::omniasr_audio::AUDIO_REGISTRATION,
    crate::parakeet_encoder::REGISTRATION,
    crate::parakeet_encoder::ENCODER_REGISTRATION,
    crate::parakeet_encoder::CTC_REGISTRATION,
    crate::parakeet_encoder::RNNT_REGISTRATION,
    crate::vision::cohere_compass::PARENT,
    crate::vision::cohere_compass::VISION,
    crate::vision::llava_onevision15::REGISTRATION,
    crate::vision::llava_onevision15::VISION_REGISTRATION,
    crate::vision::ovis25::REGISTRATION,
    crate::vision::ovis25::STANDALONE_REGISTRATION,
    crate::vision::step3p7_projector::REGISTRATION,
    crate::vision::exaone45::REGISTRATION,
    crate::vision::exaone45::VISION_REGISTRATION,
    crate::vision::qianfan_projector::REGISTRATION,
    crate::vision::lightglue_assignment::REGISTRATION,
    crate::mistral_large4_projector::MISTRAL3,
    crate::vision::lfm3_vision::REGISTRATION,
    crate::vision::lfm3_vision::PARENT,
    levit::REGISTRATION,
    longformer::REGISTRATION,
    absolute_seq2seq::M2M100,
    absolute_seq2seq::MARIAN,
    absolute_seq2seq::MBART,
    absolute_seq2seq::MVP,
    FamilyRegistration::new("megatron-bert").with_encoder(bert::prepare_megatron, true),
    crate::vision::mgp_str::REGISTRATION,
    FamilyRegistration::new("mobilenet_v2").with_vision(mobilenet::prepare),
    crate::vision::mobilenet_v1::REGISTRATION,
    mobilevit::REGISTRATION,
    FamilyRegistration::new("modernbert").with_encoder(modernbert::prepare, true),
    FamilyRegistration::new("mpnet").with_encoder(mpnet::prepare, true),
    FamilyRegistration::new("mpt").with_causal(|bytes, _| mpt::prepare(bytes)),
    FamilyRegistration::new("mt5").with_encoder_decoder(t5::prepare_mt5),
    FamilyRegistration::new("openai-gpt").with_causal(|bytes, _| openai_gpt::prepare(bytes)),
    FamilyRegistration::new("opt").with_causal(|bytes, _| opt::prepare(bytes)),
    absolute_seq2seq::PEGASUS,
    absolute_seq2seq::PLBART,
    FamilyRegistration::new("poolformer").with_vision(poolformer::prepare),
    spatial_reduction::PVT_V2,
    qwen2_vl_tower::REGISTRATION,
    crate::vision::qwen4_vision::DENSE,
    crate::vision::qwen4_vision::DENSE_VISION,
    crate::vision::qwen4_vision::MOE,
    crate::vision::qwen4_vision::MOE_VISION,
    crate::vision::qwen4_vision::EXP,
    crate::vision::qwen4_vision::EXP_VISION,
    crate::vision::qwen4_vision::QWEN35_VISION,
    crate::vision::qwen4_vision::QWEN35_MOE,
    crate::vision::qwen4_vision::QWEN35_MOE_VISION,
    qwen3_5::REGISTRATION,
    qwen3_5::TEXT_REGISTRATION,
    regnet::REGISTRATION,
    FamilyRegistration::new("rembert").with_encoder(bert::prepare_rembert, true),
    FamilyRegistration::new("resnet").with_vision(resnet::prepare),
    FamilyRegistration::new("roberta").with_encoder(roberta::prepare, true),
    FamilyRegistration::new("roberta-prelayernorm")
        .with_encoder(roberta::prepare_prelayernorm, true),
    FamilyRegistration::new("roformer").with_encoder(roformer::prepare, true),
    crate::rwkv::REGISTRATION,
    spatial_reduction::SEGFORMER,
    waveform::SEW,
    waveform::SEW_D,
    siglip::REGISTRATION,
    siglip_text::REGISTRATION,
    siglip_vision::REGISTRATION,
    siglip::SIGLIP2,
    siglip_text::SIGLIP2_TEXT,
    siglip2_vision::REGISTRATION,
    hifi_gan::SPEECHT5_REGISTRATION,
    squeezebert::REGISTRATION,
    crate::vision::swiftformer::REGISTRATION,
    swin::REGISTRATION,
    FamilyRegistration::new("t5").with_encoder_decoder(t5::prepare),
    waveform::UNISPEECH,
    waveform::UNISPEECH_SAT,
    FamilyRegistration::new("vit").with_vision(vit::prepare),
    FamilyRegistration::new("vit_msn").with_vision(vit::prepare_msn),
    waveform::WAV2VEC2,
    waveform::WAVLM,
    crate::weathernext2::REGISTRATION,
    whisper::moss::REGISTRATION,
    whisper::audioflamingo3::REGISTRATION,
    whisper::audioflamingo3::PARENT,
    whisper::moss::PARENT,
    whisper::REGISTRATION,
    xlm::REGISTRATION,
    FamilyRegistration::new("xlm-roberta").with_encoder(roberta::prepare_xlm, true),
    FamilyRegistration::new("xlm-roberta-xl").with_encoder(roberta::prepare_xlm_xl, true),
];

fn lookup(model_type: &str) -> Option<&'static FamilyRegistration> {
    REGISTRATIONS
        .iter()
        .find(|family| family.model_type == model_type)
}

pub(crate) fn encoder(model_type: &str) -> Option<&'static EncoderProfile> {
    lookup(model_type)?.encoder.as_ref()
}

pub(crate) fn registered(model_type: &str) -> bool {
    lookup(model_type).is_some()
}

pub(crate) fn explicit_component(model_type: &str) -> Option<&'static str> {
    lookup(model_type)?.explicit_component
}

pub(crate) fn causal_prepare(model_type: &str) -> Option<CausalPrepare> {
    lookup(model_type)?.causal
}

pub(crate) fn encoder_decoder(model_type: &str) -> Option<EncoderDecoderPrepare> {
    lookup(model_type)?.encoder_decoder
}

pub(crate) fn vision_prepare(model_type: &str) -> Option<VisionPrepare> {
    lookup(model_type)?.vision
}

pub(crate) fn task_export(model_type: &str) -> Option<TaskExport> {
    lookup(model_type)?.export
}
