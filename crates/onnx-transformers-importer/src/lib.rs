//! A local, data-only frontend for supported Transformers checkpoints.
mod absolute_seq2seq;
mod affine_decoder;
mod alibi;
mod ast;
mod bloom;
mod clip;
mod cohere_asr_v2;
mod cohere_compass_text;
mod config;
mod prompt_features;
pub use prompt_features::{ImportedPromptFeatures, import_qwen3_prompt_features};
mod dac;
mod decision_transformer;
mod encodec;
mod encoder;
mod falcon;
mod family_registry;
mod glm_image_vq;
mod gpt;
mod gpt_neo;
mod gpt_neox;
mod hifi_gan;
mod higgs_audio;
mod idefics3;
mod jev_head;
mod lfm3;
mod lilt;
mod lxmert;
mod minimax_m3_projector;
mod mistral_large4_indexer;
mod moonshine_streaming;
pub use cohere_asr_v2::{
    ImportedCohereAsrV2Boundary, import_cohere_asr_v2_alignment_encoder_checkpoint,
    import_cohere_asr_v2_attention_checkpoint, import_cohere_asr_v2_boundary_checkpoint,
    import_cohere_asr_v2_checkpoint, import_cohere_asr_v2_convolution_checkpoint,
    import_cohere_asr_v2_cross_attention_checkpoint, import_cohere_asr_v2_decoder_checkpoint,
    import_cohere_asr_v2_encoder_checkpoint, import_cohere_asr_v2_projected_encoder_checkpoint,
    import_cohere_asr_v2_subsampler_checkpoint, import_cohere_asr_v2_timestamp_encoder_checkpoint,
};
mod fun_asr_nano_encoder;
mod mel_subsampling;
mod omniasr_audio;
mod parakeet_encoder;
pub use omniasr_audio::{
    ImportedOmniAsrAudio, ImportedOmniAsrCtc, import_omniasr_audio_checkpoint,
    import_omniasr_ctc_checkpoint,
};
pub use parakeet_encoder::{
    ImportedParakeetCtc, ImportedParakeetRnntStep, ImportedParakeetTdtStep,
    import_parakeet_attention_checkpoint, import_parakeet_ctc_checkpoint,
    import_parakeet_encoder_checkpoint, import_parakeet_preprocessing,
    import_parakeet_rnnt_step_checkpoint, import_parakeet_subsampler_checkpoint,
    import_parakeet_tdt_step_checkpoint,
};
mod mistral_large4_projector;
pub use fun_asr_nano_encoder::{
    ImportedFunAsrNanoEncoder, ImportedFunAsrNanoText, import_fun_asr_nano_adaptor_checkpoint,
    import_fun_asr_nano_audio_checkpoint, import_fun_asr_nano_encoder_checkpoint,
    import_fun_asr_nano_text_checkpoint,
};
pub use mistral_large4_indexer::{
    ImportedMistralLarge4Indexer, import_mistral_large4_indexer_checkpoint,
};
mod mpt;
mod muse_spark_audio;
mod muse_vision;
mod muse_vision_projector;
mod nemotron_rotary_audio;
mod nemotron_speaker_fusion;
mod openai_gpt;
mod opt;
mod qwen3_5;
mod registry;
mod resolver;
mod rwkv;
mod siglip;
mod t5;
mod vision;
mod voxtral;
mod waveform;
mod weathernext2;
mod whisper;

pub use voxtral::{
    ImportedVoxtralProjector, ImportedVoxtralRealtimeProjector, ImportedVoxtralText,
    VoxtralRealtimeInputProfile, VoxtralRealtimeOfflinePlan, VoxtralRealtimePadding,
    VoxtralRealtimeStreamEnd, VoxtralRealtimeStreamingPlan, import_voxtral_audio_checkpoint,
    import_voxtral_encoder_checkpoint, import_voxtral_projector_checkpoint,
    import_voxtral_realtime_audio_checkpoint, import_voxtral_realtime_encoder_checkpoint,
    import_voxtral_realtime_input_profile, import_voxtral_realtime_padding,
    import_voxtral_realtime_projector_checkpoint, import_voxtral_realtime_stem_checkpoint,
    import_voxtral_realtime_text_checkpoint, import_voxtral_text_checkpoint,
};

use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_loader::{
    AdmittedSafeTensors, KeyedTensorMetadata, OpenedWeightSource, SafeTensorsLayout, WeightStore,
    bind_graph_keyed_weights,
};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
pub use nxrt_mobius::models::dense::{DenseHistoryOptions, LogitsRows};
use nxrt_mobius::{
    builder::{Limits, Parameter},
    component::{ComponentArtifact, LinearWeights, TensorBinding},
    models::{
        decoder::{BuiltModel, TaskOptions},
        dense::{
            self, AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy,
            DenseDefinition, DenseLayerDefinition, DenseModelExtensions, DenseSharedWeights,
            DenseWeights, FeedForwardWeights, FinishDefinition, GateUpWeights,
            LayerAttentionExtensions, LayerRotary, NormalizationKind, NormalizationWeights,
            PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind, RoutedCustomWeights,
            SplitExpertWeights, XIeluScalarSource,
        },
    },
    nn::{
        Activation, ExpertActivation, ExpertWeightPlacement, RouterScore, Routing,
        SelectedNormalization,
    },
};
use serde::{Deserialize, de::IgnoredAny};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    path::Path,
    sync::Arc,
};

pub use absolute_seq2seq::{ImportedAbsoluteSeq2SeqCheckpoint, import_absolute_seq2seq_checkpoint};
pub use ast::{AstTask, ImportedAst, import_ast_checkpoint};
pub use clip::{ImportedClip, import_clip_checkpoint};
pub use cohere_compass_text::{
    CohereCompassPromptInputs, CompassVisualRow, ImportedCohereCompassPrompt,
    import_cohere_compass_deepstack_decoder_checkpoint,
    import_cohere_compass_multimodal_decoder_checkpoint, import_cohere_compass_prompt_checkpoint,
    import_cohere_compass_text_checkpoint,
};
pub use dac::{
    DacDecoderInput, ImportedDacDecoder, ImportedDacEncoder, import_dac_decoder_checkpoint,
    import_dac_encoder_checkpoint,
};
pub use decision_transformer::{
    ImportedDecisionTransformer, import_decision_transformer_checkpoint,
};
pub use encodec::{
    EncodecChunking, ImportedEncodecDecoder, ImportedEncodecEncoder,
    import_encodec_decoder_checkpoint, import_encodec_encoder_checkpoint,
};
pub use encoder::clip_text::{
    ImportedClipText, ImportedSam3Prompt, import_clip_text_checkpoint,
    import_clip_text_conditioning, import_sam3_prompt_checkpoint,
};
pub use encoder::embedding_gemma2::audio_conv::{
    EmbeddingGemma2AudioFeedForward, ImportedEmbeddingGemma2AudioAttention,
    ImportedEmbeddingGemma2AudioConv, ImportedEmbeddingGemma2AudioEncoder,
    ImportedEmbeddingGemma2AudioFeedForward, import_embedding_gemma2_audio_attention_checkpoint,
    import_embedding_gemma2_audio_conv_checkpoint,
    import_embedding_gemma2_audio_encoder_checkpoint,
    import_embedding_gemma2_audio_feed_forward_checkpoint,
};
pub use encoder::embedding_gemma2::audio_readout::{
    ImportedEmbeddingGemma2AudioReadout, import_embedding_gemma2_audio_readout_checkpoint,
};
pub use encoder::embedding_gemma2::audio_stem::{
    ImportedEmbeddingGemma2AudioStem, import_embedding_gemma2_audio_stem_checkpoint,
};
pub use encoder::embedding_gemma2::media::{
    EmbeddingGemma2Media, ImportedEmbeddingGemma2MediaProjector,
    import_embedding_gemma2_media_projector_checkpoint,
};
pub use encoder::embedding_gemma2::vision_encoder::{
    ImportedEmbeddingGemma2VisionEncoder, import_embedding_gemma2_vision_encoder_checkpoint,
};
pub use encoder::embedding_gemma2::vision_pool::{
    ImportedEmbeddingGemma2VisionPool, ImportedEmbeddingGemma2VisionTower,
    import_embedding_gemma2_vision_pool_checkpoint,
    import_embedding_gemma2_vision_tower_checkpoint,
};
pub use encoder::embedding_gemma2::vision_stem::{
    ImportedEmbeddingGemma2VisionStem, import_embedding_gemma2_vision_stem_checkpoint,
};
pub use encoder::embedding_gemma2::{
    import_embedding_gemma2_media_sentence_checkpoint, import_embedding_gemma2_sentence_checkpoint,
};
pub use encoder::layoutlm::{ImportedLayoutLmCheckpoint, import_layoutlm_checkpoint};
pub use encoder::sam3_lite_text::{
    ImportedSam3LiteTextEncoder, import_sam3_lite_text_encoder_checkpoint,
    import_sam3_lite_text_prompt_checkpoint,
};
pub use encoder::siglip_text::{ImportedSiglipText, import_siglip_text_checkpoint};
pub use encoder::xlm::{XlmFeaturePorts, import_xlm_feature_checkpoint};
pub use encoder::{
    ImportedEncoderCheckpoint, import_albert_pretraining_checkpoint,
    import_bert_pretraining_checkpoint, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_next_sentence_prediction_checkpoint, import_question_answering_checkpoint,
    import_replaced_token_detection_checkpoint, import_sequence_classification_checkpoint,
    import_token_classification_checkpoint,
};
pub use glm_image_vq::{ImportedGlmImageVqEncoder, import_glm_image_vq_encoder_checkpoint};
pub use hifi_gan::{ImportedHifiGan, VocoderGeometry, import_hifi_gan_checkpoint};
pub use higgs_audio::semantic::{
    ImportedHiggsAudioV2SemanticReadout, import_higgs_audio_v2_hubert_checkpoint,
    import_higgs_audio_v2_semantic_readout_checkpoint,
};
pub use higgs_audio::{
    ImportedHiggsAudioV2AcousticEncoder, ImportedHiggsAudioV2Decoder,
    ImportedHiggsAudioV2Quantizer, import_higgs_audio_v2_acoustic_encoder_checkpoint,
    import_higgs_audio_v2_decoder_checkpoint, import_higgs_audio_v2_quantizer_checkpoint,
};
pub use idefics3::{ImportedIdefics3Connector, import_idefics3_connector_checkpoint};
pub use jev_head::{
    ImportedJevDecisionHead, ImportedTinyJev, import_jev_decision_head_checkpoint,
    import_tiny_jev_checkpoint, import_tiny_jev_decision_head_checkpoint,
};
pub use lfm3::import_lfm3_checkpoint;
pub use lilt::{
    ImportedLilt, ImportedLiltEmbeddings, import_lilt_checkpoint, import_lilt_embeddings_checkpoint,
};
pub use lxmert::{
    ImportedLxmertEncoder, ImportedLxmertPretraining, ImportedLxmertQuestionAnswering,
    ImportedLxmertRegionEmbeddings, import_lxmert_encoder_checkpoint,
    import_lxmert_pretraining_checkpoint, import_lxmert_qa_checkpoint,
    import_lxmert_region_embeddings_checkpoint,
};
pub use minimax_m3_projector::{
    ImportedMiniMaxM3Projector, import_minimax_m3_projector_checkpoint,
};
pub use mistral_large4_projector::{
    ImportedMistral3Projector, ImportedMistralLarge4Projector, MistralLarge4PatchIndices,
    MistralLarge4ProjectorLayout, import_mistral_large4_projector_checkpoint,
    import_mistral3_projector_checkpoint,
};
pub use moonshine_streaming::{
    ImportedMoonshineStreamingDecoder, ImportedMoonshineStreamingEncoder,
    ImportedMoonshineStreamingFrontend, ImportedMoonshineStreamingMemory,
    ImportedMoonshineStreamingProjectedDecoder, ImportedMoonshineStreamingSelfAttention,
    ImportedMoonshineStreamingWaveformLogits, import_moonshine_streaming_decoder_checkpoint,
    import_moonshine_streaming_decoder_with_history_checkpoint,
    import_moonshine_streaming_encoder_checkpoint, import_moonshine_streaming_frontend_checkpoint,
    import_moonshine_streaming_memory_checkpoint,
    import_moonshine_streaming_projected_decoder_checkpoint,
    import_moonshine_streaming_self_attention_checkpoint,
    import_moonshine_streaming_waveform_logits_checkpoint,
};
pub use muse_spark_audio::{ImportedMuseSparkAudio, import_muse_spark_audio_checkpoint};
pub use muse_vision::{
    ImportedMuseVision, MuseVisionLayout, MuseVisionPlan, import_muse_vision_checkpoint,
};
pub use muse_vision_projector::{
    ImportedMuseVisionProjector, import_muse_vision_projector_checkpoint,
};
pub use nemotron_rotary_audio::{
    ImportedNemotronRotaryAudio, NemotronAudioComponent, NemotronRotaryAudioPorts,
    import_nemotron_rotary_audio_checkpoint,
};
pub use nemotron_speaker_fusion::{
    ImportedNemotronSpeakerFusion, import_nemotron_speaker_fusion_checkpoint,
};
pub use resolver::{ArchitectureResolvers, CheckpointTensors};
pub use rwkv::import_rwkv4_step_checkpoint;
pub use siglip::{ImportedSiglip, SiglipVisionInput, import_siglip_checkpoint};
pub use t5::{
    ImportedEncoderDecoderCheckpoint, ImportedT5Encoder, import_encoder_decoder_checkpoint,
    import_t5_encoder_batch, import_t5_encoder_checkpoint,
};
pub use vision::clip_vision::{
    ImportedClipVision, bind_nested_clip_vision, import_clip_vision_checkpoint,
};
pub use vision::cohere_compass::{
    CohereCompassMerger, CohereCompassPositionInputs, CohereCompassVisionInputs,
    ImportedCohereCompassPatchStem, ImportedCohereCompassPositions, ImportedCohereCompassVision,
    import_cohere_compass_frame_block_checkpoint, import_cohere_compass_merger_checkpoint,
    import_cohere_compass_patch_stem_checkpoint, import_cohere_compass_positions_checkpoint,
    import_cohere_compass_vision_checkpoint,
};
pub use vision::dinov3_convnext::{
    ImportedDinov3ConvNextBackbone, import_dinov3_convnext_backbone_checkpoint,
};
pub use vision::exaone45::{
    Exaone45VisionInputs, ImportedExaone45Merger, ImportedExaone45PatchStem, ImportedExaone45Text,
    ImportedExaone45Vision, import_exaone45_merger_checkpoint,
    import_exaone45_patch_stem_checkpoint, import_exaone45_text_checkpoint,
    import_exaone45_vision_checkpoint,
};
pub use vision::gemma4::{ImportedGemma4Vision, import_gemma4_vision_checkpoint};
pub use vision::glm_axial_vision::{ImportedGlm5NextVision, import_glm5_next_vision_checkpoint};
pub use vision::lfm3_vision::{ImportedLfm3Vision, import_lfm3_vision_checkpoint};
pub use vision::lightglue_assignment::{
    ImportedLightGlueAssignment, import_lightglue_assignment_checkpoint,
};
pub use vision::llava_onevision15::{
    ImportedLlavaOnevision15PatchStem, ImportedLlavaOnevision15Vision,
    LlavaOnevision15VisionInputs, import_llava_onevision15_frame_block_checkpoint,
    import_llava_onevision15_frame_prelude_checkpoint, import_llava_onevision15_merger_checkpoint,
    import_llava_onevision15_patch_stem_checkpoint, import_llava_onevision15_vision_checkpoint,
};
pub use vision::mgp_str::{ImportedMgpStr, import_mgp_str_checkpoint};
pub use vision::ovis25::{
    ImportedOvis25PatchStem, ImportedOvis25PositionTaps, ImportedOvis25Positions,
    ImportedOvis25StandaloneVision, ImportedOvis25Text, ImportedOvis25TransformersText,
    ImportedOvis25VideoPreprocessing, ImportedOvis25Vision, ImportedOvis25VisionEncoder,
    Ovis25FramewiseVideoInputs, Ovis25PositionInputs, Ovis25PositionTaps,
    Ovis25StandaloneVisionInputs, Ovis25VisionEncoderInputs, Ovis25VisionInputs,
    Ovis25VisualEmbeddingInput, import_ovis25_patch_stem_checkpoint,
    import_ovis25_position_taps_checkpoint, import_ovis25_positions_checkpoint,
    import_ovis25_standalone_vision_checkpoint, import_ovis25_text_checkpoint,
    import_ovis25_transformers_image_program, import_ovis25_transformers_text_checkpoint,
    import_ovis25_transformers_video_preprocessing, import_ovis25_transformers_vision_checkpoint,
    import_ovis25_transformers_vision_embeddings_checkpoint,
    import_ovis25_transformers_vision_tokens_checkpoint,
    import_ovis25_transformers_visual_prompt_checkpoint,
    import_ovis25_transformers_visual_tokenizer_checkpoint, import_ovis25_vision_block_checkpoint,
    import_ovis25_vision_checkpoint, import_ovis25_vision_encoder_checkpoint,
    import_ovis25_visual_embedding_checkpoint, import_ovis25_visual_prompt_checkpoint,
    import_ovis25_visual_tokenizer_checkpoint, prepare_ovis25_transformers_prompt_ids,
};
pub use vision::qianfan_projector::{
    ImportedQianfanOcrProjector, import_qianfan_ocr_projector_checkpoint,
};
pub use vision::qianfan_stem::{
    ImportedQianfanOcrStem, import_qianfan_ocr_projected_vision_checkpoint,
    import_qianfan_ocr_stem_checkpoint, import_qianfan_ocr_vision_checkpoint,
};
pub use vision::qianfan_text::{ImportedQianfanOcrText, import_qianfan_ocr_text_checkpoint};
pub use vision::qwen2_vl_tower::{ImportedQwen2VlTower, import_qwen2_vl_tower_checkpoint};
pub use vision::qwen4_vision::{
    ImportedQwen3_5Vision, ImportedQwen4Vision, import_qwen3_5_vision_checkpoint,
    import_qwen4_vision_checkpoint,
};
pub use vision::sam3::import_sam3_tracker_frame_readout_checkpoint;
pub use vision::sam3::import_sam3_tracker_frame_writer_checkpoint;
pub use vision::sam3::prepare_sam3_video_memory_masks;
pub use vision::sam3::{
    ImportedSam3BoxEmbedding, ImportedSam3Vision, ImportedSam3Vit, ImportedSam3VitPatchStem,
    import_sam3_box_embedding_checkpoint, import_sam3_tracker_video_vision_checkpoint,
    import_sam3_video_detector_vision_checkpoint, import_sam3_vision_checkpoint,
    import_sam3_vit_checkpoint, import_sam3_vit_patch_stem_checkpoint,
};
pub use vision::sam3::{ImportedSam3DetrDecoder, import_sam3_detr_decoder_checkpoint};
pub use vision::sam3::{ImportedSam3DetrEncoder, import_sam3_detr_encoder_checkpoint};
pub use vision::sam3::{ImportedSam3GeometryEncoder, import_sam3_geometry_encoder_checkpoint};
pub use vision::sam3::{ImportedSam3ImageHead, import_sam3_image_head_checkpoint};
pub use vision::sam3::{ImportedSam3MaskDecoder, import_sam3_mask_decoder_checkpoint};
pub use vision::sam3::{ImportedSam3QueryScoring, import_sam3_query_scoring_checkpoint};
pub use vision::sam3::{
    ImportedSam3TextPromptedImage, import_sam3_text_and_box_prompted_image_checkpoint,
    import_sam3_text_prompted_image_checkpoint,
};
pub use vision::sam3::{
    ImportedSam3TrackerFrameBank, Sam3TrackerFrameSelection, Sam3TrackerFrameSelector,
    Sam3TrackerStoredFrame, import_sam3_tracker_frame_bank_checkpoint,
    import_sam3_tracker_frame_reader_checkpoint, import_sam3_tracker_frame_selector,
};
pub use vision::sam3::{
    ImportedSam3TrackerImageMasks, ImportedSam3TrackerMaskDecoder, ImportedSam3TrackerTwoWay,
    import_sam3_tracker_guided_masks_checkpoint, import_sam3_tracker_guided_two_way_checkpoint,
    import_sam3_tracker_image_mask_feedback_checkpoint, import_sam3_tracker_image_masks_checkpoint,
    import_sam3_tracker_mask_decoder_checkpoint, import_sam3_tracker_mask_feedback_checkpoint,
    import_sam3_tracker_selected_masks_checkpoint, import_sam3_tracker_sparse_mask_checkpoint,
    import_sam3_tracker_two_way_checkpoint, import_sam3_tracker_video_external_mask_checkpoint,
    import_sam3_tracker_video_initial_masks_checkpoint,
    import_sam3_tracker_video_mask_feedback_checkpoint, import_sam3_tracker_video_masks_checkpoint,
};
pub use vision::sam3::{
    ImportedSam3TrackerMaskOverride, import_sam3_tracker_video_mask_override_checkpoint,
};
pub use vision::sam3::{
    ImportedSam3TrackerMaskPrompt, ImportedSam3TrackerMemoryAttention,
    ImportedSam3TrackerMemoryEncoder, ImportedSam3TrackerMemoryMask,
    ImportedSam3TrackerPointerStage, ImportedSam3TrackerPrompts, Sam3TrackerSparsePrompts,
    import_sam3_tracker_mask_prompt_checkpoint, import_sam3_tracker_memory_attention_checkpoint,
    import_sam3_tracker_memory_encoder_checkpoint, import_sam3_tracker_memory_entry_checkpoint,
    import_sam3_tracker_memory_mask_checkpoint, import_sam3_tracker_pointer_packing_checkpoint,
    import_sam3_tracker_pointer_projection_checkpoint, import_sam3_tracker_prompts_checkpoint,
    import_sam3_tracker_video_override_pointer_gate_checkpoint,
};
pub use vision::sam3::{
    ImportedSam3TrackerVideoComponents, ImportedSam3TrackerVideoExternalMaskComponents,
    ImportedSam3VideoParent, import_sam3_tracker_video_components,
    import_sam3_tracker_video_external_mask_components, import_sam3_video_parent,
};
pub use vision::sam3::{
    Sam3VideoAssociation, Sam3VideoAssociationDetection, Sam3VideoAssociationTrack,
    Sam3VideoAssociator, Sam3VideoDetection, Sam3VideoDetectionFilter, Sam3VideoPromptDetections,
    Sam3VideoSelectedMask, import_sam3_video_associator, import_sam3_video_detection_filter,
};
pub use vision::sam3::{
    Sam3VideoFrame, Sam3VideoFrameObservation, Sam3VideoFramePlan, Sam3VideoFramePlanner,
    Sam3VideoFrameState, Sam3VideoMemoryBatch, Sam3VideoObjectResult, Sam3VideoObjectScore,
    Sam3VideoPreparedUpdate, Sam3VideoTrackPrediction, finish_sam3_video_results,
    import_sam3_video_frame_planner, import_sam3_video_frame_program,
};
pub use vision::sam3::{
    Sam3VideoLifecycle, Sam3VideoLifecycleState, Sam3VideoLifecycleUpdate,
    import_sam3_video_lifecycle,
};
pub use vision::sam3::{
    Sam3VideoNewObject, Sam3VideoReconditioningMask, Sam3VideoUpdatePlan, Sam3VideoUpdatePlanner,
    import_sam3_video_update_planner,
};
pub use vision::sam3::{
    Sam3VideoOcclusionPolicy, Sam3VideoOcclusionUpdate, import_sam3_video_occlusion_policy,
};
pub use vision::siglip_vision::{ImportedSiglipVision, import_siglip_vision_checkpoint};
pub use vision::siglip2_vision::{
    ImportedSiglip2ImageClassifier, ImportedSiglip2Vision,
    import_siglip2_image_classification_checkpoint, import_siglip2_vision_checkpoint,
};
pub use vision::step3p7_embeddings::{
    ImportedStep3p7AttentionReadout, ImportedStep3p7Embeddings, ImportedStep3p7Experts,
    ImportedStep3p7FeedForward, ImportedStep3p7Qkv, ImportedStep3p7Readout, ImportedStep3p7Router,
    import_step3p7_attention_checkpoint, import_step3p7_attention_context_checkpoint,
    import_step3p7_attention_readout_checkpoint, import_step3p7_decoder_checkpoint,
    import_step3p7_dense_block_checkpoint, import_step3p7_embeddings_checkpoint,
    import_step3p7_experts_checkpoint, import_step3p7_feed_forward_checkpoint,
    import_step3p7_qkv_checkpoint, import_step3p7_readout_checkpoint,
    import_step3p7_rotary_qkv_checkpoint, import_step3p7_routed_block_checkpoint,
    import_step3p7_router_checkpoint,
};
pub use vision::step3p7_projector::{
    ImportedStep3p7Projector, import_step3p7_projector_checkpoint,
};
pub use vision::step3p7_stem::{
    ImportedStep3p7Stem, import_step3p7_projected_vision_checkpoint,
    import_step3p7_stem_checkpoint, import_step3p7_vision_checkpoint,
};
pub use vision::superpoint::{import_superpoint_checkpoint, import_superpoint_dense_checkpoint};
pub use vision::uvdoc::{
    ImportedUvDoc, ImportedUvDocBackbone, import_uvdoc_backbone_checkpoint, import_uvdoc_checkpoint,
};
pub use vision::vitpose::{
    ImportedVitPoseBackbone, ImportedVitPoseHeatmaps, ImportedVitPosePatchStem,
    import_vitpose_backbone_checkpoint, import_vitpose_heatmaps_checkpoint,
    import_vitpose_patch_stem_checkpoint,
};
pub use vision::{
    ImageFeatureLayout, ImportedBeitMaskedImage, ImportedImageClassifier, ImportedImageFeatures,
    ImportedSegformerSegmentation, import_beit_masked_image_checkpoint,
    import_image_classification_checkpoint, import_image_feature_checkpoint,
    import_segformer_segmentation_checkpoint,
};
pub use waveform::{
    ImportedWaveformClassifier, ImportedWaveformCtc, ImportedWaveformFeatures,
    ImportedWaveformXVector, WaveformGeometry, WaveformMask, XVectorSampleRequirements,
    import_data2vec_audio_checkpoint, import_hubert_checkpoint, import_sew_checkpoint,
    import_sew_d_checkpoint, import_unispeech_checkpoint, import_unispeech_sat_checkpoint,
    import_wav2vec2_checkpoint, import_waveform_classification_checkpoint,
    import_waveform_ctc_checkpoint, import_waveform_xvector_checkpoint, import_wavlm_checkpoint,
};
pub use whisper::audioflamingo3::projector::{
    ImportedAudioFlamingo3Projector, import_audioflamingo3_projector_checkpoint,
};
pub use whisper::audioflamingo3::text::{
    ImportedAudioFlamingo3Text, import_audioflamingo3_text_checkpoint,
};
pub use whisper::audioflamingo3::{
    ImportedAudioFlamingo3Encoder, import_audioflamingo3_encoder_checkpoint,
};
pub use whisper::moss::projector::{
    ImportedMossAudioProjector, import_moss_transcribe_diarize_projector_checkpoint,
};
pub use whisper::moss::text::{ImportedMossText, import_moss_transcribe_diarize_text_checkpoint};
pub use whisper::moss::{ImportedMossAudio, import_moss_transcribe_diarize_audio_checkpoint};
pub use whisper::{
    ImportedWhisperCheckpoint, ImportedWhisperEncoder, import_whisper_checkpoint,
    import_whisper_encoder_checkpoint,
};

const CONFIG: &str = "config.json";
const SINGLE: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";
const EMBEDDING: &str = "model.embed_tokens.weight";
const HEAD: &str = "lm_head.weight";
mod placeholder_decoder;

/// Limits on the portable graph, independent of the original checkpoint geometry.
#[derive(Clone, Copy, Debug)]
pub struct ImportOptions {
    pub context_limit: Option<NonZeroUsize>,
    pub graph_limits: Limits,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            context_limit: None,
            graph_limits: Limits {
                max_nodes: 100_000,
                max_inline_bytes: 64 * 1024 * 1024,
            },
        }
    }
}

pub struct ImportedCheckpoint {
    pub model: BuiltModel,
    pub weights: Arc<WeightStore>,
}

/// A source-bound graph and optional workflow, ready for the shared package writer.
pub enum CheckpointExport {
    /// A final set of graphs and the checked v3 declaration.
    Programs(
        Box<
            nxrt_mobius::assembly::ModelArtifact<
                WeightStore,
                nxrt_metadata::program::resolve::ResolvedPackage,
            >,
        >,
    ),
    Single(Box<SingleGraphExport>),
    Assembly(Box<nxrt_mobius::assembly::ModelArtifact<WeightStore>>),
}

pub struct SingleGraphExport {
    pub graph: nxrt_ir::Graph,
    pub weights: Arc<WeightStore>,
    pub metadata: Option<nxrt_metadata::InferenceMetadata>,
}

/// Select whether package-owned resources should be bound at import.
#[derive(Clone, Copy)]
pub enum ExportTarget<'a> {
    Graph,
    Workflow(&'a str),
    Package(&'a str),
}
impl<'a> ExportTarget<'a> {
    fn artifact(self) -> Option<&'a str> {
        match self {
            Self::Graph => None,
            Self::Workflow(n) | Self::Package(n) => Some(n),
        }
    }
}

/// Select the task at Transformers ingress. The CLI only selects the destination.
pub fn import_for_export(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    target: ExportTarget<'_>,
) -> Result<CheckpointExport> {
    let options = ImportOptions::default();
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    if let Some(export) =
        family_registry::task_export(&resolver::checkpoint_identity(&bytes)?.model_type)
    {
        return export(directory, admission, options.graph_limits, &bytes, target);
    }
    let imported = import_checkpoint(directory, admission, options)
        .context("import local Transformers decoder")?;
    let metadata = target
        .artifact()
        .map(|name| decoder_export_metadata(directory, &imported.model, name))
        .transpose()?;
    Ok(CheckpointExport::Single(Box::new(SingleGraphExport {
        graph: imported.model.graph,
        weights: imported.weights,
        metadata,
    })))
}

/// Bind an imported decoder to an ONNX workflow using the checkpoint's actual
/// stop IDs. A plain graph export does not require tokenizer facts.
pub fn decoder_export_metadata(
    directory: &Path,
    model: &BuiltModel,
    artifact: &str,
) -> Result<nxrt_metadata::InferenceMetadata> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum StopIds {
        One(u32),
        Many(Vec<u32>),
    }
    #[derive(Deserialize)]
    struct Tokens {
        eos_token_id: StopIds,
        bos_token_id: Option<u32>,
        pad_token_id: Option<u32>,
    }
    let tokens: Tokens = serde_json::from_slice(&read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?)
        .context("workflow export needs eos_token_id in config.json as an integer or list, or export a graph alone with -o")?;
    let facts = nxrt_metadata::TokenFacts {
        eos_token_id: match tokens.eos_token_id {
            StopIds::One(id) => vec![id],
            StopIds::Many(ids) => ids,
        },
        bos_token_id: tokens.bos_token_id,
        pad_token_id: tokens.pad_token_id,
        ..Default::default()
    };
    ensure!(
        facts
            .eos_token_id
            .iter()
            .all(|&id| (id as usize) < model.output_vocab),
        "config.json eos_token_id must be within the decoder output vocabulary"
    );
    Ok(model.export_metadata(artifact, &facts)?)
}

struct DecoderDefinition {
    model: DenseDefinition,
    attention_extensions: BTreeMap<usize, LayerAttentionExtensions>,
    model_extensions: DenseModelExtensions,
}

/// Build and bind an opset-29 decoder from a local immutable checkpoint.
///
/// The returned store retains the original admitted file windows. No model code
/// runs and no tensor bytes are converted. Mobius performs the graph's math in
/// Float32, with explicit ONNX casts from narrow checkpoint storage.
pub fn import_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCheckpoint> {
    import_checkpoint_impl(directory, admission, options, None)
}

/// Import with app-supplied, data-only architecture resolvers. Built-in
/// architectures are always resolved by this frontend, never by a registration.
pub fn import_checkpoint_with_resolvers(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    resolvers: &ArchitectureResolvers,
) -> Result<ImportedCheckpoint> {
    import_checkpoint_impl(directory, admission, options, Some(resolvers))
}

fn import_checkpoint_impl(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    resolvers: Option<&ArchitectureResolvers>,
) -> Result<ImportedCheckpoint> {
    let (bytes, resolve, source, task) =
        open_decoder(directory, admission.clone(), options, resolvers)?;
    let mut model = resolve
        .build(&bytes, &source, task, options.graph_limits)
        .context("build the portable decoder graph; check geometry and graph limits")?;
    let (component, weights) = bind_component(
        "decoder",
        ComponentArtifact::from_parts(model.graph, model.decoder.state_groups),
        &source,
        admission,
    )?;
    (model.graph, model.decoder.state_groups) = component.into_parts();
    Ok(ImportedCheckpoint { model, weights })
}

fn open_decoder<'a>(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    resolvers: Option<&'a ArchitectureResolvers>,
) -> Result<(
    Vec<u8>,
    resolver::Selected<'a>,
    AdmittedSafeTensors,
    TaskOptions,
)> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let resolve =
        resolver::select(&bytes, options.context_limit, resolvers).with_context(|| {
            format!(
                "select architecture from {CONFIG} in {}",
                directory.display()
            )
        })?;
    let source = open_checkpoint_weights(directory, admission)?;
    let task = TaskOptions {
        context_limit: options.context_limit,
        ..TaskOptions::default()
    };
    Ok((bytes, resolve, source, task))
}

/// A raw decoder graph with native KV ports and the original checkpoint mappings.
pub struct ImportedDenseHistory {
    pub graph: nxrt_ir::Graph,
    pub weights: Arc<WeightStore>,
    /// Effective context for rotary tables and caller-side capacity checks.
    pub max_sequence_length: usize,
}

/// Import an append-order decoder with opaque past.i and present.i.
/// Use [DenseHistoryOptions] to request logits rows and optional full hidden states.
/// Name an optional INT64 [batch,total_tokens] padding feed to restrict
/// visible keys across the entire history. Omit it for unpadded calls.
/// The graph carries per-layer causal bounds, windows and chronological key bias. For other attention
/// policies use the explicit tensor contract in [import_checkpoint].
pub fn import_dense_with_history_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    resolvers: Option<&ArchitectureResolvers>,
    ports: DenseHistoryOptions<'_>,
) -> Result<ImportedDenseHistory> {
    let (bytes, resolve, source, task) =
        open_decoder(directory, admission.clone(), options, resolvers)?;
    let module = dense_module(resolve.dense(&bytes, &source)?, options.graph_limits)?;
    let max_sequence_length = task.effective_context(module.source_context());
    let graph = dense::CausalLMTask { options: task }
        .build_with_history(&module, options.graph_limits, ports)
        .context("build the native dense decoder from config.json and SafeTensors")?;
    let (component, weights) = bind_component(
        "decoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedDenseHistory {
        graph: component.into_parts().0,
        weights,
        max_sequence_length,
    })
}

fn build_dense(
    definition: DecoderDefinition,
    task: TaskOptions,
    limits: Limits,
) -> Result<BuiltModel> {
    let module = dense_module(definition, limits)?;
    dense::CausalLMTask { options: task }
        .build(&module, limits)
        .map_err(Into::into)
}

fn dense_module(definition: DecoderDefinition, limits: Limits) -> Result<dense::DenseDecoder> {
    let resolved = dense::resolve_with_model_extensions(
        definition.model,
        512,
        16_384,
        BTreeMap::new(),
        definition.attention_extensions,
        definition.model_extensions,
    )
    .context("resolve Mobius decoder roles; check the original config and parameter geometry")?;
    dense::DenseDecoder::new(resolved, limits.max_inline_bytes)
        .context("construct Mobius dense decoder within the graph limits")
}

fn score_parameter(
    source: &AdmittedSafeTensors,
    model: &str,
    name: &str,
    shape: &[usize],
) -> Result<Parameter> {
    let (_, tensor) = source.tensors().find(|(key, _)| *key == name).with_context(|| {
        format!("{model} checkpoint is missing {name}; restore the original learned scoring parameter")
    })?;
    let layout = if shape.is_empty() {
        "scalar".to_owned()
    } else {
        format!("tensor with shape {shape:?}")
    };
    ensure!(
        tensor.shape == shape && tensor.dtype == DataType::Float32,
        "{model} {name} must be an original Float32 {layout}, got {:?} {:?}; restore the original paired checkpoint",
        tensor.dtype,
        tensor.shape,
    );
    Ok(Parameter::new(TensorBinding {
        name: name.into(),
        storage_dtype: tensor.dtype,
        storage_shape: tensor.shape.clone(),
        logical_shape: tensor.shape.clone(),
        packed_format: None,
    }))
}

/// Use the same owner and final graph checks for every task. Source-specific
/// results keep their task facts; no graph, tensor or mapping is cloned.
fn bind_component(
    name: &str,
    component: ComponentArtifact,
    source: &AdmittedSafeTensors,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    bind_component_files(name, component, &source.keyed_files(), admission)
}
fn bind_component_files(
    name: &str,
    component: ComponentArtifact,
    files: &[nxrt_loader::KeyedWeightFile],
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<(ComponentArtifact, Arc<WeightStore>)> {
    use nxrt_mobius::assembly::ModelAssembly;
    let (component, weights) = component.bind_weights(|graph| {
        bind_graph_keyed_weights(graph, files, Some(admission), &Default::default())
            .with_context(|| format!("bind {name} initializers to original SafeTensors mappings"))
    })?;
    let (entry, _) = ModelAssembly::new(name, component, weights)
        .finish()
        .with_context(|| format!("validate final {name} graph, feedback and retained weights"))?
        .into_single()?;
    Ok(entry.into_parts())
}

fn read_checkpoint_metadata(directory: &Path, member: &str, limit: usize) -> Result<Vec<u8>> {
    Ok(OpenedWeightSource::open_confined(directory, member, member)?.read_metadata(limit)?)
}

fn open_checkpoint_weights(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<AdmittedSafeTensors> {
    open_checkpoint_layout(directory, admission, None)
}

fn open_checkpoint_layout(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    fallback: Option<(&str, &str)>,
) -> Result<AdmittedSafeTensors> {
    let present = |name| match directory.join(name).symlink_metadata() {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| {
            format!(
                "inspect {name} in {}; check checkpoint directory access",
                directory.display()
            )
        }),
    };
    // A malformed default layout must never silently select a variant.
    let (single_name, index_name) = match fallback {
        Some(names) if !present(SINGLE)? && !present(INDEX)? => names,
        _ => (SINGLE, INDEX),
    };
    let single = present(single_name)?;
    let indexed = present(index_name)?;
    ensure!(
        single != indexed,
        "checkpoint {} must contain exactly one of {single_name} or {index_name}; select a single complete SafeTensors layout",
        directory.display()
    );
    let index = if indexed {
        Some(
            serde_json::from_slice::<ShardIndex>(&read_checkpoint_metadata(
                directory,
                index_name,
                64 * 1024 * 1024,
            )?)
            .with_context(|| {
                format!(
                    "read {index_name} in {}; supply a unique, complete weight_map",
                    directory.display()
                )
            })?,
        )
    } else {
        None
    };
    let layout = match &index {
        Some(index) => SafeTensorsLayout::Indexed(&index.weight_map),
        None => SafeTensorsLayout::Single(single_name),
    };
    AdmittedSafeTensors::open(directory, layout, 1024, admission).with_context(|| {
        format!(
            "admit SafeTensors in {}; restore the original files and shard index",
            directory.display()
        )
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShardIndex {
    #[serde(rename = "metadata")]
    _metadata: Option<IgnoredAny>,
    #[serde(deserialize_with = "nxrt_loader::deserialize_safetensors_weight_map")]
    weight_map: BTreeMap<String, String>,
}

impl ShardIndex {
    fn open_selected<'a>(
        mut self,
        directory: &Path,
        required: impl IntoIterator<Item = &'a str>,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<AdmittedSafeTensors> {
        let members = required
            .into_iter()
            .map(|key| {
                self.weight_map.get(key).cloned().with_context(|| {
                    format!("SafeTensors index lacks required tensor {key:?}; restore the original index")
                })
            })
            .collect::<Result<BTreeSet<_>>>()?;
        // Preserve all declarations in each selected shard for complete header validation.
        self.weight_map.retain(|_, member| members.contains(member));
        Ok(AdmittedSafeTensors::open(
            directory,
            SafeTensorsLayout::Indexed(&self.weight_map),
            1024,
            admission,
        )?)
    }
}

struct Roles<'a> {
    source: BTreeMap<&'a str, &'a KeyedTensorMetadata>,
    bindings: BTreeMap<String, TensorBinding>,
    dtype: DataType,
    namespace: &'a str,
}

impl<'a> Roles<'a> {
    fn new(
        set: &'a AdmittedSafeTensors,
        embedding: &str,
        declared_dtype: Option<DataType>,
    ) -> Result<Self> {
        Self::in_namespace(set, "", embedding, declared_dtype)
    }

    fn in_namespace(
        set: &'a AdmittedSafeTensors,
        namespace: &'a str,
        embedding: &str,
        declared_dtype: Option<DataType>,
    ) -> Result<Self> {
        let source = set
            .tensors()
            .filter_map(|(key, meta)| key.strip_prefix(namespace).map(|role| (role, meta)))
            .collect::<BTreeMap<_, _>>();
        let dtype = source
            .get(embedding)
            .with_context(|| {
                format!(
                    "missing checkpoint tensor {namespace}{embedding}; restore the original tensor"
                )
            })?
            .dtype;
        ensure!(
            matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            ) && declared_dtype.is_none_or(|declared| declared == dtype)
                && (dtype != DataType::Float32 || declared_dtype == Some(dtype)),
            "{embedding} storage {dtype:?} disagrees with or is unsupported by config dtype {declared_dtype:?}; supply original homogeneous float16, bfloat16 or explicitly declared float32 SafeTensors"
        );
        Ok(Self {
            source,
            bindings: BTreeMap::new(),
            dtype,
            namespace,
        })
    }
}

impl Roles<'_> {
    fn take_parameter(&mut self, key: &str, shape: &[usize]) -> Result<Parameter> {
        let name = self.take(key, shape)?;
        let binding = self.bindings.remove(&name).with_context(|| {
            format!("parameter {name:?} lost its source binding; check the original role layout")
        })?;
        Ok(Parameter::new(binding))
    }

    fn omit_position_ids(
        &mut self,
        source: &AdmittedSafeTensors,
        name: &str,
        positions: usize,
    ) -> Result<()> {
        if let Some(tensor) = self.source.remove(name) {
            let name = format!("{}{name}", self.namespace);
            ensure!(
                tensor.dtype == DataType::Int64 && tensor.shape == [1, positions],
                "legacy position buffer {name:?} must have original Int64 shape [1, {positions}]; restore the checkpoint's canonical buffer"
            );
            let bytes = source.tensor_bytes(&name).with_context(|| {
                format!("missing mapped bytes for {name:?}; restore the checkpoint's original position buffer")
            })?;
            ensure!(
                bytes
                    .chunks_exact(8)
                    .enumerate()
                    .all(|(i, value)| value == (i as i64).to_le_bytes()),
                "legacy position buffer {name:?} is not the canonical sequence; restore the original positions"
            );
        }
        Ok(())
    }

    fn omit(&mut self, key: &str, shape: &[usize]) -> Result<()> {
        if self.source.contains_key(key) {
            let name = self.take(key, shape)?;
            self.bindings.remove(&name);
        }
        Ok(())
    }

    fn take(&mut self, key: &str, shape: &[usize]) -> Result<String> {
        let name = format!("{}{key}", self.namespace);
        let Some(tensor) = self.source.remove(key) else {
            anyhow::bail!(
                "missing checkpoint tensor {name:?}; restore the original parameter with shape {shape:?}"
            );
        };
        ensure!(
            tensor.shape == shape && tensor.dtype == self.dtype,
            "checkpoint tensor {name:?} has {:?} {:?}, expected {:?} {shape:?} in original Transformers storage order; restore the matching checkpoint and config (no transposing or retyping)",
            tensor.dtype,
            tensor.shape,
            self.dtype
        );
        self.bindings.insert(
            name.clone(),
            TensorBinding {
                name: name.clone(),
                storage_dtype: self.dtype,
                storage_shape: shape.to_vec(),
                logical_shape: shape.to_vec(),
                packed_format: None,
            },
        );
        Ok(name)
    }

    fn norm(&mut self, key: &str, width: usize) -> Result<NormalizationWeights> {
        Ok(NormalizationWeights::Affine {
            scale: self.take(key, &[width])?,
            bias: None,
        })
    }

    fn affine_layer_norm(&mut self, path: &str, width: usize) -> Result<NormalizationWeights> {
        Ok(NormalizationWeights::Affine {
            scale: self.take(&format!("{path}.weight"), &[width])?,
            bias: Some(self.take(&format!("{path}.bias"), &[width])?),
        })
    }

    fn offset_layer_norm(
        &mut self,
        path: &str,
        width: usize,
        offset: f32,
    ) -> Result<NormalizationWeights> {
        Ok(NormalizationWeights::OffsetLayer {
            scale: self.take(&format!("{path}.weight"), &[width])?,
            bias: Some(self.take(&format!("{path}.bias"), &[width])?),
            offset,
        })
    }

    fn offset_rms_norm(
        &mut self,
        key: &str,
        width: usize,
        offset: f32,
    ) -> Result<NormalizationWeights> {
        Ok(NormalizationWeights::OffsetRms {
            scale: self.take(key, &[width])?,
            offset,
        })
    }

    fn rms_with_offset(
        &mut self,
        key: &str,
        width: usize,
        offset: Option<f32>,
    ) -> Result<NormalizationWeights> {
        match offset {
            Some(offset) => self.offset_rms_norm(key, width, offset),
            None => self.norm(key, width),
        }
    }

    fn linear(
        &mut self,
        path: &str,
        output: usize,
        input: usize,
        bias: bool,
    ) -> Result<LinearWeights> {
        Ok(LinearWeights {
            weight: self.take(&format!("{path}.weight"), &[output, input])?,
            bias: bias
                .then(|| self.take(&format!("{path}.bias"), &[output]))
                .transpose()?,
            scale: None,
        })
    }
}

fn definition(
    config: config::Config,
    geometry: config::Geometry,
    declared_dtype: Option<DataType>,
    set: &AdmittedSafeTensors,
) -> Result<DecoderDefinition> {
    definition_in_namespace(config, geometry, declared_dtype, set, "", "model.")
}

fn definition_in_namespace(
    config: config::Config,
    geometry: config::Geometry,
    declared_dtype: Option<DataType>,
    set: &AdmittedSafeTensors,
    namespace: &str,
    trunk: &str,
) -> Result<DecoderDefinition> {
    let embedding_role = format!("{trunk}embed_tokens.weight");
    let roles = Roles::in_namespace(set, namespace, &embedding_role, declared_dtype)?;
    definition_with_roles(config, geometry, set, roles, trunk)
}

fn definition_with_roles(
    config: config::Config,
    geometry: config::Geometry,
    set: &AdmittedSafeTensors,
    mut roles: Roles<'_>,
    trunk: &str,
) -> Result<DecoderDefinition> {
    let embedding_role = format!("{trunk}embed_tokens.weight");
    let hidden = config.hidden_size;
    let vocab = config.vocab_size;
    let intermediate = config.intermediate_size;
    let embedding = roles.take(&embedding_role, &[vocab, hidden])?;
    let output = if geometry.tied_head {
        if roles.source.contains_key(HEAD) {
            let head = roles.take(HEAD, &[vocab, hidden])?;
            ensure!(
                set.tensor_bytes(&head) == set.tensor_bytes(&embedding),
                "tie_word_embeddings=true but explicit {head} differs from {embedding}; restore the tied checkpoint or declare the original untied head"
            );
            roles.bindings.remove(&head);
        }
        LinearWeights {
            weight: embedding.clone(),
            bias: geometry
                .tensor_roles
                .head_bias
                .then(|| roles.take("lm_head.bias", &[vocab]))
                .transpose()?,
            scale: None,
        }
    } else {
        roles
            .linear("lm_head", vocab, hidden, geometry.tensor_roles.head_bias)
            .context("tie_word_embeddings=false requires an independent lm_head.weight")?
    };
    let norm_role = geometry
        .tensor_roles
        .final_norm
        .strip_prefix("model.")
        .context("dense final normalization role is not under the model trunk")?;
    let norm_role = format!("{trunk}{norm_role}");
    let output_norm = match geometry.normalization {
        config::Normalization::PreLayerWithoutAffine => NormalizationWeights::NonAffine,
        config::Normalization::PreOffsetRms(offset) => {
            roles.offset_rms_norm(&format!("{norm_role}.weight"), hidden, offset)?
        }
        config::Normalization::SandwichRms { offset, .. } => {
            roles.rms_with_offset(&format!("{norm_role}.weight"), hidden, offset)?
        }
        config::Normalization::PreAffineLayer(_) => roles.affine_layer_norm(&norm_role, hidden)?,
        config::Normalization::PreOffsetLayer { offset, .. } => {
            roles.offset_layer_norm(&norm_role, hidden, offset)?
        }
        _ => roles.norm(&format!("{norm_role}.weight"), hidden)?,
    };
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let path = |role: &str| format!("{trunk}layers.{i}.{role}");
        let key = |role: &str| format!("{}.weight", path(role));
        let q = geometry.query_width;
        let kv = geometry.kv_width;
        let query_key_norm = match geometry.qk_norm {
            config::QkNorm::None => QueryKeyNorm::None,
            config::QkNorm::PerHead => QueryKeyNorm::PerHeadRms {
                query: roles.take(&key("self_attn.q_norm"), &[geometry.head_dim])?,
                key: roles.take(&key("self_attn.k_norm"), &[geometry.head_dim])?,
                epsilon: geometry.epsilon,
            },
            config::QkNorm::PerHeadOffset(offset) => QueryKeyNorm::PerHeadOffsetRms {
                query: roles.take(&key("self_attn.q_norm"), &[geometry.head_dim])?,
                key: roles.take(&key("self_attn.k_norm"), &[geometry.head_dim])?,
                epsilon: geometry.epsilon,
                offset,
            },
            config::QkNorm::FullProjection => QueryKeyNorm::FullRms {
                query: roles.take(&key("self_attn.q_norm"), &[q])?,
                key: roles.take(&key("self_attn.k_norm"), &[kv])?,
                epsilon: geometry.epsilon,
            },
            config::QkNorm::PerHeadLayer => QueryKeyNorm::PerHeadLayer {
                query: roles.take(
                    &key("self_attn.q_norm"),
                    &[config.num_attention_heads, geometry.head_dim],
                )?,
                key: roles.take(
                    &key("self_attn.k_norm"),
                    &[geometry.kv_heads, geometry.head_dim],
                )?,
                epsilon: geometry.epsilon,
            },
        };
        let (attention_norm, attention_post_norm, ffn_norm, ffn_post_norm) = match geometry
            .normalization
        {
            config::Normalization::PostRms => (
                None,
                Some(roles.norm(&key("post_attention_layernorm"), hidden)?),
                None,
                Some(roles.norm(&key("post_feedforward_layernorm"), hidden)?),
            ),
            config::Normalization::PreRms => (
                Some(roles.norm(&key(geometry.tensor_roles.attention_input_norm), hidden)?),
                None,
                Some(roles.norm(&key(geometry.tensor_roles.ffn_input_norm), hidden)?),
                None,
            ),
            config::Normalization::PreOffsetRms(offset) => (
                Some(roles.offset_rms_norm(
                    &key(geometry.tensor_roles.attention_input_norm),
                    hidden,
                    offset,
                )?),
                None,
                Some(roles.offset_rms_norm(
                    &key(geometry.tensor_roles.ffn_input_norm),
                    hidden,
                    offset,
                )?),
                None,
            ),
            config::Normalization::SandwichRms {
                offset,
                post_attention,
                pre_ffn,
                post_ffn,
            } => (
                Some(roles.rms_with_offset(&key("input_layernorm"), hidden, offset)?),
                Some(roles.rms_with_offset(&key(post_attention), hidden, offset)?),
                Some(roles.rms_with_offset(&key(pre_ffn), hidden, offset)?),
                Some(roles.rms_with_offset(&key(post_ffn), hidden, offset)?),
            ),
            config::Normalization::PreLayerWithoutAffine => (
                Some(NormalizationWeights::NonAffine),
                None,
                Some(NormalizationWeights::NonAffine),
                None,
            ),
            config::Normalization::PreAffineLayer(_) => (
                Some(roles.affine_layer_norm(&path("input_layernorm"), hidden)?),
                None,
                if geometry.parallel_residual {
                    None
                } else {
                    Some(roles.affine_layer_norm(&path("post_attention_layernorm"), hidden)?)
                },
                None,
            ),
            config::Normalization::PreOffsetLayer { offset, .. } => (
                Some(roles.offset_layer_norm(&path("input_layernorm"), hidden, offset)?),
                None,
                Some(roles.offset_layer_norm(&path("post_attention_layernorm"), hidden, offset)?),
                None,
            ),
            config::Normalization::PreScaleLayer(_) => (
                Some(roles.norm(&key("input_layernorm"), hidden)?),
                None,
                if geometry.parallel_residual {
                    None
                } else {
                    Some(roles.norm(&key("post_attention_layernorm"), hidden)?)
                },
                None,
            ),
        };
        let experts = geometry.layer_experts[i];
        let feed_forward = if let Some(experts) = experts {
            let (bank, split, score) = match experts.layout {
                config::ExpertLayout::Standard(layout) => {
                    let prefix = layout.prefix();
                    let split = (layout.router() != "mlp.gate"
                        && roles
                            .source
                            .contains_key(path(&format!("{}.weight", layout.router())).as_str()))
                        || layout.roles().iter().any(|role| {
                            roles
                                .source
                                .contains_key(path(&format!("{prefix}.0.{role}.weight")).as_str())
                        });
                    (
                        [
                            "mlp.gate",
                            "mlp.experts.gate_up_proj",
                            "mlp.experts.down_proj",
                        ],
                        split.then_some(layout),
                        RouterScore::Softmax,
                    )
                }
                config::ExpertLayout::GraniteBanks => {
                    let old = [
                        "block_sparse_moe.router.layer",
                        "block_sparse_moe.input_linear.weight",
                        "block_sparse_moe.output_linear.weight",
                    ];
                    let current = [
                        "block_sparse_moe.router",
                        "block_sparse_moe.experts.gate_up_proj",
                        "block_sparse_moe.experts.down_proj",
                    ];
                    let has = |[router, up, down]: [&str; 3]| {
                        [format!("{router}.weight"), up.into(), down.into()]
                            .iter()
                            .any(|name| roles.source.contains_key(path(name).as_str()))
                    };
                    let legacy = has(old);
                    ensure!(
                        !legacy || !has(current),
                        "Granite MoE layer {i} mixes legacy and current bank names; restore one original bank layout"
                    );
                    (
                        if legacy { old } else { current },
                        None,
                        RouterScore::TopKSoftmax,
                    )
                }
            };
            let [router_key, gate_up, down] = bank.map(path);
            let routing = Routing {
                selected: experts.selected,
                normalization: if experts.renormalize {
                    SelectedNormalization::Sum {
                        floor: f32::MIN_POSITIVE,
                    }
                } else {
                    SelectedNormalization::None
                },
                output_scale: 1.,
            };
            let shared = match experts.shared {
                None => None,
                Some(layout) => {
                    use config::SharedExpertLayout::{Concatenated, SigmoidGate};
                    let (width, gate, up, down, scalar_gate) = match layout {
                        Concatenated(width) => {
                            let doubled = width.checked_mul(2).context(
                                "shared_intermediate_size overflows the gate/up projection width; restore the original shared MLP geometry",
                            )?;
                            (
                                width,
                                None,
                                roles.linear(
                                    &path("shared_mlp.input_linear"),
                                    doubled,
                                    hidden,
                                    false,
                                )?,
                                "shared_mlp.output_linear",
                                None,
                            )
                        }
                        SigmoidGate(width) => (
                            width,
                            Some(roles.linear(
                                &path("mlp.shared_expert.gate_proj"),
                                width,
                                hidden,
                                false,
                            )?),
                            roles.linear(
                                &path("mlp.shared_expert.up_proj"),
                                width,
                                hidden,
                                false,
                            )?,
                            "mlp.shared_expert.down_proj",
                            Some(roles.take(&key("mlp.shared_expert_gate"), &[1, hidden])?),
                        ),
                    };
                    Some(DenseSharedWeights {
                        gate,
                        up,
                        down: roles.linear(&path(down), hidden, width, false)?,
                        scalar_gate,
                        activation: Activation::Silu,
                        sum_scale: 1.,
                        swiglu_clamp: None,
                    })
                }
            };
            if let Some(split_layout) = split {
                ensure!(
                    !roles.source.contains_key(gate_up.as_str())
                        && !roles.source.contains_key(down.as_str()),
                    "checkpoint layer {i} mixes grouped and split expert weights; restore one original layout"
                );
                let width = experts.intermediate;
                let expert_prefix = split_layout.prefix();
                let [gate_role, up_role, down_role] = split_layout.roles();
                let weights = (0..experts.count)
                    .map(|expert| {
                        let stem = path(&format!("{expert_prefix}.{expert}"));
                        Ok(SplitExpertWeights {
                            gate: roles
                                .take(&format!("{stem}.{gate_role}.weight"), &[width, hidden])?,
                            up: roles
                                .take(&format!("{stem}.{up_role}.weight"), &[width, hidden])?,
                            down: roles
                                .take(&format!("{stem}.{down_role}.weight"), &[hidden, width])?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                FeedForwardWeights::RoutedSplit {
                    router: roles.linear(
                        &path(split_layout.router()),
                        experts.count,
                        hidden,
                        false,
                    )?,
                    experts: weights,
                    routing,
                    shared: shared.map(Box::new),
                }
            } else {
                let width = experts.intermediate.checked_mul(2).context(
                    "expert intermediate width overflows the gate/up bank width; restore the original expert geometry",
                )?;
                FeedForwardWeights::RoutedCustom(Box::new(RoutedCustomWeights {
                    router: roles.linear(&router_key, experts.count, hidden, false)?,
                    gate: None,
                    gate_bias: None,
                    gate_up_fused: true,
                    up: roles.take(&gate_up, &[experts.count, width, hidden])?,
                    up_bias: None,
                    down: roles.take(&down, &[experts.count, hidden, experts.intermediate])?,
                    down_bias: None,
                    experts: experts.count,
                    routing,
                    score,
                    selection_bias: None,
                    group_routing: None,
                    weight_placement: ExpertWeightPlacement::Output,
                    activation: ExpertActivation::Gated(Activation::Silu),
                    shared,
                    latent_down: None,
                    latent_up: None,
                }))
            }
        } else if matches!(geometry.feed_forward, config::FeedForwardPolicy::XIelu) {
            let up = roles.linear(
                &path("mlp.up_proj"),
                intermediate,
                hidden,
                geometry.mlp_bias,
            )?;
            let down = roles.linear(
                &path("mlp.down_proj"),
                hidden,
                intermediate,
                geometry.mlp_bias,
            )?;
            let mut coefficient = |name, shape| {
                roles
                    .take(&path(name), shape)
                    .map(XIeluScalarSource::Tensor)
            };
            FeedForwardWeights::XIelu {
                up,
                down,
                alpha_p: coefficient("mlp.act_fn.alpha_p", &[1])?,
                alpha_n: coefficient("mlp.act_fn.alpha_n", &[1])?,
                beta: coefficient("mlp.act_fn.beta", &[])?,
                eps: coefficient("mlp.act_fn.eps", &[])?,
            }
        } else if let Some((up, down)) = geometry.feed_forward.plain_roles() {
            FeedForwardWeights::Plain {
                up: roles.linear(&path(up), intermediate, hidden, geometry.mlp_bias)?,
                down: roles.linear(&path(down), hidden, intermediate, geometry.mlp_bias)?,
            }
        } else {
            FeedForwardWeights::Gated {
                gate_up: match geometry.tensor_roles.fused_gate_up {
                    Some(role) => {
                        let rows = intermediate.checked_mul(2).context(
                            "intermediate_size overflows fused gate/up rows; restore the original model geometry",
                        )?;
                        GateUpWeights::Concatenated {
                            projection: roles.linear(
                                &path(role),
                                rows,
                                hidden,
                                geometry.mlp_bias,
                            )?,
                        }
                    }
                    None => GateUpWeights::Separate {
                        gate: roles.linear(
                            &path("mlp.gate_proj"),
                            intermediate,
                            hidden,
                            geometry.mlp_bias,
                        )?,
                        up: roles.linear(
                            &path("mlp.up_proj"),
                            intermediate,
                            hidden,
                            geometry.mlp_bias,
                        )?,
                    },
                },
                down: roles.linear(
                    &path("mlp.down_proj"),
                    hidden,
                    intermediate,
                    geometry.mlp_bias,
                )?,
            }
        };
        layers.push(DenseLayerDefinition {
            residual: if geometry.parallel_residual {
                ResidualKind::ParallelSharedNorm
            } else {
                ResidualKind::Sequential
            },
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: geometry.qkv_clip,
                norm: attention_norm,
                post_norm: attention_post_norm,
                qkv: match geometry.tensor_roles.fused_qkv {
                    Some(role) => {
                        let rows = kv.checked_mul(2).and_then(|kv| q.checked_add(kv)).context(
                            "attention widths overflow fused Q/K/V rows; restore the original head geometry",
                        )?;
                        QkvWeights::Fused {
                            projection: roles.linear(&path(role), rows, hidden, geometry.qkv_bias)?,
                            widths: [q, kv, kv],
                            output_biases: None,
                        }
                    }
                    None => QkvWeights::Separate {
                        query: roles.linear(&path("self_attn.q_proj"), q, hidden, geometry.qkv_bias)?,
                        key: roles.linear(&path("self_attn.k_proj"), kv, hidden, geometry.qkv_bias)?,
                        value: roles.linear(
                            &path("self_attn.v_proj"),
                            kv,
                            hidden,
                            geometry.qkv_bias,
                        )?,
                    },
                },
                output: roles.linear(
                    &path(geometry.tensor_roles.attention_output),
                    hidden,
                    q,
                    geometry.output_bias,
                )?,
                query_key_norm,
                mask: CausalMaskPolicy::AppendOrder {
                    window: geometry.layer_windows[i],
                },
                query_heads: config.num_attention_heads,
                kv_heads: geometry.kv_heads,
                rotary_width: Some(geometry.rotary_width),
                declared_key_width: Some(geometry.head_dim),
                declared_value_width: Some(geometry.head_dim),
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(feed_forward),
                norm: ffn_norm,
                post_norm: ffn_post_norm,
                declared_width: Some(experts.map_or(intermediate, |experts| experts.intermediate)),
            },
        });
    }
    if let Some(key) = roles.source.keys().next() {
        anyhow::bail!(
            "unexpected checkpoint tensor {key:?}; restore the exact declared architecture without extra layers, projection biases, aliases, rotary factors, or quantization tensors"
        );
    }
    let model = DenseDefinition {
        attention_softcap: geometry.scores.attention_cap,
        final_softcap: geometry.scores.final_cap,
        normalization: match geometry.normalization {
            config::Normalization::PreLayerWithoutAffine
            | config::Normalization::PreAffineLayer(_)
            | config::Normalization::PreScaleLayer(_)
            | config::Normalization::PreOffsetLayer { .. } => NormalizationKind::Layer,
            _ => NormalizationKind::Rms,
        },
        embedding_gain: geometry.gains.embedding,
        residual_gain: geometry.gains.residual,
        logits_gain: geometry.gains.logits,
        activation: geometry.feed_forward.activation(),
        hidden,
        max_sequence_length: config.max_position_embeddings,
        declared_input_vocab: Some(vocab),
        epsilon: geometry.epsilon,
        position: PositionEncoding::Rotary {
            base: geometry.rope_theta,
            scale: geometry.rope_scale,
            layout: geometry.rotary_layout,
            factors: geometry.rotary_factors,
            cos_sin_scale: geometry.rotary_cos_sin_scale,
        },
        attention_scale: geometry.scores.scale.or(geometry.gains.attention),
        weights: DenseWeights {
            embedding,
            output_norm,
            output,
        },
        layers,
        tensors: roles.bindings,
    };
    let attention_extensions = geometry
        .layer_windows
        .iter()
        .enumerate()
        .filter_map(|(i, window)| {
            let rotary = if geometry.layers_without_rotary.contains(&i) {
                LayerRotary::None
            } else if let (Some(_), Some((base, scale))) = (window, geometry.local_rope) {
                LayerRotary::Custom {
                    base,
                    scale,
                    use_model_factors: false,
                }
            } else if geometry.qkv_clip_after_qk_norm {
                LayerRotary::Default
            } else {
                return None;
            };
            Some((
                i,
                LayerAttentionExtensions {
                    rotary,
                    qkv_clip_after_qk_norm: geometry.qkv_clip_after_qk_norm,
                    ..LayerAttentionExtensions::default()
                },
            ))
        })
        .collect();
    Ok(DecoderDefinition {
        model,
        attention_extensions,
        model_extensions: DenseModelExtensions {
            round_embedding_gain_to_storage: geometry.gains.round_embedding_gain_to_storage,
            ..Default::default()
        },
    })
}
