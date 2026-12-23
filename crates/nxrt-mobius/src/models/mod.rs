//! Shared model topologies selected by explicit input frontends.
pub mod audio_codec;
pub mod audio_mmproj;
pub mod causal_audio;
mod causal_stack;
pub mod clip;
pub mod conv_norm;
pub mod convnext;
pub mod decision;
pub mod dense;
pub mod depthformer;
pub mod dflash2;
pub mod dsa_mhc;
pub mod eagle3;
pub mod embedding;
pub mod encoder;
mod fixed_attention;
pub mod hybrid;
pub mod mobilenet;
pub mod poolformer;
pub mod resnet;
pub mod spatial_conv;

pub mod decoder;
pub mod hybrid_causal;
pub mod hybrid_mtp;

pub mod gemma4;
pub mod lfm3;
pub mod nemochonk;
mod proposal_facts;
pub mod rwkv;
pub mod sequential_hybrid;
pub mod wavtokenizer;
