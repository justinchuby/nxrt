//! Sequential hybrid decoder with explicit parameter transforms.
//!
//! The usual sequential decoder owns topology, attention, rotary, state
//! binding and export. This constructor specifies how the original, unaltered
//! parameter buffers are interpreted at their consumers.
//! Convolution feedback contains only the `kernel - 1` input samples that
//! can affect the next token, not a source cache's redundant oldest sample.
use super::{Definition, HeadNorm, Mixer, SequentialHybrid};
use crate::Result;

/// Interpret backbone and attention RMS scales as `rms_scale_offset + weight`,
/// and gated-delta decay as the log of the magnitude of the negative rate.
/// The gated-delta output RMS scale remains an ordinary multiplicative scale.
pub fn resolve(
    definition: Definition,
    rms_scale_offset: f32,
    max_layers: usize,
    max_tensors: usize,
    max_rotary_bytes: usize,
) -> Result<SequentialHybrid> {
    let mut model =
        SequentialHybrid::resolve(definition, max_layers, max_tensors, max_rotary_bytes)?;
    model.final_norm = model.final_norm.with_scale_offset(rms_scale_offset)?;
    for layer in &mut model.layers {
        for norm in [
            &mut layer.pre,
            &mut layer.mixer_post,
            &mut layer.post,
            &mut layer.ffn_post,
        ] {
            if let Some(scale) = norm.take() {
                *norm = Some(scale.with_scale_offset(rms_scale_offset)?);
            }
        }
        match layer.mixer.as_mut() {
            Some(Mixer::Mha(attention)) => {
                if let HeadNorm::Rms { query, key } = &mut attention.head_norm {
                    *query = query.clone().with_scale_offset(rms_scale_offset)?;
                    *key = key.clone().with_scale_offset(rms_scale_offset)?;
                }
            }
            Some(Mixer::Delta(delta)) => delta.use_log_decay_parameter(),
            _ => {}
        }
    }
    Ok(model)
}
