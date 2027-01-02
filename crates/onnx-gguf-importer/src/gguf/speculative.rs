//! Resolve speculative model companions from caller-admitted files.
//! Resource admission, device selection and live cache state stay in Engine.
use super::{
    AdmittedGgufGroup, BuildOptions, BuiltModel, GgufIndex, GgufMetadataValue as Meta, MobiusError,
    Result,
};

pub use crate::models::hybrid::HiddenTapSource;

/// The draft declares its training feature. Layer IDs alone cannot distinguish
/// equal-width residuals and learned mixtures from the same block.
pub fn dflash_tap_source(index: &GgufIndex<'_>) -> Result<HiddenTapSource> {
    match index.metadata.get("dflash.tap_reduce") {
        None | Some(Meta::String("hc_mean")) => Ok(HiddenTapSource::LayerInput),
        Some(Meta::String("hc_mix")) => Ok(HiddenTapSource::AttentionInput),
        _ => Err(MobiusError::InvalidArgument(
            "dflash.tap_reduce must be a string, hc_mean or hc_mix".into(),
        )),
    }
}

/// Shared tap layout for hybrid trunks with the default sidecar contract.
pub const DEFAULT_TAPS: &[usize] = &[20, 24, 28, 32, 36];

/// Export the complete default layout or none of it. A prefix of the
/// default slots would have a different encoder ABI.
pub fn default_taps(layers: usize) -> Vec<usize> {
    if DEFAULT_TAPS.iter().all(|&layer| layer < layers) {
        DEFAULT_TAPS.to_vec()
    } else {
        Vec::new()
    }
}

/// Union the available tap hints. Optional discovery can precede loading a
/// sidecar. Its required layers are checked against the final layout at bind.
pub fn extend_taps(taps: &mut Vec<usize>, layers: usize, index: &GgufIndex<'_>) {
    for key in [
        "dflash.target_layers",
        "eagle3.target_layers",
        "eagle3.extract_layers",
    ] {
        if let Some(Meta::Array(arr)) = index.metadata.get(key) {
            for item in arr.iter().flatten() {
                let layer = match item {
                    Meta::Uint32(v) => usize::try_from(v).ok(),
                    Meta::Uint64(v) => usize::try_from(v).ok(),
                    Meta::Int32(v) => usize::try_from(v).ok(),
                    Meta::Int64(v) => usize::try_from(v).ok(),
                    _ => None,
                };
                if let Some(layer) = layer
                    && layer < layers
                    && !taps.contains(&layer)
                {
                    taps.push(layer);
                }
            }
        }
    }
}

fn nemo(index: &GgufIndex<'_>) -> bool {
    matches!(
        index.metadata.get("general.architecture"),
        Some(Meta::String("nemochonk"))
    )
}

/// A companion must be checked in either direction, including a mismatched
/// draft supplied to a target that requires explicit pairing.
pub fn requires_mtp_pair(draft: &GgufIndex<'_>, target: Option<&GgufIndex<'_>>) -> bool {
    nemo(draft) || target.is_some_and(nemo)
}

/// Return both the graph and the proven width consumed by the recurrent runner.
pub fn build_mtp_sidecar(
    group: &AdmittedGgufGroup<'_>,
    target: Option<&AdmittedGgufGroup<'_>>,
    options: BuildOptions,
    prefer_fixed_kv: bool,
) -> Result<(BuiltModel, usize)> {
    let draft = &group.index().index;
    let model = if requires_mtp_pair(draft, target.map(|t| &t.index().index)) {
        let target = target.ok_or_else(|| {
            MobiusError::InvalidArgument(
                "NemoChonk MTP requires a complete target GGUF group".into(),
            )
        })?;
        super::validate_nemochonk_mtp_pair(&target.index().index, draft)?;
        super::build_nemochonk_mtp_sidecar(group, options, Some("logits_indices"))?
    } else {
        super::build_qwen4_mtp_sidecar(
            group,
            options,
            Some("logits_indices"),
            prefer_fixed_kv,
            prefer_fixed_kv,
        )?
    };
    let width = model
        .graph
        .inputs()
        .iter()
        .find_map(|&vid| {
            let v = model.graph.value(vid);
            (v.name.as_deref() == Some("hidden_states"))
                .then(|| v.shape().get(2).and_then(|d| d.as_static()))
                .flatten()
        })
        .filter(|&w| w > 0)
        .ok_or_else(|| {
            MobiusError::InvalidArgument(
                "MTP sidecar graph missing static hidden_states width".into(),
            )
        })?;
    Ok((model, width))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn draft_features_are_explicit_and_typed() {
        let mut index = GgufIndex {
            tensors: Default::default(),
            metadata: Default::default(),
        };
        assert_eq!(
            dflash_tap_source(&index).unwrap(),
            HiddenTapSource::LayerInput
        );
        for (value, source) in [
            ("hc_mix", HiddenTapSource::AttentionInput),
            ("hc_mean", HiddenTapSource::LayerInput),
        ] {
            index
                .metadata
                .insert("dflash.tap_reduce", Meta::String(value));
            assert_eq!(dflash_tap_source(&index).unwrap(), source);
        }
        for bad in [Meta::String("other"), Meta::Int32(1)] {
            index.metadata.insert("dflash.tap_reduce", bad);
            assert!(dflash_tap_source(&index).is_err());
        }
    }

    #[test]
    fn default_taps_are_all_or_nothing() {
        assert!(default_taps(36).is_empty());
        assert_eq!(default_taps(37), [20, 24, 28, 32, 36]);
    }

    #[test]
    fn mtp_pair_checks_both_headers() {
        let index = |arch| GgufIndex {
            tensors: Default::default(),
            metadata: [("general.architecture", Meta::String(arch))].into(),
        };
        let a = index("nemochonk");
        let b = index("qwen4");
        assert!(requires_mtp_pair(&a, None));
        assert!(requires_mtp_pair(&b, Some(&a)));
        assert!(!requires_mtp_pair(&b, Some(&b)));
    }
}
