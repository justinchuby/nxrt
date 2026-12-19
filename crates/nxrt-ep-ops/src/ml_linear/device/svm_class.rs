use nxrt_ep_api::Result;
use nxrt_ir::svm_classifier::{Attributes, OP};

use super::{SCORE_WORKSPACE_BYTES, invalid, reserve};
use crate::score_transform::{
    SVM_COUPLING_MIN_ITERATIONS, SVM_COUPLING_TOLERANCE, SVM_MIN_PAIR_PROBABILITY,
};

#[derive(Clone, Copy)]
#[repr(u32)]
pub(super) enum ClassifierPolicy {
    Argmax = 0,
    DirectNonnegative = 1,
    DirectMixed = 2,
    PairwiseCalibrated = 3,
}

pub(super) fn policy(attrs: &Attributes<'_>) -> ClassifierPolicy {
    if attrs.supports > 0 && attrs.probability.is_some() {
        ClassifierPolicy::PairwiseCalibrated
    } else if attrs.supports != 0 || attrs.classes() != 2 || attrs.probability.is_some() {
        ClassifierPolicy::Argmax
    } else if attrs.coefficients.iter().all(|&weight| weight >= 0.0) {
        ClassifierPolicy::DirectNonnegative
    } else {
        ClassifierPolicy::DirectMixed
    }
}

pub(super) fn shared_bytes(attrs: &Attributes<'_>) -> Result<u32> {
    let classes = attrs.classes();
    let pairs = attrs.rho.len();
    // Double margins, Float32 responses, integer votes, and optional Q/p/Qp.
    let compute_words = pairs
        .max(classes)
        .checked_mul(2)
        .and_then(|words| words.checked_add(attrs.supports))
        .and_then(|words| words.checked_add(classes));
    let words = if attrs.probability.is_some() {
        compute_words
            .and_then(|words| words.checked_add(classes.checked_mul(classes.checked_add(2)?)?))
    } else {
        compute_words
    };
    words.and_then(|words| words.checked_mul(size_of::<u32>()))
        .filter(|&bytes| bytes <= SCORE_WORKSPACE_BYTES)
        .map(|bytes| bytes as u32)
        .ok_or_else(|| invalid(OP, format_args!(
            "{classes} classes and {} support vectors exceed the {SCORE_WORKSPACE_BYTES}-byte device workspace; use fewer classes or supports, or select a compatible provider",
            attrs.supports
        )))
}

pub(super) fn parameters(attrs: &Attributes<'_>) -> Result<Vec<u8>> {
    let classes = attrs.classes();
    let words = if attrs.supports == 0 {
        attrs.coefficients.len().checked_add(classes)
    } else {
        attrs
            .coefficients
            .len()
            .checked_add(attrs.rho.len())
            .and_then(|words| words.checked_add(attrs.support_vectors.len()))
            .and_then(|words| words.checked_add(classes))
            .and_then(|words| words.checked_add(4))
            .and_then(|words| match attrs.probability {
                Some(calibration) => words
                    .checked_add(calibration.a.len())
                    .and_then(|n| n.checked_add(calibration.b.len()))
                    .and_then(|n| n.checked_add(3)),
                None => Some(words),
            })
    };
    let bytes = words
        .and_then(|words| words.checked_mul(size_of::<u32>()))
        .ok_or_else(|| {
            invalid(
                OP,
                "support-vector parameter table overflows; reduce classes or support vectors",
            )
        })?;
    let mut table = Vec::new();
    reserve(&mut table, bytes, OP)?;
    table.extend(attrs.coefficients.iter().flat_map(|x| x.to_le_bytes()));
    if attrs.supports == 0 {
        table.extend(std::iter::repeat_n(attrs.rho[0].to_le_bytes(), classes).flatten());
        return Ok(table);
    }
    // Pairwise coefficients, margin biases, support vectors, class prefix offsets, kernel parameters.
    table.extend(
        attrs
            .rho
            .iter()
            .chain(attrs.support_vectors)
            .flat_map(|x| x.to_le_bytes()),
    );
    let mut end = 0u32;
    table.extend_from_slice(&end.to_le_bytes());
    for &count in attrs.vectors_per_class {
        end = u32::try_from(count)
            .ok()
            .and_then(|count| end.checked_add(count))
            .ok_or_else(|| {
                invalid(
                    OP,
                    "support-vector class offsets exceed the device index range",
                )
            })?;
        table.extend_from_slice(&end.to_le_bytes());
    }
    table.extend(attrs.parameters.iter().flat_map(|x| x.to_le_bytes()));
    if let Some(calibration) = attrs.probability {
        table.extend(
            calibration
                .a
                .iter()
                .chain(calibration.b)
                .flat_map(|x| x.to_le_bytes()),
        );
        table.extend(
            [
                SVM_MIN_PAIR_PROBABILITY,
                SVM_COUPLING_TOLERANCE / classes as f32,
                SVM_COUPLING_MIN_ITERATIONS.max(classes) as f32,
            ]
            .into_iter()
            .flat_map(f32::to_le_bytes),
        );
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, Node, NodeId, ValueId, svm_classifier};

    fn binary_model(supports: usize) -> Node {
        let mut node = Node::new(
            NodeId(0),
            OP,
            vec![Some(ValueId(0))],
            vec![ValueId(1), ValueId(2)],
        );
        node.set_domain("ai.onnx.ml");
        for (name, value) in [
            ("classlabels_ints", Attribute::Ints(vec![0, 1])),
            ("coefficients", Attribute::Floats(vec![1.0; supports])),
            ("rho", Attribute::Floats(vec![2.0])),
            (
                "vectors_per_class",
                Attribute::Ints(vec![1, supports as i64 - 1]),
            ),
            ("support_vectors", Attribute::Floats(vec![3.0; supports])),
        ] {
            node.attributes.insert(name.into(), value);
        }
        node
    }

    #[test]
    fn binary_workspace_bound_counts_responses_votes_and_both_scores() {
        let at_limit = binary_model(4090);
        assert_eq!(
            shared_bytes(&svm_classifier::Attributes::parse(&at_limit).unwrap()).unwrap(),
            SCORE_WORKSPACE_BYTES as u32,
        );
        let oversize = binary_model(4091);
        let error =
            shared_bytes(&svm_classifier::Attributes::parse(&oversize).unwrap()).unwrap_err();
        assert!(error.to_string().contains("device workspace"), "{error}");
    }

    #[test]
    fn parameter_table_encodes_class_prefix_as_unsigned_words() {
        let node = binary_model(2);
        let attrs = svm_classifier::Attributes::parse(&node).unwrap();
        let table = parameters(&attrs).unwrap();
        let words = table
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(
            words,
            [
                1.0f32.to_bits(),
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                3.0f32.to_bits(),
                0,
                1,
                2,
                0,
                0,
                0,
            ]
        );
    }
}
