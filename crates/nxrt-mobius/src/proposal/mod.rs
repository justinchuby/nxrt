//! Translate proposal graph ports into validated execution contracts.
//! No session, weights or runtime allocations are needed for inspection.
use crate::{MobiusError, Result};
use nxrt_ir::graph_io::TensorInfo;

pub mod eagle3;
pub mod mtp;

#[derive(Debug, Clone)]
pub struct CachePair {
    pub past: String,
    pub present: String,
    pub input: TensorInfo,
    pub seq_axis: usize,
}

fn cache_axis(label: &str, input: &TensorInfo, output: &TensorInfo) -> Result<usize> {
    if input.shape.len() != output.shape.len() || input.dtype != output.dtype {
        return Err(MobiusError::InvalidArgument(format!(
            "{label} cache '{}' {:?}/{:?} and present '{}' {:?}/{:?} do not declare the same tensor rank/type; export matching cache input/output metadata",
            input.name, input.shape, input.dtype, output.name, output.shape, output.dtype
        )));
    }
    for info in [input, output] {
        if info.shape[0] == 0 || info.shape[0] > 1 {
            return Err(MobiusError::InvalidArgument(format!(
                "{label} cache '{}' shape {:?} does not declare the selected single-sequence leading-batch ABI; export batch-first cache metadata for batch_size=1",
                info.name, info.shape
            )));
        }
    }
    let mut axes = input
        .shape
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, dim)| **dim <= 0);
    let first = axes.next();
    let second = axes.next();
    let Some((axis, _)) = first else {
        return Err(MobiusError::InvalidArgument(format!(
            "{label} cache '{}' shape {:?} has no declared variable or initially-empty sequence dimension; export explicit cache sequence metadata and fixed remaining dimensions",
            input.name, input.shape
        )));
    };
    if second.is_some() {
        return Err(MobiusError::InvalidArgument(format!(
            "{label} cache '{}' shape {:?} has ambiguous variable/empty sequence dimensions; export one explicit sequence dimension and fixed remaining cache geometry instead of relying on tensor rank",
            input.name, input.shape
        )));
    }
    for (index, (&past, &present)) in input.shape.iter().zip(&output.shape).enumerate().skip(1) {
        if index != axis && (past <= 0 || (present >= 0 && present != past)) {
            return Err(MobiusError::InvalidArgument(format!(
                "{label} cache '{}' dimension {index} ({past}) differs from present '{}' ({present}); export matching fixed non-sequence cache geometry",
                input.name, output.name
            )));
        }
    }
    Ok(axis)
}

fn matches_name(name: &str, target: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == target || lower.ends_with(&format!(".{target}"))
}

fn is_present_output(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("present") && (lower.contains("key") || lower.contains("value"))
}

fn kv_suffix(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    for prefix in [
        "past_key_values.",
        "present_key_values.",
        "past.",
        "present.",
    ] {
        if let Some(suffix) = lower.strip_prefix(prefix) {
            return Some(suffix.to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, graph_io::GraphIo};

    #[derive(Default)]
    struct Ports {
        inputs: Vec<TensorInfo>,
        outputs: Vec<TensorInfo>,
        input_names: Vec<String>,
        output_names: Vec<String>,
    }
    impl GraphIo for Ports {
        fn inputs(&self) -> &[TensorInfo] {
            &self.inputs
        }
        fn outputs(&self) -> &[TensorInfo] {
            &self.outputs
        }
        fn input_names(&self) -> &[String] {
            &self.input_names
        }
        fn output_names(&self) -> &[String] {
            &self.output_names
        }
    }
    fn ports(inputs: &[(&str, &[i64])], outputs: &[(&str, &[i64])]) -> Ports {
        let list = |v: &[(&str, &[i64])]| {
            v.iter()
                .map(|(name, shape)| TensorInfo {
                    name: name.to_string(),
                    dtype: DataType::Float32,
                    shape: shape.to_vec(),
                })
                .collect::<Vec<_>>()
        };
        let inputs = list(inputs);
        let outputs = list(outputs);
        Ports {
            input_names: inputs.iter().map(|p| p.name.clone()).collect(),
            output_names: outputs.iter().map(|p| p.name.clone()).collect(),
            inputs,
            outputs,
        }
    }

    #[test]
    fn mtp_binds_custom_ports_without_stealing_explicit_state() {
        let graph = ports(
            &[
                ("token", &[1, 1, 8]),
                ("context", &[1, 1, 8]),
                ("past_key_values.0.key", &[1, 2, -1, 4]),
            ],
            &[("next", &[1, 1, 8]), ("present.0.key", &[1, 2, -1, 4])],
        );
        let resolve = |bindings: &[(String, String)]| {
            mtp::detect_mtp_head(&graph, "token", "context", "next", None, bindings)
                .unwrap()
                .unwrap()
        };
        let (signature, cache, io) = resolve(&[]);
        assert_eq!(signature.hidden_size, 8);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache[0].seq_axis, 2);
        assert_eq!(io.hidden_output, "next");
        assert!(
            resolve(&[("past_key_values.0.key".into(), "present.0.key".into())])
                .1
                .is_empty()
        );
        assert!(eagle3::detect_eagle3_head(&graph).unwrap().is_none());
    }

    #[test]
    fn eagle3_resolves_declared_widths_and_rejects_ambiguous_cache() {
        let mut graph = ports(
            &[
                ("inputs_embeds", &[1, 1, 8]),
                ("fused_hidden", &[1, 1, 24]),
                ("recycled_hidden", &[1, 1, 8]),
                ("past.0.key", &[1, 2, -1, 4]),
            ],
            &[
                ("draft_logits", &[1, 1, 32]),
                ("next_hidden", &[1, 1, 8]),
                ("present.0.key", &[1, 2, -1, 4]),
            ],
        );
        let (sig, cache, _) = eagle3::detect_eagle3_head(&graph).unwrap().unwrap();
        assert_eq!(
            (sig.hidden_size, sig.fused_hidden_size, sig.draft_vocab_size),
            (8, 24, 32)
        );
        assert_eq!(cache[0].seq_axis, 2);
        graph.inputs[3].shape[1] = -1;
        let Err(error) = eagle3::detect_eagle3_head(&graph) else {
            panic!("accepted ambiguous axes")
        };
        assert!(error.to_string().contains("ambiguous"));
    }
}
