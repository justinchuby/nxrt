use super::{Admission, SourceTensor, Weights, gelu_exact, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_mistral_large4_projector_checkpoint, import_mistral3_projector_checkpoint,
};
use serde_json::json;
use std::{fs, sync::Arc};

const NORM: &str = "pre_mm_projector_norm.weight";
const MERGE: &str = "patch_merger.merging_layer.weight";
const IN: &str = "vision_language_adapter.w_in.weight";
const OUT: &str = "vision_language_adapter.w_out.weight";
const FOREIGN: &str = "layers.0.attention.wq.weight";

#[test]
fn mistral_large4_projector_preserves_unfold_order_and_opens_only_required_shards() {
    for (released, mistral3) in [(false, false), (true, false), (false, true)] {
        let root = tempfile::tempdir().unwrap();
        let dtype = if released {
            DataType::BFloat16
        } else {
            DataType::Float32
        };
        let narrow = |v| {
            if released {
                bf16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let mut config = json!({
            "model_type":if mistral3 {"mistral3"} else {"mistral_large4"},
            "architectures":[if mistral3 {"Mistral3ForConditionalGeneration"} else {"MistralLarge4ForConditionalGeneration"}],
            "dtype":if released { "bfloat16" } else { "float32" },
            "vision_config":{"hidden_size":2,"patch_size":2},
            "text_config":{"hidden_size":3}, "spatial_merge_size":2, "vision_feature_layer":-1
        });
        let mut weights = Weights::new();
        for (i, (name, shape)) in [
            (NORM, vec![2]),
            (MERGE, vec![2, 8]),
            (IN, vec![3, 2]),
            (OUT, vec![3, 3]),
            (FOREIGN, vec![1]),
        ]
        .into_iter()
        .enumerate()
        {
            let values = (0..shape.iter().product())
                .map(|j| {
                    narrow(
                        (0.39 * (j * 11 + i * 3 + 1) as f32).sin() * 0.6
                            + if i == 0 { 1. } else { 0. },
                    )
                })
                .collect();
            weights.insert(name.to_owned(), SourceTensor { shape, values });
        }
        let merge_key = if released {
            config["transformers_weights"] = json!("consolidated.safetensors.index.json");
            let member = "consolidated-00053-of-00054.safetensors";
            let mut index = serde_json::Map::new();
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (key, tensor) in &weights {
                let start = data.len();
                data.extend(
                    tensor
                        .values
                        .iter()
                        .flat_map(|&v| bf16::from_f32(v).to_le_bytes()),
                );
                header.insert(
                    key.clone(),
                    json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,data.len()]}),
                );
                index.insert(key.clone(), json!(member));
            }
            index.insert(
                "unrelated.missing.weight".into(),
                json!("not-needed.safetensors"),
            );
            let mut header = serde_json::to_vec(&header).unwrap();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header);
            file.extend(data);
            fs::write(root.path().join(member), file).unwrap();
            fs::write(
                root.path().join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            fs::write(
                root.path().join("consolidated.safetensors.index.json"),
                serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
            )
            .unwrap();
            MERGE.to_owned()
        } else {
            let prefix = if mistral3 {
                "multi_modal_projector."
            } else {
                "model.multi_modal_projector."
            };
            let role = |name: &str| match name {
                NORM => format!("{prefix}norm.weight"),
                IN => format!("{prefix}linear_1.weight"),
                OUT => format!("{prefix}linear_2.weight"),
                FOREIGN => name.to_owned(),
                _ => format!("{prefix}{name}"),
            };
            write_mapped_checkpoint(root.path(), &weights, &config, |name| Some(role(name)), &[]);
            if mistral3 {
                let member = "model-00003-of-00003.safetensors";
                fs::rename(
                    root.path().join("model.safetensors"),
                    root.path().join(member),
                )
                .unwrap();
                let mut map: serde_json::Map<_, _> = weights
                    .keys()
                    .map(|key| (role(key), json!(member)))
                    .collect();
                map.insert(
                    "unrelated.missing.weight".into(),
                    json!("not-needed.safetensors"),
                );
                fs::write(
                    root.path().join("model.safetensors.index.json"),
                    serde_json::to_vec(&json!({"weight_map":map})).unwrap(),
                )
                .unwrap();
            }
            format!("{prefix}{MERGE}")
        };
        let (graph, mapped, layout, source_dtype, layer) = if mistral3 {
            let m = import_mistral3_projector_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("Mistral3: {e:#}"));
            (
                m.graph,
                m.weights,
                m.layout,
                m.dtype,
                m.vision_feature_layer,
            )
        } else {
            let m = import_mistral_large4_projector_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("Mistral Large 4 released={released}: {e:#}"));
            (
                m.graph,
                m.weights,
                m.layout,
                m.dtype,
                m.vision_feature_layer,
            )
        };
        assert_eq!(layer, -1);
        assert_eq!(source_dtype, dtype);
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(mapped.named_initializer(FOREIGN).is_none());
        let bound = mapped.named_initializer(&merge_key).unwrap();
        assert_eq!(
            mapped.external_mmap_provenance(bound.weight()).unwrap().2,
            16 * if released { 2 } else { 4 }
        );
        let sizes = [(7, 9), (4, 4)];
        let plan = layout.patch_indices(&sizes, 16, 12).unwrap();
        let windows = [[0, 1, 4, 5], [2, 3, 6, 7], [12, 13, 14, 15]];
        assert_eq!((plan.rows, plan.columns), (3, 4));
        assert_eq!(plan.values, windows.concat());
        assert!(layout.patch_indices(&sizes, 15, 12).is_err());
        assert!(layout.patch_indices(&sizes, 16, 11).is_err());

        let input: Vec<_> = (0..32)
            .map(|i| narrow((i as f32 * 0.61 + 0.1).cos()))
            .collect();
        let normalized: Vec<_> = input
            .chunks_exact(2)
            .map(|x| {
                let rms = ((x[0] * x[0] + x[1] * x[1]) * 0.5 + 1e-5).sqrt().recip();
                [
                    narrow(narrow(x[0] * rms) * weights[NORM].values[0]),
                    narrow(narrow(x[1] * rms) * weights[NORM].values[1]),
                ]
            })
            .collect();
        let linear = |name: &str, x: &[f32]| {
            weights[name]
                .values
                .chunks_exact(x.len())
                .map(|row| narrow(row.iter().zip(x).map(|(a, b)| a * b).sum()))
                .collect::<Vec<_>>()
        };
        let expected: Vec<_> = windows
            .iter()
            .flat_map(|window| {
                let normalized = &normalized;
                let x: Vec<_> = (0..2)
                    .flat_map(|c| window.iter().map(move |&row| normalized[row as usize][c]))
                    .collect();
                let x = linear(MERGE, &x);
                let x: Vec<_> = linear(IN, &x)
                    .into_iter()
                    .map(|v| narrow(gelu_exact(v)))
                    .collect();
                linear(OUT, &x)
            })
            .collect();
        let x = if released {
            let bytes: Vec<_> = input
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::from_raw(dtype, vec![16, 2], &bytes).unwrap()
        } else {
            Tensor::from_f32(&[16, 2], &input).unwrap()
        };
        let indices = Tensor::from_i64(&[plan.rows, plan.columns], &plan.values).unwrap();
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), mapped.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session
                .run(&[("image_features", &x), ("patch_indices", &indices)])
                .unwrap();
            assert_eq!(session.outputs()[0].name, "projected_features");
            assert_eq!(out[0].shape, [3, 3]);
            assert_eq!(out[0].dtype, dtype);
            let actual = if released {
                out[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect()
            } else {
                out[0].to_vec_f32()
            };
            assert_eq!(actual.len(), expected.len());
            for (actual, &expected) in actual.into_iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= if released { 0.008 } else { 4e-5 },
                    "{dtype:?} {optimization}: got {actual}, expected {expected}"
                );
            }
        }
    }
}
