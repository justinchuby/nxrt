use nxrt_ir::DataType;
use nxrt_loader::KeyedWeightFile;
use nxrt_mobius::{
    component::TensorBinding,
    models::embedding::{self, SequenceAssembly},
};
use nxrt_session::{InferenceSession, Tensor};
use std::collections::BTreeMap;

#[test]
fn structured_span_native_inserts_only_prefill_and_decodes_through_zero_feature_axis() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("table.safetensors");
    let mut header =
        br#"{"original":{"dtype":"F32","shape":[4,2],"data_offsets":[0,32]}}"#.to_vec();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend((0..8).flat_map(|n| (n as f32).to_le_bytes()));
    std::fs::write(&path, bytes).unwrap();
    let table = TensorBinding {
        name: "raw.table".into(),
        storage_dtype: DataType::Float32,
        storage_shape: vec![4, 2],
        logical_shape: vec![4, 2],
        packed_format: None,
    };
    for assembly in [
        SequenceAssembly::InsertFeatures { rows: 2 },
        SequenceAssembly::InsertDynamicFeatures,
        SequenceAssembly::InsertTwoDynamicFeatures,
    ] {
        let dual = matches!(assembly, SequenceAssembly::InsertTwoDynamicFeatures);
        let module = embedding::EmbeddingAssembler::new(
            nxrt_mobius::builder::Parameter::new(table.clone()),
            assembly,
        )
        .unwrap();
        let artifact = embedding::EmbeddingTask
            .build(
                &module,
                nxrt_mobius::builder::Limits {
                    max_nodes: 64,
                    max_inline_bytes: 1024,
                },
            )
            .unwrap();
        let info = artifact.graph_info().unwrap();
        for name in ["position_offset", "iteration", "insert_at"] {
            assert_eq!(
                info.inputs
                    .iter()
                    .find(|port| port.name == name)
                    .unwrap()
                    .dimensions,
                vec![Some(1)],
                "task scalar {name} must match the workflow's shared [1] ABI"
            );
        }
        assert_eq!(
            info.outputs
                .iter()
                .find(|port| port.name == "next_position")
                .unwrap()
                .dimensions,
            vec![Some(1)]
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                crate::quality::checked(artifact.into_parts().0),
                vec![KeyedWeightFile::safetensors(&path).rename("original", "raw.table")],
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let features = Tensor::from_f32(&[2, 2], &[101., 102., 201., 202.]).unwrap();
        for (tokens, insert, iteration, offset, expected) in [
            (vec![], 0, 0, 0, vec![101., 102., 201., 202.]),
            (
                vec![0, 2, 3],
                1,
                0,
                0,
                vec![0., 1., 101., 102., 201., 202., 4., 5., 6., 7.],
            ),
            (vec![1], 1, 1, 5, vec![2., 3.]),
            (vec![2], 1, 2, 6, vec![4., 5.]),
            (vec![0], 0, 0, 0, vec![101., 102., 201., 202., 0., 1.]),
            (vec![0], 1, 0, 0, vec![0., 1., 101., 102., 201., 202.]),
        ] {
            let mut expected = expected;
            // Equal original offsets put the secondary span after the
            // primary one, including with an empty text prefix.
            if dual && iteration == 0 {
                let index = (insert as usize + 2) * 2;
                expected.splice(index..index, [301., 302.]);
            }
            let secondary = Tensor::from_f32(&[1, 2], &[301., 302.]).unwrap();
            let ids = Tensor::from_i64(&[1, tokens.len()], &tokens).unwrap();
            let insertion = Tensor::from_i64(&[1], &[insert]).unwrap();
            let iteration = Tensor::from_i64(&[1], &[iteration]).unwrap();
            let offset_tensor = Tensor::from_i64(&[1], &[offset]).unwrap();
            let names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let mut feeds = vec![
                ("token_ids", &ids),
                ("insert_at", &insertion),
                ("iteration", &iteration),
                ("position_offset", &offset_tensor),
                ("features", &features),
            ];
            if dual {
                feeds.extend([
                    ("secondary_features", &secondary),
                    ("secondary_insert_at", &insertion),
                ]);
            }
            let outputs = names
                .into_iter()
                .zip(session.run(&feeds).unwrap())
                .collect::<BTreeMap<_, _>>();
            assert_eq!(outputs["inputs_embeds"].to_vec_f32(), expected);
            let count = expected.len() / 2;
            assert_eq!(outputs["inputs_embeds"].shape, [1, count, 2]);
            assert_eq!(
                outputs["position_ids"].to_vec_i64(),
                (offset..offset + count as i64).collect::<Vec<_>>()
            );
            assert_eq!(
                outputs["next_position"].to_vec_i64(),
                [offset + count as i64]
            );
        }
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
}
