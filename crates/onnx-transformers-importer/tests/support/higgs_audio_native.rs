use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_higgs_audio_v2_decoder_checkpoint,
    import_higgs_audio_v2_quantizer_checkpoint,
};
use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};

#[test]
fn higgs_semantic_readout_averages_all_taps_and_selects_even_frames() {
    use onnx_transformers_importer::import_higgs_audio_v2_semantic_readout_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let weights: Weights = [
        ("conv.weight", vec![1, 1, 3], vec![0., 1., 0.]),
        (
            "conv_blocks.0.res_units.0.conv1.weight",
            vec![1, 1, 3],
            vec![0., 1., 0.],
        ),
        (
            "conv_blocks.0.res_units.0.conv2.weight",
            vec![1, 1, 1],
            vec![1.],
        ),
        ("conv_blocks.0.conv.weight", vec![1, 1, 3], vec![0., 2., 0.]),
        ("conv_blocks.0.conv.bias", vec![1], vec![0.5]),
    ]
    .into_iter()
    .map(|(key, shape, values)| (key.into(), SourceTensor { shape, values }))
    .collect();
    let cfg = json!({
        "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
        "codebook_dim": 1, "codebook_size": 2, "sample_rate": 24000, "target_bandwidths": [2.],
        "acoustic_model_config": {"model_type": "dac", "hidden_size": 1, "decoder_hidden_size": 2,
            "downsampling_ratios": [8, 5, 4, 2, 3], "upsampling_ratios": [8, 5, 4, 2, 3]},
        "semantic_model_config": {"model_type": "hubert", "hidden_size": 1, "num_hidden_layers": 1},
        "semantic_sample_rate": 16000, "downsample_factor": 320,
        "kernel_size": 3, "unit_kernel_size": 3, "strides": [1],
        "channel_ratios": [1], "block_dilations": [2],
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &cfg,
        |key| Some(format!("encoder_semantic.{key}")),
        &[("semantic_model.foreign", &[1], &[1.])],
    );
    let imported = import_higgs_audio_v2_semantic_readout_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(imported.hidden_state_count, 2);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("semantic_model.foreign")
            .is_none()
    );
    let bound = imported
        .weights
        .named_initializer("encoder_semantic.conv.weight")
        .unwrap();
    assert!(
        imported
            .weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let taps = Tensor::from_f32(
        &[1, 2, 5, 1],
        &[-3., 98., 1., 98., -2., 1., 100., 3., 100., -4.],
    )
    .unwrap();
    let out = session.run(&[("hidden_states", &taps)]).unwrap();
    assert_eq!(out[0].shape, [1, 1, 3]);
    let elu = |x: f32| if x >= 0. { x } else { x.exp_m1() };
    for (got, x) in out[0].to_vec_f32().iter().zip([-1., 2., -3.]) {
        let want = 2. * (x + elu(elu(x))) + 0.5;
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
}

#[test]
fn higgs_quantizer_uses_residuals_and_original_euclidean_tie_order() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: &str, shape: &[usize], values: &[f32]| {
        weights.insert(
            key.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
        );
    };
    add("fc.weight", &[2, 2], &[1., 0., 0., 1.]);
    add("fc.bias", &[2], &[0., 0.]);
    for (i, values) in [[1., 2.], [3., 4.]].into_iter().enumerate() {
        let p = format!("quantizer.quantizers.{i}");
        add(&format!("{p}.codebook.embed"), &[2, 1], &values);
        add(&format!("{p}.project_in.weight"), &[1, 2], &[1., i as f32]);
        add(&format!("{p}.project_in.bias"), &[1], &[0.]);
        add(&format!("{p}.project_out.weight"), &[2, 1], &[1., 0.]);
        add(&format!("{p}.project_out.bias"), &[2], &[0., 0.]);
    }
    let config = json!({
        "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
        "codebook_dim": 1, "codebook_size": 2, "sample_rate": 3000, "target_bandwidths": [1., 2.],
        "acoustic_model_config": {"model_type": "dac", "hidden_size": 1, "decoder_hidden_size": 2,
            "downsampling_ratios": [3], "upsampling_ratios": [3]},
        "semantic_model_config": {"hidden_size": 1}
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(key.to_owned()),
        &[],
    );
    for count in [1, 2] {
        let m = import_higgs_audio_v2_quantizer_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            NonZeroUsize::new(count),
        )
        .unwrap();
        assert_eq!(m.codebooks, count);
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().iter().all(|(_, n)| n.is_default_domain()));
        let owned = m
            .weights
            .named_initializer("quantizer.quantizers.0.codebook.embed")
            .unwrap();
        assert!(m.weights.external_mmap_provenance(owned.weight()).is_some());
        assert_eq!(
            m.weights
                .named_initializer("quantizer.quantizers.0.project_out.weight")
                .is_some(),
            count == 2
        );
        assert!(
            m.weights
                .named_initializer("quantizer.quantizers.1.project_out.weight")
                .is_none()
        );
        let mut session = InferenceSession::builder()
            .model_graph(m.graph, m.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let acoustic = Tensor::from_f32(&[1, 1, 3], &[1.5, 6., 6.]).unwrap();
        let semantic = Tensor::from_f32(&[1, 1, 3], &[0., 0., -2.]).unwrap();
        let out = session
            .run(&[
                ("acoustic_latents", &acoustic),
                ("semantic_latents", &semantic),
            ])
            .unwrap();
        assert_eq!(out[0].shape, [1, count, 3]);
        let codes: Vec<_> = out[0]
            .as_bytes()
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(codes, [0, 1, 1, 0, 1, 0][..3 * count]);
    }
}

#[test]
fn higgs_decoder_sums_projected_books_and_preserves_odd_stride_length() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: &str, shape: &[usize], values: &[f32]| {
        weights.insert(
            key.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
        );
    };
    for (i, values) in [[1., 2.], [3., 4.]].into_iter().enumerate() {
        let p = format!("quantizer.quantizers.{i}");
        add(&format!("{p}.codebook.embed"), &[2, 1], &values);
        add(&format!("{p}.project_out.weight"), &[2, 1], &[1., 0.]);
        add(&format!("{p}.project_out.bias"), &[2], &[0., 0.]);
    }
    add("fc2.weight", &[1, 2], &[1., 0.]);
    add("fc2.bias", &[1], &[0.]);
    let mut stem = [0.; 14];
    stem[3] = 1.;
    add("acoustic_decoder.conv1.weight", &[2, 1, 7], &stem);
    add("acoustic_decoder.conv1.bias", &[2], &[0.; 2]);
    add(
        "acoustic_decoder.block.0.snake1.alpha",
        &[1, 2, 1],
        &[1.; 2],
    );
    add(
        "acoustic_decoder.block.0.conv_t1.weight",
        &[2, 1, 6],
        &[0., 0., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0.],
    );
    add("acoustic_decoder.block.0.conv_t1.bias", &[1], &[0.]);
    for i in 1..=3 {
        let p = format!("acoustic_decoder.block.0.res_unit{i}");
        for j in 1..=2 {
            add(&format!("{p}.snake{j}.alpha"), &[1, 1, 1], &[1.]);
            let kernels = if j == 1 { 7 } else { 1 };
            add(
                &format!("{p}.conv{j}.weight"),
                &[1, 1, kernels],
                &vec![0.; kernels],
            );
            add(&format!("{p}.conv{j}.bias"), &[1], &[0.]);
        }
    }
    add("acoustic_decoder.snake1.alpha", &[1, 1, 1], &[1.]);
    add(
        "acoustic_decoder.conv2.weight",
        &[1, 1, 7],
        &[0., 0., 0., 1., 0., 0., 0.],
    );
    add("acoustic_decoder.conv2.bias", &[1], &[0.]);
    let config = json!({
        "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
        "architectures": ["HiggsAudioV2TokenizerModel"],
        "codebook_dim": 1, "codebook_size": 2, "sample_rate": 3000, "target_bandwidths": [1., 2.],
        "acoustic_model_config": {"model_type": "dac", "hidden_size": 1, "decoder_hidden_size": 2,
            "downsampling_ratios": [3], "upsampling_ratios": [3]},
        "semantic_model_config": {"hidden_size": 1}
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(key.to_owned()),
        &[],
    );
    let import = |count| {
        import_higgs_audio_v2_decoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            count,
        )
    };
    for (count, codes, latents) in [(1, &[0, 1][..], [1., 2.]), (2, &[0, 1, 1, 0][..], [5., 5.])] {
        let m = import(NonZeroUsize::new(count)).unwrap();
        assert_eq!((m.codebooks, m.hop_length, m.sample_rate), (count, 3, 3000));
        assert_eq!(m.graph.opset_import(""), Some(29));
        let bound = m
            .weights
            .named_initializer("quantizer.quantizers.0.codebook.embed")
            .unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
        assert_eq!(
            m.weights
                .named_initializer("quantizer.quantizers.1.codebook.embed")
                .is_some(),
            count == 2
        );
        let mut session = InferenceSession::builder()
            .model_graph(m.graph, m.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let input = Tensor::from_i64(&[1, count, 2], codes).unwrap();
        let out = session.run(&[("audio_codes", &input)]).unwrap();
        assert_eq!(out[0].shape, [1, 1, 6]);
        let snake = |x: f32| x + x.sin().powi(2);
        for (got, want) in out[0]
            .to_vec_f32()
            .iter()
            .zip(latents.into_iter().flat_map(|x| [snake(snake(x)); 3]))
        {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
        let invalid = Tensor::from_i64(&[1, count, 1], &vec![-1; count]).unwrap();
        assert!(session.run(&[("audio_codes", &invalid)]).is_err());
    }
    assert!(import(NonZeroUsize::new(3)).is_err());
}
