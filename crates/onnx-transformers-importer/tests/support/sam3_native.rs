use super::*;

use onnx_transformers_importer::import_sam3_tracker_video_mask_override_checkpoint;
#[path = "sam3_video_replay.rs"]
mod video_replay;
use nxrt_mobius::models::two_way_spatial_attention::TwoWayGuidance;
use onnx_transformers_importer::import_sam3_detr_decoder_checkpoint;
use onnx_transformers_importer::import_sam3_detr_encoder_checkpoint;
use onnx_transformers_importer::import_sam3_mask_decoder_checkpoint;
use onnx_transformers_importer::import_sam3_query_scoring_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_guided_masks_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_mask_prompt_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_memory_attention_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_memory_encoder_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_memory_entry_checkpoint;
use onnx_transformers_importer::import_sam3_tracker_memory_mask_checkpoint;
use onnx_transformers_importer::{
    Sam3TrackerSparsePrompts, import_sam3_tracker_prompts_checkpoint,
};
use onnx_transformers_importer::{
    Sam3TrackerStoredFrame, import_sam3_tracker_frame_bank_checkpoint,
    import_sam3_tracker_frame_reader_checkpoint, import_sam3_tracker_frame_readout_checkpoint,
    import_sam3_tracker_frame_selector,
};
use onnx_transformers_importer::{
    import_sam3_box_embedding_checkpoint, import_sam3_geometry_encoder_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_image_head_checkpoint, import_sam3_text_and_box_prompted_image_checkpoint,
    import_sam3_text_prompted_image_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_lite_text_encoder_checkpoint, import_sam3_lite_text_prompt_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_tracker_guided_two_way_checkpoint,
    import_sam3_tracker_image_mask_feedback_checkpoint,
    import_sam3_tracker_mask_feedback_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_tracker_image_features_checkpoint, import_sam3_tracker_image_masks_checkpoint,
    import_sam3_tracker_mask_decoder_checkpoint, import_sam3_tracker_selected_masks_checkpoint,
    import_sam3_tracker_sparse_mask_checkpoint, import_sam3_tracker_two_way_checkpoint,
    import_sam3_tracker_video_initial_masks_checkpoint,
    import_sam3_tracker_video_mask_feedback_checkpoint, import_sam3_tracker_video_masks_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_tracker_pointer_packing_checkpoint,
    import_sam3_tracker_pointer_projection_checkpoint,
};
use onnx_transformers_importer::{
    import_sam3_tracker_video_vision_checkpoint, import_sam3_vision_checkpoint,
    import_sam3_vit_checkpoint, import_sam3_vit_patch_stem_checkpoint,
};

#[test]
fn sam3_lite_text_rejects_even_repmixer_kernel() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"sam3_lite_text","text_config":{
        "use_repmixer_blocks":true,"repmixer_kernel_size":2}});
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let error = import_sam3_lite_text_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .err()
    .expect("even RepMixer kernel cannot preserve token length");
    assert!(
        error
            .to_string()
            .contains("repmixer_kernel_size=2 must be an odd"),
        "{error:#}"
    );
}

#[test]
fn sam3_lite_text_single_repmixer_applies_both_scaled_residuals_once() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_lite_text_text_model","vocab_size":3,"hidden_size":2,
        "intermediate_size":2,"projection_dim":1,"num_hidden_layers":1,"num_attention_heads":1,
        "max_position_embeddings":3,"layer_norm_eps":0.25,"hidden_act":"relu",
        "use_repmixer_blocks":true,"repmixer_kernel_size":3});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "embeddings.token_embedding.weight",
        &[3, 2],
        &[1., -1., 2., -2., 3., -3.],
    );
    add(
        "embeddings.position_embedding.position_embedding",
        &[1, 1, 3, 2],
        &[0.; 6],
    );
    add("final_layer_norm.weight", &[2], &[1.; 2]);
    add("final_layer_norm.bias", &[2], &[0.; 2]);
    add("projection.weight", &[1, 2], &[1., 0.]);
    for (role, gamma, mean, bias) in [
        ("token_mixer.mixer.batchnorm_conv", 1., 0.5, 0.2),
        ("token_mixer.mixer.batchnorm_skip", 2., 0., 0.),
        ("token_mixer.reference_batchnorm", 0.5, 0., 0.1),
        ("conv_feed_forward.depthwise_batchnorm", 1.5, 0.2, 0.3),
    ] {
        let name = format!("layers.0.{role}");
        add(&format!("{name}.weight"), &[2], &[gamma; 2]);
        add(&format!("{name}.bias"), &[2], &[bias, -bias]);
        add(&format!("{name}.running_mean"), &[2], &[mean, -mean]);
        add(&format!("{name}.running_var"), &[2], &[1.; 2]);
    }
    add(
        "layers.0.token_mixer.mixer.conv.weight",
        &[2, 1, 1, 3],
        &[-0.5, 0., 1., -0.5, 0., 1.],
    );
    add("layers.0.token_mixer.layer_scale", &[2, 1, 1], &[0.5; 2]);
    add(
        "layers.0.conv_feed_forward.depthwise_conv.weight",
        &[2, 1, 1, 3],
        &[0.5, 0.25, 0., 0.5, 0.25, 0.],
    );
    add(
        "layers.0.conv_feed_forward.mlp.fc1.weight",
        &[2, 2, 1, 1],
        &[1., 0., 1., 0.],
    );
    add("layers.0.conv_feed_forward.mlp.fc1.bias", &[2], &[0.; 2]);
    add(
        "layers.0.conv_feed_forward.mlp.fc2.weight",
        &[2, 2, 1, 1],
        &[1., 0., 0., -1.],
    );
    add("layers.0.conv_feed_forward.mlp.fc2.bias", &[2], &[0.; 2]);
    add("layers.0.layer_scale", &[2, 1, 1], &[0.75; 2]);
    let counter = "layers.0.token_mixer.reference_batchnorm.num_batches_tracked";
    tensors.push(SourceTensor {
        name: counter.into(),
        shape: vec![],
        dtype: "I64",
        bytes: 8i64.to_le_bytes().to_vec(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_lite_text_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(m.weights.named_initializer(counter).is_none());
    let ids = Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap();
    let mask = Tensor::from_i64(&[1, 3], &[1, 0, 1]).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("input_ids", &ids), ("attention_mask", &mask)])
        .unwrap();
    let bn =
        |x: f32, gamma: f32, mean: f32, bias: f32| gamma * (x - mean) / 1.00001f32.sqrt() + bias;
    let x = [1., 2., 3.];
    let mixed: [f32; 3] = std::array::from_fn(|i| {
        let prev = if i > 0 { x[i - 1] } else { 0. };
        let next = x.get(i + 1).copied().unwrap_or(0.);
        x[i] + 0.5
            * (bn(next - 0.5 * prev, 1., 0.5, 0.2) + bn(x[i], 2., 0., 0.) - bn(x[i], 0.5, 0., 0.1))
    });
    let expected = (0..3)
        .map(|i| {
            let prev = if i > 0 { mixed[i - 1] } else { 0. };
            let ff = bn(0.5 * prev + 0.25 * mixed[i], 1.5, 0.2, 0.3).max(0.);
            let y = mixed[i] + 0.75 * ff;
            y / (y * y + 0.25).sqrt()
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>(),
        "LiteText RepMixer normalization and unmasked convolution",
    );
    near(
        &out[1].to_vec_f32(),
        &[expected[2]],
        "LiteText RepMixer pooled output",
    );
}

#[test]
fn sam3_lite_text_interpolates_positions_and_pools_first_maximum_token() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"sam3_lite_text_text_model","architectures":["Sam3LiteTextTextModel"],
        "vocab_size":3,"hidden_size":2,"intermediate_size":2,"projection_dim":1,
        "num_hidden_layers":1,"num_attention_heads":1,"max_position_embeddings":3,
        "layer_norm_eps":0.25,"use_repmixer_blocks":false});
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "embeddings.token_embedding.weight",
        &[3, 2],
        &[0., 0., 1., -1., 2., -2.],
    );
    add(
        "embeddings.position_embedding.position_embedding",
        &[1, 1, 3, 2],
        &[0., 0., 2., -2., 6., -6.],
    );
    for norm in [
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
        "final_layer_norm",
    ] {
        add(&format!("{norm}.weight"), &[2], &[1.; 2]);
        add(&format!("{norm}.bias"), &[2], &[0.; 2]);
    }
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.out_proj",
        "mlp.fc1",
        "mlp.fc2",
    ] {
        let weight = if matches!(role, "self_attn.v_proj" | "self_attn.out_proj") {
            [1., 0., 0., 1.]
        } else {
            [0.; 4]
        };
        add(&format!("layers.0.{role}.weight"), &[2, 2], &weight);
        add(&format!("layers.0.{role}.bias"), &[2], &[0.; 2]);
    }
    add("projection.weight", &[1, 2], &[2., 0.]);
    write_checkpoint(root.path(), &config, &tensors, true);
    let m = import_sam3_lite_text_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut native = session(m.graph, m.weights, "none");
    let norm = |x: f32| x / (x * x + 0.25).sqrt();
    for (ids, positions, mask) in [
        (&[1, 2][..], &[0.5, 5.][..], &[1, 1][..]),
        (&[2, 1, 2, 0], &[0., 1.25, 3.5, 6.], &[0, 1, 1, 0]),
    ] {
        let hidden = ids
            .iter()
            .zip(positions)
            .map(|(&id, &pos)| id as f32 + pos)
            .collect::<Vec<_>>();
        let mean = hidden
            .iter()
            .zip(mask)
            .filter(|(_, keep)| **keep != 0)
            .map(|(&x, _)| norm(x))
            .sum::<f32>()
            / mask.iter().sum::<i64>() as f32;
        let expected = hidden
            .into_iter()
            .map(|x| norm(x + mean))
            .collect::<Vec<_>>();
        let pos = ids
            .iter()
            .position(|id| Some(id) == ids.iter().max())
            .unwrap();
        let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let mask = Tensor::from_i64(&[1, ids.len()], mask).unwrap();
        let out = native
            .run(&[("input_ids", &tokens), ("attention_mask", &mask)])
            .unwrap();
        assert_eq!(out[0].shape, [1, ids.len(), 2]);
        near(
            &out[0].to_vec_f32(),
            &expected.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>(),
            "LiteText masked bidirectional features",
        );
        assert_eq!(out[1].shape, [1, 1]);
        near(
            &out[1].to_vec_f32(),
            &[2. * expected[pos]],
            "LiteText first greatest-token pool",
        );
    }
    let error = import_sam3_lite_text_prompt_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .err()
    .expect("standalone text weights have no detector prompt projection");
    assert!(
        error
            .to_string()
            .contains("requires the full Sam3LiteTextModel"),
        "{error:#}"
    );
    let parent = tempfile::tempdir().unwrap();
    for tensor in &mut tensors {
        tensor.name = format!("text_encoder.{}", tensor.name);
    }
    for (name, shape, data) in [
        (
            "text_projection.weight",
            vec![3, 2],
            vec![2.0f32, 0., 0., 3., 1., 1.],
        ),
        ("text_projection.bias", vec![3], vec![0.5, -1., 2.]),
    ] {
        tensors.push(SourceTensor {
            name: name.into(),
            shape,
            dtype: "F32",
            bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }
    let parent_config = json!({"model_type":"sam3_lite_text","detr_encoder_config":{"hidden_size":3},
        "text_config":config});
    write_checkpoint(parent.path(), &parent_config, &tensors, true);
    let encoder = import_sam3_lite_text_prompt_checkpoint(
        parent.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(encoder.projection_width, 3);
    assert!(
        encoder
            .weights
            .named_initializer("text_projection.weight")
            .is_some()
    );
    assert!(
        encoder
            .weights
            .named_initializer("text_encoder.projection.weight")
            .is_none()
    );
    let tokens = Tensor::from_i64(&[1, 2], &[1, 2]).unwrap();
    let mask = Tensor::from_i64(&[1, 2], &[1, 1]).unwrap();
    let out = session(encoder.graph, encoder.weights, "none")
        .run(&[("input_ids", &tokens), ("attention_mask", &mask)])
        .unwrap();
    let expected = (0..2)
        .flat_map(|i| {
            let x = [1.5, 7.][i];
            let h = norm(x + (norm(1.5) + norm(7.)) * 0.5);
            [2. * h + 0.5, -3. * h - 1., 2.]
        })
        .collect::<Vec<_>>();
    assert_eq!(out[1].shape, [1, 2, 3]);
    near(
        &out[1].to_vec_f32(),
        &expected,
        "LiteText detector token projections and biases",
    );
}

#[test]
fn sam3_box_embeddings_use_batched_unaligned_regions_and_yx_positions() {
    let root = tempfile::tempdir().unwrap();
    let config =
        json!({"model_type":"sam3","geometry_encoder_config":{"hidden_size":4,"roi_size":1}});
    let mut weights = Vec::new();
    let mut add = |role: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        weights.push(SourceTensor {
            name: format!("geometry_encoder.{role}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let mut direct = [0.; 16];
    direct[0] = 1.;
    let mut pooled = [0.; 16];
    pooled[4] = 1.;
    let mut positions = [0.; 24];
    positions[12] = 1.;
    positions[16] = 1.;
    positions[18 + 2] = 1.;
    add("boxes_direct_project.weight", &[4, 4], &direct);
    add("boxes_direct_project.bias", &[4], &[0.; 4]);
    add("boxes_pool_project.weight", &[4, 4, 1, 1], &pooled);
    add("boxes_pool_project.bias", &[4], &[0.; 4]);
    add("boxes_pos_enc_project.weight", &[4, 6], &positions);
    add("boxes_pos_enc_project.bias", &[4], &[0.; 4]);
    add("vision_layer_norm.weight", &[4], &[1.; 4]);
    add("vision_layer_norm.bias", &[4], &[0.; 4]);
    add(
        "label_embed.weight",
        &[2, 4],
        &[0., 0., 0., 0., 1., 2., 3., 4.],
    );
    write_checkpoint(root.path(), &config, &weights, true);
    let model = import_sam3_box_embedding_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut pixels = [0.; 32];
    pixels[..4].copy_from_slice(&[1., 1., 1., -1.]);
    pixels[16..20].copy_from_slice(&[-1.; 4]);
    let feature = Tensor::from_f32(&[2, 4, 2, 2], &pixels).unwrap();
    let boxes = Tensor::from_f32(
        &[2, 2, 4],
        &[
            0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.5, 0.5, 0.75, 0.25, 0.5, 0.5,
        ],
    )
    .unwrap();
    let labels = Tensor::from_i64(&[2, 2], &[0, 1, 1, 0]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("boxes", &boxes),
            ("box_labels", &labels),
            ("vision_features", &feature),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2, 4]);
    let v = 0.75 / (0.1875f32 + 1e-5).sqrt();
    near(
        &out[0].to_vec_f32(),
        &[
            0.25,
            v * 0.5,
            1.5,
            1.,
            1.75,
            2. - v,
            2.5,
            3.,
            1.25,
            2. - v,
            4.5,
            5.,
            0.75,
            -v,
            1.5,
            -1.,
        ],
        "SAM3 region offset, batch indices, y/x positions and labels",
    );
}

#[test]
fn sam3_geometry_inserts_cls_at_each_valid_length_and_masks_padding() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3","geometry_encoder_config":{
        "hidden_size":2,"num_attention_heads":1,"num_layers":1,"intermediate_size":2}});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: format!("geometry_encoder.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add("cls_embed.weight", &[1, 2], &[0.2, -0.2]);
    for role in [
        "prompt_layer_norm",
        "output_layer_norm",
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
        "layers.0.layer_norm3",
    ] {
        add(&format!("{role}.weight"), &[2], &[1., 1.]);
        add(&format!("{role}.bias"), &[2], &[0., 0.]);
    }
    for role in [
        "final_proj",
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.cross_attn.q_proj",
        "layers.0.cross_attn.k_proj",
        "layers.0.cross_attn.v_proj",
        "layers.0.cross_attn.o_proj",
        "layers.0.mlp.fc1",
        "layers.0.mlp.fc2",
    ] {
        let w = if matches!(
            role,
            "final_proj"
                | "layers.0.self_attn.v_proj"
                | "layers.0.self_attn.o_proj"
                | "layers.0.cross_attn.q_proj"
                | "layers.0.cross_attn.k_proj"
                | "layers.0.cross_attn.v_proj"
                | "layers.0.cross_attn.o_proj"
        ) {
            [1., 0., 0., 1.]
        } else {
            [0.; 4]
        };
        add(&format!("{role}.weight"), &[2, 2], &w);
        add(&format!("{role}.bias"), &[2], &[0., 0.]);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_geometry_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let boxes =
        Tensor::from_f32(&[2, 2, 2], &[0.1, -0.1, -0.3, 0.3, 0.6, -0.6, -0.2, 0.2]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 2], &[1, 0, 0, 0]).unwrap();
    let vision =
        Tensor::from_f32(&[2, 2, 1, 2], &[0.1, -0.3, -0.1, 0.3, 0.1, -0.3, -0.1, 0.3]).unwrap();
    let positions =
        Tensor::from_f32(&[2, 2, 1, 2], &[-0.5, 0.7, 0.5, -0.7, -0.5, 0.7, 0.5, -0.7]).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[
            ("box_embeddings", &boxes),
            ("box_mask", &mask),
            ("vision_features", &vision),
            ("vision_positions", &positions),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [2, 3, 2]);
    assert_eq!(out[1].shape, [2, 3]);
    assert_eq!(out[1].as_bytes(), &[1, 1, 0, 1, 0, 0]);
    let norm = |x: f32| x / (x * x + 1e-5).sqrt();
    let expected = [([0.1, 0.2, 0.], 2), ([0.2, -0.2, 0.], 1)]
        .into_iter()
        .flat_map(|(prompts, n)| {
            let mean = prompts[..n].iter().map(|&x| norm(norm(x))).sum::<f32>() / n as f32;
            prompts.into_iter().flat_map(move |x| {
                let y = norm(x) + mean;
                let z = norm(y) * std::f32::consts::SQRT_2;
                let (a, b) = ((-0.4 * z).exp(), (0.4 * z).exp());
                let y = norm(y + (0.1 * a - 0.3 * b) / (a + b));
                [y, -y]
            })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 right-padded CLS, self mask, and positioned cross keys",
    );
}

#[test]
fn sam3_detr_encoder_positions_self_keys_and_masks_cross_prompts() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3","detr_encoder_config":{
        "hidden_size":2,"num_attention_heads":1,"num_layers":1,"intermediate_size":2}});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: format!("detr_encoder.layers.0.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for norm in ["layer_norm1", "layer_norm2", "layer_norm3"] {
        add(&format!("{norm}.weight"), &[2], &[1., 1.]);
        add(&format!("{norm}.bias"), &[2], &[0., 0.]);
    }
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "cross_attn.q_proj",
        "cross_attn.k_proj",
        "cross_attn.v_proj",
        "cross_attn.o_proj",
        "mlp.fc1",
        "mlp.fc2",
    ] {
        let w = if role.starts_with("self_attn.")
            || matches!(role, "cross_attn.v_proj" | "cross_attn.o_proj")
        {
            [1., 0., 0., 1.]
        } else {
            [0.; 4]
        };
        add(&format!("{role}.weight"), &[2, 2], &w);
        add(&format!("{role}.bias"), &[2], &[0., 0.]);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_detr_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let vision =
        Tensor::from_f32(&[2, 2, 2], &[0.2, -0.2, -0.4, 0.4, 0.2, -0.2, -0.4, 0.4]).unwrap();
    let positions =
        Tensor::from_f32(&[2, 2, 2], &[-0.5, 0.5, 0.7, -0.7, -0.5, 0.5, 0.7, -0.7]).unwrap();
    let prompts = Tensor::from_f32(
        &[2, 3, 2],
        &[0.1, 0.2, 8., -7., 0.3, -0.4, 0.1, 0.2, 0.2, 0.4, 0.3, -0.4],
    )
    .unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 3], &[1, 0, 1, 0, 0, 0]).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[
            ("vision_features", &vision),
            ("vision_positions", &positions),
            ("prompt_features", &prompts),
            ("prompt_mask", &mask),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2, 2]);
    let norm = |x: f32| x / (x * x + 1e-5).sqrt();
    let x = [0.2, -0.4];
    let v = x.map(norm);
    let qk = [v[0] - 0.5, v[1] + 0.7];
    let expected = [[0.2, -0.1], [0.2, 0.2 / 3.]]
        .into_iter()
        .flat_map(|cross| {
            x.into_iter().zip(qk).flat_map(move |(input, q)| {
                let a = (q * qk[0] * std::f32::consts::SQRT_2).exp();
                let b = (q * qk[1] * std::f32::consts::SQRT_2).exp();
                let y = input + (a * v[0] + b * v[1]) / (a + b);
                [y + cross[0], -y + cross[1]]
            })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 DETR positioned self-attention and masked cross-attention",
    );
}

#[test]
fn sam3_query_scoring_preserves_layer_batch_axes_and_clamps_masked_scores() {
    let root = tempfile::tempdir().unwrap();
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("dot_product_scoring.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for (role, weight, bias) in [
        ("text_mlp.layer1", [1., 0., 0., 1.], [0., 0.]),
        ("text_mlp.layer2", [0.5, 0., -0.25, 0.], [0., 0.]),
        ("text_proj", [1., 0., 0., 1.], [0.5, 0.25]),
        ("query_proj", [1., 0., 0., 1.], [0., 0.]),
    ] {
        add(&format!("{role}.weight"), &[2, 2], &weight);
        add(&format!("{role}.bias"), &[2], &bias);
    }
    add("text_mlp_out_norm.weight", &[2], &[1., 1.]);
    add("text_mlp_out_norm.bias", &[2], &[0., 0.]);
    for family in ["sam3", "sam3_lite_text"] {
        let cfg = json!({"model_type":family,"detr_decoder_config":{"hidden_size":2,"intermediate_size":2}});
        let checkpoint = root.path().join(family);
        fs::create_dir(&checkpoint).unwrap();
        write_checkpoint(&checkpoint, &cfg, &tensors, true);
        let m = import_sam3_query_scoring_checkpoint(
            &checkpoint,
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let rows = [
            [1., 2.],
            [50., 0.],
            [2., 1.],
            [1., -2.],
            [-50., 0.],
            [0., 0.],
            [0., 3.],
            [-2., 1.],
        ];
        let queries = Tensor::from_f32(&[2, 2, 2, 2], rows.as_flattened()).unwrap();
        let prompts =
            Tensor::from_f32(&[2, 2, 2], &[0.004, 0., -1., 1., 9., -2., -1., 2.]).unwrap();
        let mask = Tensor::from_raw(DataType::Bool, vec![2, 2], &[1, 0, 0, 0]).unwrap();
        let out = session(m.graph, m.weights, "none")
            .run(&[
                ("decoder_hidden_states", &queries),
                ("prompt_features", &prompts),
                ("prompt_mask", &mask),
            ])
            .unwrap();
        assert_eq!(out[0].shape, [2, 2, 2, 1]);
        let centered = 0.0035f32;
        let n = centered / (centered * centered + 1e-5).sqrt();
        let expected = rows
            .into_iter()
            .enumerate()
            .map(|(i, [q, r])| {
                let t = if i / 2 % 2 == 0 { n } else { 0. };
                ((q * (0.5 + t) + r * (0.25 - t)) / std::f32::consts::SQRT_2).clamp(-12., 12.)
            })
            .collect::<Vec<_>>();
        near(
            &out[0].to_vec_f32(),
            &expected,
            "SAM3 query scoring across layers, masks and clamp",
        );
    }
}

#[test]
fn sam3_decoder_carries_refined_boxes_and_keeps_presence_separate() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3","detr_decoder_config":{
        "hidden_size":4,"num_attention_heads":1,"num_layers":2,"num_queries":2,"intermediate_size":4}});
    let mut tensors = Vec::new();
    let mut add = |key: String, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("detr_decoder.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "query_embed.weight".into(),
        &[2, 4],
        &[1., -1., 0., 0., 0., 0., 1., -1.],
    );
    add("reference_points.weight".into(), &[2, 4], &[0.; 8]);
    add("presence_token.weight".into(), &[1, 4], &[0., 1., -1., 0.]);
    let mut affine = |role: String, rows, cols, bias: &[f32]| {
        add(
            format!("{role}.weight"),
            &[rows, cols],
            &vec![0.; rows * cols],
        );
        add(format!("{role}.bias"), &[rows], bias);
    };
    for (role, a, b) in [
        ("ref_point_head", 8, 4),
        ("box_rpb_embed_x", 2, 1),
        ("box_rpb_embed_y", 2, 1),
        ("box_head", 4, 4),
        ("presence_head", 4, 1),
    ] {
        affine(format!("{role}.layer1"), 4, a, &[0.; 4]);
        if matches!(role, "box_head" | "presence_head") {
            affine(format!("{role}.layer2"), 4, 4, &[0.; 4]);
            let v = if b == 1 { vec![20.] } else { vec![0.5; 4] };
            affine(format!("{role}.layer3"), b, 4, &v);
        } else {
            affine(format!("{role}.layer2"), b, 4, &vec![0.; b]);
        }
    }
    for i in 0..2 {
        for attn in ["self_attn", "text_cross_attn", "vision_cross_attn"] {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                affine(format!("layers.{i}.{attn}.{proj}"), 4, 4, &[0.; 4]);
            }
        }
        for fc in ["fc1", "fc2"] {
            affine(format!("layers.{i}.mlp.{fc}"), 4, 4, &[0.; 4]);
        }
    }
    for role in ["output_layer_norm", "presence_layer_norm"]
        .into_iter()
        .map(str::to_owned)
        .chain((0..2).flat_map(|i| {
            ["self_attn", "text_cross_attn", "vision_cross_attn", "mlp"]
                .map(move |role| format!("layers.{i}.{role}_layer_norm"))
        }))
    {
        add(format!("{role}.weight"), &[4], &[1.; 4]);
        add(format!("{role}.bias"), &[4], &[0.; 4]);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_detr_decoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let grid = Tensor::from_f32(&[2, 2, 3, 4], &[0.; 48]).unwrap();
    let prompt = Tensor::from_f32(&[2, 3, 4], &[0.; 24]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 3], &[1, 0, 1, 1, 1, 0]).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[
            ("vision_features", &grid),
            ("vision_positions", &grid),
            ("prompt_features", &prompt),
            ("prompt_mask", &mask),
        ])
        .unwrap();
    assert_eq!(
        out.iter().map(|x| x.shape.as_slice()).collect::<Vec<_>>(),
        [&[2, 2, 2, 4][..], &[2, 2, 2, 4], &[2, 2, 1], &[2, 2, 4]]
    );
    let sigmoid = |x: f32| 1. / (1. + (-x).exp());
    near(
        &out[1].to_vec_f32(),
        &[vec![0.5; 16], vec![sigmoid(0.5); 16]].concat(),
        "incoming refs by layer",
    );
    near(&out[2].to_vec_f32(), &[10.; 4], "presence clamp");
    near(
        &out[3].to_vec_f32(),
        &[sigmoid(1.); 16],
        "last layer box refinement",
    );
    let first = out[0].to_vec_f32();
    near(
        &first[..8],
        &[1.4142065, -1.4142065, 0., 0., 0., 0., 1.4142065, -1.4142065],
        "presence excluded from query rows",
    );
}

#[test]
fn sam3_mask_decoder_uses_floor_resize_skip_and_separate_readouts() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3","vision_config":{"scale_factors":[2.,1.,0.5]},
        "mask_decoder_config":{"hidden_size":8,"num_attention_heads":2,"num_upsampling_stages":1}});
    let mut tensors = Vec::new();
    let mut add = |key: String, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("mask_decoder.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let id: Vec<_> = (0..64).map(|i| if i % 9 == 0 { 1. } else { 0. }).collect();
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        let w = if matches!(proj, "v_proj" | "o_proj") {
            id.as_slice()
        } else {
            &[0.; 64]
        };
        add(format!("prompt_cross_attn.{proj}.weight"), &[8, 8], w);
        add(format!("prompt_cross_attn.{proj}.bias"), &[8], &[0.; 8]);
    }
    for i in 0..3 {
        add(format!("mask_embedder.layers.{i}.weight"), &[8, 8], &id);
        add(format!("mask_embedder.layers.{i}.bias"), &[8], &[0.; 8]);
    }
    let mut conv = [0.; 576];
    for i in 0..8 {
        conv[i * 81 + 4] = 1.;
    }
    add(
        "pixel_decoder.conv_layers.0.weight".into(),
        &[8, 8, 3, 3],
        &conv,
    );
    add("pixel_decoder.conv_layers.0.bias".into(), &[8], &[0.; 8]);
    for role in ["pixel_decoder.norms.0", "prompt_cross_attn_norm"] {
        add(format!("{role}.weight"), &[8], &[1.; 8]);
        add(format!("{role}.bias"), &[8], &[0.; 8]);
    }
    add("instance_projection.weight".into(), &[8, 8, 1, 1], &id);
    add("instance_projection.bias".into(), &[8], &[0.; 8]);
    add(
        "semantic_projection.weight".into(),
        &[1, 8, 1, 1],
        &[2., 0., 0., 0., 0., 0., 0., 0.],
    );
    add("semantic_projection.bias".into(), &[1], &[0.5]);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_mask_decoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.skip_levels, 1);
    let mut image = [0.; 16];
    image[8] = 2.;
    let image = Tensor::from_f32(&[1, 1, 2, 8], &image).unwrap();
    let mut skip = [0.; 48];
    skip[..6].copy_from_slice(&[0., 1., 0., 1., 0., 1.]);
    let skip = Tensor::from_f32(&[1, 8, 2, 3], &skip).unwrap();
    let mut prompt = [0.; 16];
    prompt[0] = 1.;
    prompt[8] = 400.;
    let prompt = Tensor::from_f32(&[1, 2, 8], &prompt).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 2], &[1, 0]).unwrap();
    let mut queries = [0.; 16];
    queries[0] = 1.;
    queries[8] = 3.;
    let queries = Tensor::from_f32(&[1, 2, 8], &queries).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[
            ("encoder_features", &image),
            ("decoder_queries", &queries),
            ("prompt_features", &prompt),
            ("prompt_mask", &mask),
            ("skip_features.0", &skip),
        ])
        .unwrap();
    let v = [1., 2., 3., 2., 1., 4.];
    let mean = v.iter().sum::<f32>() / 6.;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 6.;
    let norm = v.map(|x| ((x - mean) / (var + 1e-5).sqrt()).max(0.));
    assert_eq!(out[0].shape, [1, 2, 2, 3]);
    assert_eq!(out[1].shape, [1, 1, 2, 3]);
    near(
        &out[0].to_vec_f32(),
        &[norm, norm.map(|x| 3. * x)].concat(),
        "SAM3 instance masks",
    );
    near(
        &out[1].to_vec_f32(),
        &norm.map(|x| 2. * x + 0.5),
        "SAM3 semantic projection",
    );
}

fn detector_head_fixture() -> (serde_json::Value, Vec<SourceTensor>) {
    let cfg = json!({"model_type":"sam3","vision_config":{"scale_factors":[2.,1.]},
        "detr_encoder_config":{"hidden_size":8,"intermediate_size":8,"num_attention_heads":2,"num_layers":1},
        "detr_decoder_config":{"hidden_size":8,"intermediate_size":8,"num_attention_heads":2,"num_layers":2,"num_queries":2},
        "mask_decoder_config":{"hidden_size":8,"num_attention_heads":2,"num_upsampling_stages":0}});
    let mut tensors = Vec::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        tensors.push(SourceTensor {
            name,
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: val.to_le_bytes().repeat(shape.iter().product()),
        });
    };
    let mut roles = Vec::<(String, Vec<usize>, f32)>::new();
    let mut affine = |name: String, dims: Vec<usize>, bias: f32| {
        let out = dims[0];
        roles.push((format!("{name}.weight"), dims, 0.));
        roles.push((format!("{name}.bias"), vec![out], bias));
    };
    let attention = |add: &mut dyn FnMut(String, Vec<usize>, f32), name: &str| {
        for role in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            add(format!("{name}.{role}"), vec![8, 8], 0.);
        }
    };
    let mut norms = Vec::new();
    for (component, count) in [("detr_encoder", 1), ("detr_decoder", 2)] {
        for i in 0..count {
            let stem = format!("{component}.layers.{i}");
            attention(&mut affine, &format!("{stem}.self_attn"));
            let (cross, norm): (&[&str], &[&str]) = if component == "detr_encoder" {
                (
                    &["cross_attn"],
                    &["layer_norm1", "layer_norm2", "layer_norm3"],
                )
            } else {
                (
                    &["text_cross_attn", "vision_cross_attn"],
                    &[
                        "self_attn_layer_norm",
                        "text_cross_attn_layer_norm",
                        "vision_cross_attn_layer_norm",
                        "mlp_layer_norm",
                    ],
                )
            };
            for name in cross {
                attention(&mut affine, &format!("{stem}.{name}"));
            }
            for n in norm {
                norms.push(format!("{stem}.{n}"));
            }
            for fc in ["fc1", "fc2"] {
                affine(format!("{stem}.mlp.{fc}"), vec![8, 8], 0.);
            }
        }
    }
    for (name, input, out, n, bias) in [
        ("ref_point_head", 16, 8, 2, 0.),
        ("box_rpb_embed_x", 2, 2, 2, 0.),
        ("box_rpb_embed_y", 2, 2, 2, 0.),
        ("box_head", 8, 4, 3, 0.5),
        ("presence_head", 8, 1, 3, 2.),
    ] {
        for i in 1..=n {
            affine(
                format!("detr_decoder.{name}.layer{i}"),
                vec![if i == n { out } else { 8 }, if i == 1 { input } else { 8 }],
                if i == n { bias } else { 0. },
            );
        }
    }
    for (name, bias) in [
        ("text_mlp.layer1", 0.),
        ("text_mlp.layer2", 0.),
        ("text_proj", 1.),
        ("query_proj", 1.),
    ] {
        affine(format!("dot_product_scoring.{name}"), vec![8, 8], bias);
    }
    attention(&mut affine, "mask_decoder.prompt_cross_attn");
    for i in 0..3 {
        affine(
            format!("mask_decoder.mask_embedder.layers.{i}"),
            vec![8, 8],
            if i == 2 { 0.5 } else { 0. },
        );
    }
    affine(
        "mask_decoder.instance_projection".into(),
        vec![8, 8, 1, 1],
        1.,
    );
    affine(
        "mask_decoder.semantic_projection".into(),
        vec![1, 8, 1, 1],
        -0.25,
    );
    for n in [
        "detr_decoder.output_layer_norm",
        "detr_decoder.presence_layer_norm",
        "dot_product_scoring.text_mlp_out_norm",
        "mask_decoder.prompt_cross_attn_norm",
    ] {
        norms.push(n.into());
    }
    for n in norms {
        put(format!("{n}.weight"), &[8], 1.);
        put(format!("{n}.bias"), &[8], 0.);
    }
    for (name, shape, val) in roles {
        put(name, &shape, val);
    }
    for (name, shape) in [
        ("query_embed.weight", &[2, 8][..]),
        ("reference_points.weight", &[2, 4]),
        ("presence_token.weight", &[1, 8]),
    ] {
        put(format!("detr_decoder.{name}"), shape, 0.);
    }
    (cfg, tensors)
}

#[test]
fn sam3_image_head_returns_final_normalized_corners_and_logits() {
    let root = tempfile::tempdir().unwrap();
    let (cfg, tensors) = detector_head_fixture();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_image_head_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let image = Tensor::from_f32(&[1, 8, 2, 3], &[0.; 48]).unwrap();
    let prompt = Tensor::from_f32(&[1, 2, 8], &[0.; 16]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 2], &[1, 0]).unwrap();
    let mut native = session(m.graph, m.weights, "none");
    let out = native
        .run(&[
            ("vision_features", &image),
            ("vision_positions", &image),
            ("prompt_features", &prompt),
            ("prompt_mask", &mask),
        ])
        .unwrap();
    assert_eq!(
        native
            .outputs()
            .iter()
            .map(|x| x.name.as_str())
            .collect::<Vec<_>>(),
        [
            "pred_masks",
            "pred_boxes",
            "pred_logits",
            "presence_logits",
            "semantic_seg"
        ]
    );
    assert_eq!(
        out.iter().map(|x| x.shape.as_slice()).collect::<Vec<_>>(),
        [
            &[1, 2, 2, 3][..],
            &[1, 2, 4],
            &[1, 2],
            &[1, 1],
            &[1, 1, 2, 3]
        ]
    );
    let box_size = 1. / (1. + (-1f32).exp());
    let wrapped = root.path().join("parent_detector");
    fs::create_dir(&wrapped).unwrap();
    let mut prefixed = tensors.clone();
    for weight in &mut prefixed {
        weight.name = format!("detector_model.{}", weight.name);
    }
    let parent = json!({"model_type":"sam3_video","architectures":["Sam3VideoModel"],
        "low_res_mask_size": 2, "detector_config":cfg});
    write_checkpoint(&wrapped, &parent, &prefixed, true);
    let m = import_sam3_image_head_checkpoint(
        &wrapped,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        m.weights
            .named_initializer("detector_model.detr_decoder.query_embed.weight")
            .is_some()
    );
    let filter = onnx_transformers_importer::import_sam3_video_detection_filter(
        &wrapped,
        ImportOptions::default(),
    )
    .unwrap();
    let planner = onnx_transformers_importer::import_sam3_video_frame_planner(
        &wrapped,
        ImportOptions::default(),
    )
    .unwrap();
    let wrapped =
        nxrt_engine::pipeline::frame_bank::FrameDetector::new(session(m.graph, m.weights, "none"))
            .unwrap()
            .detect(&[
                ("vision_features", &image),
                ("vision_positions", &image),
                ("prompt_features", &prompt),
                ("prompt_mask", &mask),
            ])
            .unwrap();
    for (actual, expected) in [
        &wrapped.mask_logits,
        &wrapped.boxes,
        &wrapped.class_logits,
        &wrapped.presence_logits,
    ]
    .into_iter()
    .zip(&out)
    {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let logits = wrapped.mask_logits.to_vec_f32();
    let pixels = std::num::NonZeroUsize::new(6).unwrap();
    let selected = filter
        .select_for_prompt(
            7,
            &wrapped.class_logits.to_vec_f32(),
            wrapped.presence_logits.to_vec_f32()[0],
            &logits,
            pixels,
        )
        .unwrap();
    // The two queries overlap completely and tie in score.
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].query, 0);
    assert_eq!(selected[0].detection.prompt_id, 7);
    assert_eq!(selected[0].detection.mask_logits, &logits[..6]);
    let error = planner
        .plan(
            &Default::default(),
            onnx_transformers_importer::Sam3VideoFrame {
                index: 0,
                reverse: false,
                streaming: false,
                mask_shape: [2, 3],
                detections: std::slice::from_ref(&selected[0].detection),
                tracks: &[],
                tracker_scores: &Default::default(),
            },
        )
        .err()
        .expect("rectangular detector mask does not match the declared tracker raster");
    assert!(error.to_string().contains("expects 2x2") && error.to_string().contains("got 2x3"));
    near(&out[0].to_vec_f32(), &[4.; 12], "composed masks");
    near(
        &out[1].to_vec_f32(),
        &[
            box_size * 0.5,
            box_size * 0.5,
            box_size * 1.5,
            box_size * 1.5,
        ]
        .repeat(2),
        "composed corner boxes",
    );
    near(&out[2].to_vec_f32(), &[8f32.sqrt(); 2], "composed logits");
    near(&out[3].to_vec_f32(), &[2.], "composed presence");
    near(&out[4].to_vec_f32(), &[-0.25; 6], "composed semantic");
    check_sam3_text_image(root.path(), cfg, tensors);
}

fn add_sam3_detector_text(cfg: &mut serde_json::Value, tensors: &mut Vec<SourceTensor>) {
    cfg["text_config"] = json!({"dtype":"float32","hidden_size":8,"projection_dim":4,"vocab_size":3,
        "eos_token_id":2,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,
        "max_position_embeddings":3});
    let mut put = |name: String, shape: &[usize], fill: f32| {
        tensors.push(SourceTensor {
            name,
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: fill.to_le_bytes().repeat(shape.iter().product()),
        })
    };
    let mut affine = |name: &str, shape: &[usize]| {
        put(format!("{name}.weight"), shape, 0.);
        put(format!("{name}.bias"), &[shape[0]], 0.);
    };
    affine("text_projection", &[8, 8]);
    let layer = "text_encoder.text_model.encoder.layers.0";
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.out_proj",
        "mlp.fc1",
        "mlp.fc2",
    ] {
        affine(&format!("{layer}.{role}"), &[8, 8]);
    }
    for name in [
        format!("{layer}.layer_norm1"),
        format!("{layer}.layer_norm2"),
        "text_encoder.text_model.final_layer_norm".into(),
    ] {
        put(format!("{name}.weight"), &[8], 1.);
        put(format!("{name}.bias"), &[8], 0.);
    }
    put(
        "text_encoder.text_model.embeddings.token_embedding.weight".into(),
        &[3, 8],
        0.,
    );
    put(
        "text_encoder.text_model.embeddings.position_embedding.weight".into(),
        &[3, 8],
        0.,
    );
    put("text_encoder.text_projection.weight".into(), &[4, 8], 0.);
}

fn check_sam3_text_image(root: &Path, mut cfg: serde_json::Value, mut tensors: Vec<SourceTensor>) {
    let path = root.join("text-image");
    fs::create_dir(&path).unwrap();
    let (backbone, tower) = windowed_tower();
    cfg["vision_config"] =
        json!({"backbone_config":backbone,"fpn_hidden_size":8,"scale_factors":[1.,0.5]});
    tensors.extend(tower.into_iter().map(|mut role| {
        role.name = format!("vision_encoder.backbone.{}", role.name);
        role
    }));
    for i in 0..2 {
        let stem = format!("vision_encoder.neck.fpn_layers.{i}");
        for (role, shape) in [
            ("proj1.weight", vec![8, 4, 1, 1]),
            ("proj1.bias", vec![8]),
            ("proj2.weight", vec![8, 8, 3, 3]),
            ("proj2.bias", vec![8]),
        ] {
            tensors.push(SourceTensor {
                name: format!("{stem}.{role}"),
                dtype: "F32",
                bytes: vec![0; 4 * shape.iter().product::<usize>()],
                shape,
            });
        }
    }
    add_sam3_detector_text(&mut cfg, &mut tensors);
    let geometry_path = root.join("box-image");
    write_checkpoint(&path, &cfg, &tensors, true);
    let model = import_sam3_text_prompted_image_checkpoint(
        &path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.image_shape, [1, 3, 3]);
    assert_eq!(model.max_sequence_length, Some(3));
    assert_eq!(model.position_rows, 3);
    assert!(
        model
            .weights
            .named_initializer("vision_encoder.neck.fpn_layers.0.proj1.weight")
            .is_some()
    );
    assert!(
        model
            .weights
            .named_initializer("vision_encoder.neck.fpn_layers.1.proj1.weight")
            .is_none()
    );
    let img = Tensor::from_f32(&[1, 1, 3, 3], &[0.; 9]).unwrap();
    let ids = Tensor::from_i64(&[1, 2], &[1, 2]).unwrap();
    let mask = Tensor::from_i64(&[1, 2], &[1, 0]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("pixel_values", &img),
            ("input_ids", &ids),
            ("attention_mask", &mask),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, 3, 3]);
    near(&out[0].to_vec_f32(), &[4.; 18], "text-image composed masks");
    near(
        &out[2].to_vec_f32(),
        &[8f32.sqrt(); 2],
        "text-image composed logits",
    );
    cfg["geometry_encoder_config"] = json!({"hidden_size":8,"roi_size":1,
        "num_layers":1,"num_attention_heads":2,"intermediate_size":8});
    let mut put = |name: &str, shape: &[usize], value: f32| {
        tensors.push(SourceTensor {
            name: format!("geometry_encoder.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: value.to_le_bytes().repeat(shape.iter().product()),
        })
    };
    let mut affine = |name: &str, shape: &[usize]| {
        put(&format!("{name}.weight"), shape, 0.);
        put(&format!("{name}.bias"), &[shape[0]], 0.);
    };
    for (name, shape) in [
        ("boxes_direct_project", &[8, 4][..]),
        ("boxes_pos_enc_project", &[8, 10]),
        ("boxes_pool_project", &[8, 8, 1, 1]),
        ("final_proj", &[8, 8]),
    ] {
        affine(name, shape);
    }
    for attn in ["self_attn", "cross_attn"] {
        for role in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            affine(&format!("layers.0.{attn}.{role}"), &[8, 8]);
        }
    }
    for role in ["fc1", "fc2"] {
        affine(&format!("layers.0.mlp.{role}"), &[8, 8]);
    }
    for name in [
        "vision_layer_norm",
        "prompt_layer_norm",
        "output_layer_norm",
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
        "layers.0.layer_norm3",
    ] {
        put(&format!("{name}.weight"), &[8], 1.);
        put(&format!("{name}.bias"), &[8], 0.);
    }
    put("cls_embed.weight", &[1, 8], 0.);
    put("label_embed.weight", &[2, 8], 0.);
    fs::create_dir(&geometry_path).unwrap();
    write_checkpoint(&geometry_path, &cfg, &tensors, true);
    let model = import_sam3_text_and_box_prompted_image_checkpoint(
        &geometry_path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let boxes = Tensor::from_f32(&[1, 2, 4], &[0.5, 0.5, 0.5, 0.5, 0., 0., 0., 0.]).unwrap();
    let labels = Tensor::from_i64(&[1, 2], &[1, -10]).unwrap();
    let combined = session(model.graph, model.weights, "none")
        .run(&[
            ("pixel_values", &img),
            ("input_ids", &ids),
            ("attention_mask", &mask),
            ("input_boxes", &boxes),
            ("input_boxes_labels", &labels),
        ])
        .unwrap();
    for (text_only, combined) in out.iter().zip(&combined) {
        assert_eq!(combined.shape, text_only.shape);
        near(
            &combined.to_vec_f32(),
            &text_only.to_vec_f32(),
            "zero geometry preserves image head outputs",
        );
    }
    let parent_path = root.join("parent-text-image");
    fs::create_dir(&parent_path).unwrap();
    let parent = json!({"model_type":"sam3_video","detector_config":cfg});
    let mut parent_weights = tensors.clone();
    for weight in &mut parent_weights {
        weight.name = format!("detector_model.{}", weight.name);
    }
    write_checkpoint(&parent_path, &parent, &parent_weights, true);
    let text = import_sam3_text_prompted_image_checkpoint(
        &parent_path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mixed = import_sam3_text_and_box_prompted_image_checkpoint(
        &parent_path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let feeds = [
        ("pixel_values", &img),
        ("input_ids", &ids),
        ("attention_mask", &mask),
    ];
    let mixed_feeds = [
        feeds[0],
        feeds[1],
        feeds[2],
        ("input_boxes", &boxes),
        ("input_boxes_labels", &labels),
    ];
    for (model, inputs, reference) in [
        (text, feeds.as_slice(), &out),
        (mixed, mixed_feeds.as_slice(), &combined),
    ] {
        let result = session(model.graph, model.weights, "none")
            .run(inputs)
            .unwrap();
        assert_eq!(result.len(), reference.len());
        for (actual, expected) in result.iter().zip(reference) {
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.as_bytes(), expected.as_bytes());
        }
    }
    cfg["model_type"] = json!("sam3_lite_text");
    cfg["architectures"] = json!(["Sam3LiteTextModel"]);
    for (section, model_type) in [
        ("detr_encoder_config", "sam3_lite_text_detr_encoder"),
        ("detr_decoder_config", "sam3_lite_text_detr_decoder"),
        ("geometry_encoder_config", "sam3_lite_text_geometry_encoder"),
        ("mask_decoder_config", "sam3_lite_text_mask_decoder"),
    ] {
        cfg[section]["model_type"] = json!(model_type);
    }
    cfg["text_config"]["model_type"] = json!("sam3_lite_text_text_model");
    cfg["text_config"]["use_repmixer_blocks"] = json!(false);
    for tensor in &mut tensors {
        if let Some(role) = tensor.name.strip_prefix("text_encoder.text_model.") {
            tensor.name = match role {
                "embeddings.position_embedding.weight" => {
                    tensor.shape = vec![1, 1, 3, 8];
                    "text_encoder.embeddings.position_embedding.position_embedding".into()
                }
                _ => format!(
                    "text_encoder.{}",
                    role.strip_prefix("encoder.").unwrap_or(role)
                ),
            };
        } else if tensor.name == "text_encoder.text_projection.weight" {
            tensor.name = "text_encoder.projection.weight".into();
        }
    }
    let path = root.join("lite-image");
    fs::create_dir(&path).unwrap();
    write_checkpoint(&path, &cfg, &tensors, true);
    let model = import_sam3_text_and_box_prompted_image_checkpoint(
        &path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_sequence_length, None);
    assert_eq!(model.position_rows, 3);
    let ids = Tensor::from_i64(&[1, 4], &[0, 1, 2, 0]).unwrap();
    let mask = Tensor::from_i64(&[1, 4], &[1, 1, 1, 0]).unwrap();
    let lite = session(model.graph, model.weights, "none")
        .run(&[
            ("pixel_values", &img),
            ("input_ids", &ids),
            ("attention_mask", &mask),
            ("input_boxes", &boxes),
            ("input_boxes_labels", &labels),
        ])
        .unwrap();
    for (standard, lite) in out.iter().zip(lite) {
        assert_eq!(lite.shape, standard.shape);
        near(
            &lite.to_vec_f32(),
            &standard.to_vec_f32(),
            "LiteText mixed image readout",
        );
    }
}

#[test]
fn sam3_tracker_sparse_prompts_distinguish_corners_absent_points_and_padding() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_tracker","prompt_encoder_config":{
        "image_size":4,"patch_size":2,"hidden_size":4}});
    let namespace = "tracker_model.prompt_encoder.";
    let tensors = [
        (
            "shared_embedding.positional_embedding",
            vec![2, 2],
            vec![0.5f32, 0., 0., 1.],
        ),
        (
            "point_embed.weight",
            vec![4, 4],
            vec![
                1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
            ],
        ),
        (
            "not_a_point_embed.weight",
            vec![1, 4],
            vec![-1., -2., -3., -4.],
        ),
        ("no_mask_embed.weight", vec![1, 4], vec![1., -2., 3., -4.]),
    ]
    .map(|(key, shape, val)| SourceTensor {
        name: format!("{namespace}{key}"),
        shape,
        dtype: "F32",
        bytes: val.into_iter().flat_map(f32::to_le_bytes).collect(),
    });
    let ranges = write_checkpoint(root.path(), &cfg, &tensors, true);
    let points = Tensor::from_f32(&[1, 1, 4, 2], &[0., 1., 1., 0., 2., 2., 3., 3.]).unwrap();
    let labels = Tensor::from_i64(&[1, 1, 4], &[0, 1, -1, -10]).unwrap();
    let boxes = Tensor::from_f32(&[1, 1, 4], &[0., 0., 2., 3.]).unwrap();
    let encode = |x: f32, y: f32, label: usize| {
        let a = ((x + 0.5) / 2. - 1.) * std::f32::consts::PI;
        let b = ((y + 0.5) / 2. - 1.) * std::f32::consts::TAU;
        [a.sin(), b.sin(), a.cos(), b.cos()]
            .into_iter()
            .enumerate()
            .map(|(i, value)| value + (label * 4 + i + 1) as f32)
            .collect::<Vec<_>>()
    };
    let absent = [-1., -2., -3., -4.];
    let point_rows = [
        encode(0., 1., 0),
        encode(1., 0., 1),
        absent.to_vec(),
        vec![0.; 4],
    ]
    .concat();
    let box_rows = [encode(0., 0., 2), encode(2., 3., 3), absent.to_vec()].concat();
    for (mode, feeds, expected) in [
        (
            Sam3TrackerSparsePrompts::Points,
            vec![("input_points", &points), ("input_labels", &labels)],
            [point_rows.as_slice(), &absent].concat(),
        ),
        (
            Sam3TrackerSparsePrompts::Boxes,
            vec![("input_boxes", &boxes)],
            box_rows.clone(),
        ),
        (
            Sam3TrackerSparsePrompts::PointsAndBoxes,
            vec![
                ("input_points", &points),
                ("input_labels", &labels),
                ("input_boxes", &boxes),
            ],
            [point_rows.clone(), box_rows].concat(),
        ),
    ] {
        let m = import_sam3_tracker_prompts_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            mode,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let key = format!("{namespace}shared_embedding.positional_embedding");
        let initializer = m.weights.named_initializer(&key).unwrap();
        let WeightRef::External { path, offset, .. } = initializer.weight() else {
            panic!("Fourier table must retain original range")
        };
        assert_eq!((path, *offset), (&ranges[&key].0, ranges[&key].1));
        let out = session(m.graph, m.weights, "none").run(&feeds).unwrap();
        assert_eq!(out[0].shape, [1, 1, expected.len() / 4, 4]);
        assert_eq!(out[1].shape, [1, 4, 2, 2]);
        near(
            &out[0].to_vec_f32(),
            &expected,
            "SAM3 tracker sparse Fourier rows",
        );
        near(
            &out[1].to_vec_f32(),
            &[1.; 4]
                .into_iter()
                .chain([-2.; 4])
                .chain([3.; 4])
                .chain([-4.; 4])
                .collect::<Vec<_>>(),
            "SAM3 tracker no-mask grid",
        );
    }
}

#[test]
fn sam3_tracker_mask_prompt_normalizes_each_pixel_and_uses_image_fourier_table() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_tracker","prompt_encoder_config":{
        "image_size":9,"patch_size":4,"hidden_size":4,"mask_input_channels":8,
        "hidden_act":"relu","layer_norm_eps":0.25}});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let prefix = "prompt_encoder.mask_embed.";
    let mut put =
        |key: &str, shape: &[usize], data: &[f32]| add(&format!("{prefix}{key}"), shape, data);
    put(
        "conv1.weight",
        &[2, 1, 2, 2],
        &[1., 0., 0., 0., -1., 0., 0., 0.],
    );
    put("conv1.bias", &[2], &[0.; 2]);
    let mut w = [0.; 64];
    w[0] = 1.;
    w[8] = -1.;
    put("conv2.weight", &[8, 2, 2, 2], &w);
    put("conv2.bias", &[8], &[0.; 8]);
    let mut w = [0.; 32];
    w[0] = 2.;
    put("conv3.weight", &[4, 8, 1, 1], &w);
    put("conv3.bias", &[4], &[0.5, 1., 2., 3.]);
    for (i, n) in [(1, 2), (2, 8)] {
        put(&format!("layer_norm{i}.weight"), &[n], &vec![1.; n]);
        put(&format!("layer_norm{i}.bias"), &[n], &vec![0.; n]);
    }
    add(
        "shared_image_embedding.positional_embedding",
        &[2, 2],
        &[0.5, 0., 0., 0.25],
    );
    add(
        "prompt_encoder.shared_embedding.positional_embedding",
        &[2, 2],
        &[0.; 4],
    );
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_tracker_mask_prompt_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!((m.mask_side, m.grid_side, m.width), (9, 2, 4));
    assert!(
        m.weights
            .named_initializer("prompt_encoder.shared_embedding.positional_embedding")
            .is_none()
    );
    let mut x = [100.; 162];
    let inputs = [[0., 0.25, 0.5, 1.], [1., -1., 2., -2.]];
    for (b, image) in inputs.iter().enumerate() {
        for (i, &p) in image.iter().enumerate() {
            x[b * 81 + i / 2 * 36 + i % 2 * 4] = p;
        }
    }
    let x = Tensor::from_f32(&[2, 1, 9, 9], &x).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("input_masks", &x)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 4, 2, 2]);
    assert_eq!(out[1].shape, [1, 4, 2, 2]);
    let expected = inputs
        .into_iter()
        .flat_map(|image| {
            let first = image.map(|x: f32| {
                let y = (x / (x * x + 0.25).sqrt()).max(0.);
                0.5 + 2. * y / (0.25 * y * y + 0.25).sqrt()
            });
            [first, [1.; 4], [2.; 4], [3.; 4]].into_iter().flatten()
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 tracker dense mask features",
    );
    let s = std::f32::consts::FRAC_1_SQRT_2;
    near(
        &out[1].to_vec_f32(),
        &[-1., 1., -1., 1., -s, -s, s, s, 0., 0., 0., 0., s, s, s, s],
        "SAM3 tracker image midpoint Fourier coordinates in x/y order",
    );
}

#[test]
fn sam3_tracker_video_memory_mask_projects_padded_rectangular_masks() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"sam3_tracker_video", "architectures":["Sam3TrackerVideoModel"],
        "mask_downsampler_embed_dim":2, "mask_downsampler_total_stride":4,
        "mask_downsampler_hidden_act":"relu"
    });
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: format!("tracker_model.memory_encoder.mask_downsampler.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let mut first = [0.; 36];
    first[4] = 1.;
    first[13] = -1.;
    let mut second = [0.; 576];
    second[0] = 1.;
    second[36] = -1.;
    for (i, channels, input, weights) in [(0, 4, 1, &first[..]), (1, 16, 4, &second[..])] {
        add(
            &format!("layers.{i}.conv.weight"),
            &[channels, input, 3, 3],
            weights,
        );
        add(
            &format!("layers.{i}.conv.bias"),
            &[channels],
            &vec![0.; channels],
        );
        add(
            &format!("layers.{i}.layer_norm.weight"),
            &[channels],
            &vec![1.; channels],
        );
        add(
            &format!("layers.{i}.layer_norm.bias"),
            &[channels],
            &vec![0.; channels],
        );
    }
    let mut projection = [0.; 32];
    projection[0] = 1.;
    add("final_conv.weight", &[2, 16, 1, 1], &projection);
    add("final_conv.bias", &[2], &[0.01, -0.02]);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let model = import_sam3_tracker_memory_mask_checkpoint(root.path(), admission.clone(), opts)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.width, 2);
    assert!(
        model
            .weights
            .named_initializer("tracker_model.memory_encoder.mask_downsampler.final_conv.weight")
            .is_some()
    );
    let values = (0..126)
        .map(|i| (i as f32 - 27.) * 0.0001)
        .collect::<Vec<_>>();
    let mask = Tensor::from_f32(&[2, 1, 7, 9], &values).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("memory_masks", &mask)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2, 2, 3]);
    let project = |x: f32| {
        let x = (x / (0.5 * x * x + 1e-6).sqrt()).max(0.);
        0.01 + x / (0.125 * x * x + 1e-6).sqrt()
    };
    let want = [0, 63]
        .into_iter()
        .flat_map(|base| {
            [
                0.01,
                0.01,
                0.01,
                0.01,
                project(values[base + 20]),
                project(values[base + 24]),
            ]
            .into_iter()
            .chain([-0.02; 6])
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &want,
        "SAM3 tracker video two-stage memory mask",
    );
    cfg["mask_downsampler_total_stride"] = json!(6);
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error = import_sam3_tracker_memory_mask_checkpoint(root.path(), admission, opts)
        .err()
        .expect("inexact stage count must be rejected");
    assert!(
        error.to_string().contains("not an exact power"),
        "{error:#}"
    );
}

#[test]
fn sam3_tracker_video_memory_encoder_fuses_mask_and_image_with_rectangular_positions() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"sam3_tracker_video", "architectures":["Sam3TrackerVideoModel"],
        "vision_config":{"backbone_feature_sizes":[[2,3]]},
        "mask_downsampler_embed_dim":2, "mask_downsampler_total_stride":2,
        "mask_downsampler_hidden_act":"relu",
        "memory_encoder_hidden_size":2, "memory_encoder_output_channels":4,
        "memory_fuser_num_layers":1, "memory_fuser_embed_dim":2,
        "memory_fuser_kernel_size":3, "memory_fuser_padding":1,
        "memory_fuser_intermediate_dim":1, "memory_fuser_hidden_act":"relu"
    });
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("memory_encoder.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let mut mask_kernel = [0.; 36];
    mask_kernel[4] = 1.;
    mask_kernel[13] = -1.;
    let mut depthwise = [0.; 18];
    depthwise[4] = 1.;
    depthwise[13] = 2.;
    for (name, shape, data) in [
        (
            "mask_downsampler.layers.0.conv.weight",
            &[4, 1, 3, 3][..],
            &mask_kernel[..],
        ),
        ("mask_downsampler.layers.0.conv.bias", &[4], &[0.; 4]),
        (
            "mask_downsampler.layers.0.layer_norm.weight",
            &[4],
            &[1.; 4],
        ),
        ("mask_downsampler.layers.0.layer_norm.bias", &[4], &[0.; 4]),
        (
            "mask_downsampler.final_conv.weight",
            &[2, 4, 1, 1],
            &[1., 0., 0., 0., 0., 0., 0., 0.],
        ),
        ("mask_downsampler.final_conv.bias", &[2], &[1., -1.]),
        (
            "feature_projection.weight",
            &[2, 2, 1, 1],
            &[1., 0., 0., 1.],
        ),
        ("feature_projection.bias", &[2], &[0.; 2]),
        (
            "memory_fuser.layers.0.depthwise_conv.weight",
            &[2, 1, 3, 3],
            &depthwise,
        ),
        ("memory_fuser.layers.0.depthwise_conv.bias", &[2], &[0.; 2]),
        ("memory_fuser.layers.0.layer_norm.weight", &[2], &[1.; 2]),
        ("memory_fuser.layers.0.layer_norm.bias", &[2], &[0.; 2]),
        (
            "memory_fuser.layers.0.pointwise_conv1.weight",
            &[1, 2],
            &[1., 0.],
        ),
        ("memory_fuser.layers.0.pointwise_conv1.bias", &[1], &[0.]),
        (
            "memory_fuser.layers.0.pointwise_conv2.weight",
            &[2, 1],
            &[2., 3.],
        ),
        ("memory_fuser.layers.0.pointwise_conv2.bias", &[2], &[0.; 2]),
        ("memory_fuser.layers.0.scale", &[2], &[0.5, -0.25]),
        (
            "projection.weight",
            &[4, 2, 1, 1],
            &[1., 0., 0., 1., 1., 1., 0., 0.],
        ),
        ("projection.bias", &[4], &[0., 0., 0., 0.25]),
    ] {
        add(name, shape, data);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_tracker_memory_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!((m.grid, m.mask_shape, m.width), ([2, 3], [4, 6], 4));
    let mask = (0..24)
        .map(|i| (i as f32 - 10.) * 0.001)
        .collect::<Vec<_>>();
    let vision = [1., -3., 1., -4., 1., -5., 2., 0., -1., 0., 1., 2.];
    let output = session(m.graph, m.weights, "none")
        .run(&[
            (
                "vision_features",
                &Tensor::from_f32(&[1, 2, 2, 3], &vision).unwrap(),
            ),
            (
                "memory_masks",
                &Tensor::from_f32(&[1, 1, 4, 6], &mask).unwrap(),
            ),
        ])
        .unwrap();
    assert_eq!(output[0].shape, [1, 4, 2, 3]);
    assert_eq!(output[1].shape, [1, 4, 2, 3]);
    let mut expected = [0.; 24];
    let mut positions = [0.; 24];
    for p in 0..6 {
        let y = p / 3;
        let x = p % 3;
        let m = mask[y * 12 + x * 2];
        let m = (m / (0.5 * m * m + 1e-6).sqrt()).max(0.);
        let [a, b] = [vision[p] + 1. + m, vision[p + 6] - 1.];
        let d = (a - 2. * b) * 0.5;
        let update = (d / (d * d + 1e-6).sqrt()).max(0.);
        expected[p] = a + update;
        expected[p + 6] = b - 0.75 * update;
        expected[p + 12] = expected[p] + expected[p + 6];
        expected[p + 18] = 0.25;
        let y = (y + 1) as f32 / (2. + 1e-6) * std::f32::consts::TAU;
        let x = (x + 1) as f32 / (3. + 1e-6) * std::f32::consts::TAU;
        positions[p] = y.sin();
        positions[p + 6] = y.cos();
        positions[p + 12] = x.sin();
        positions[p + 18] = x.cos();
    }
    near(
        &output[0].to_vec_f32(),
        &expected,
        "tracker video spatial memory",
    );
    near(
        &output[1].to_vec_f32(),
        &positions,
        "tracker video y/x sine positions",
    );
}

#[test]
fn sam3_tracker_video_memory_entry_conditions_logits_and_rounds_storage() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"sam3_tracker_video", "image_size":14,
        "vision_config":{"backbone_feature_sizes":[[2,2]]},
        "mask_downsampler_embed_dim":1, "mask_downsampler_stride":8,
        "mask_downsampler_total_stride":8, "mask_downsampler_kernel_size":1,
        "mask_downsampler_padding":0, "mask_downsampler_hidden_act":"relu",
        "memory_encoder_hidden_size":1, "memory_encoder_output_channels":4,
        "memory_fuser_num_layers":0,
        "sigmoid_scale_for_mem_enc":0.003, "sigmoid_bias_for_mem_enc":-0.001
    });
    let mut convolution = [0_f32; 64];
    convolution[..2].copy_from_slice(&[1., -1.]);
    let mut project = [0.; 64];
    project[0] = 1.;
    let offset = [0.25, -0.5, 0.125, 0.0625];
    let tensors = [
        (
            "memory_encoder.mask_downsampler.layers.0.conv.weight",
            &[64, 1, 1, 1][..],
            &convolution[..],
        ),
        (
            "memory_encoder.mask_downsampler.layers.0.conv.bias",
            &[64],
            &[0.; 64],
        ),
        (
            "memory_encoder.mask_downsampler.layers.0.layer_norm.weight",
            &[64],
            &[1.; 64],
        ),
        (
            "memory_encoder.mask_downsampler.layers.0.layer_norm.bias",
            &[64],
            &[0.; 64],
        ),
        (
            "memory_encoder.mask_downsampler.final_conv.weight",
            &[1, 64, 1, 1],
            &project,
        ),
        (
            "memory_encoder.mask_downsampler.final_conv.bias",
            &[1],
            &[0.],
        ),
        (
            "memory_encoder.feature_projection.weight",
            &[1, 1, 1, 1],
            &[1.],
        ),
        ("memory_encoder.feature_projection.bias", &[1], &[0.]),
        (
            "memory_encoder.projection.weight",
            &[4, 1, 1, 1],
            &[1., -0.5, 0.25, 0.],
        ),
        (
            "memory_encoder.projection.bias",
            &[4],
            &[0., 0.0625, 0., 0.125],
        ),
        ("occlusion_spatial_embedding_parameter", &[1, 4], &offset),
    ]
    .into_iter()
    .map(|(name, shape, data)| SourceTensor {
        name: name.into(),
        shape: shape.to_vec(),
        dtype: "F32",
        bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
    })
    .collect::<Vec<_>>();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let vision = [0., 0.25, 0.125, 0.375, -0.125, 0.5, -0.25, 0.75];
    let features = Tensor::from_f32(&[4, 2, 1], &vision).unwrap();
    let raw = (0..1024)
        .map(|i| ((i / 32 + i % 32) as f32 - 2.) * 0.1)
        .chain([0.; 1024])
        .collect::<Vec<_>>();
    let logits = Tensor::from_f32(&[2, 1, 32, 32], &raw).unwrap();
    let score = Tensor::from_f32(&[2, 1], &[0., 1.]).unwrap();
    for from_points in [false, true] {
        let m = import_sam3_tracker_memory_entry_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            from_points,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(m.mask_shape, [16; 2]);
        let out = session(m.graph, m.weights, "none")
            .run(&[
                ("vision_features", &features),
                ("mask_logits", &logits),
                ("object_score_logits", &score),
            ])
            .unwrap();
        assert_eq!(out[0].dtype, DataType::BFloat16);
        assert_eq!(out[0].shape, [4, 2, 4]);
        assert_eq!(out[1].dtype, DataType::Float32);
        assert_eq!(out[1].shape, [4, 2, 4]);
        let mut want = Vec::new();
        let mut positions = Vec::new();
        for p in 0..4 {
            let sample = [5. / 7., 16.5_f32];
            let z = (sample[p / 2] + sample[p % 2] - 2.) * 0.1;
            for (batch, logit) in [z, 0.].into_iter().enumerate() {
                let prob = if from_points {
                    if logit > 0. { 1. } else { 0. }
                } else {
                    1. / (1. + (-logit).exp())
                };
                let mask = prob * 0.003 - 0.001;
                let x = vision[p * 2 + batch] + (mask / (mask * mask / 32. + 1e-6).sqrt()).max(0.);
                let row = [x, 0.0625 - 0.5 * x, 0.25 * x, 0.125];
                want.extend(row.into_iter().zip(offset).flat_map(|(a, offset)| {
                    half::bf16::from_f32(a + if batch == 0 { offset } else { 0. }).to_le_bytes()
                }));
                let angle = |i| (i + 1) as f32 / (2. + 1e-6) * std::f32::consts::TAU;
                let y = angle(p / 2);
                let x = angle(p % 2);
                positions.extend([y.sin(), y.cos(), x.sin(), x.cos()]);
            }
        }
        assert_eq!(out[0].as_bytes(), want.as_slice());
        near(
            &out[1].to_vec_f32(),
            &positions,
            "tracker memory entry raster positions",
        );
    }
}

#[test]
fn sam3_tracker_video_memory_attention_rotates_repeated_spatial_keys_but_not_pointers() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"sam3_tracker_video",
        "memory_attention_hidden_size":4, "memory_attention_num_layers":1,
        "memory_attention_rope_feat_sizes":[2,2],
        "memory_attention_feed_forward_hidden_size":3
    });
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("tracker_model.memory_attention.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for (attention, cross) in [("self_attn", false), ("cross_attn_image", true)] {
        for role in ["q", "k", "v", "o"] {
            let input = if cross && matches!(role, "k" | "v") {
                64
            } else {
                4
            };
            let mut matrix = vec![0.; 4 * input];
            if cross {
                for i in 0..4 {
                    matrix[i * (input + 1)] = 1.;
                }
            }
            let stem = format!("layers.0.{attention}.{role}_proj");
            add(&format!("{stem}.weight"), &[4, input], &matrix);
            add(&format!("{stem}.bias"), &[4], &[0.; 4]);
        }
    }
    for layer in [
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
        "layers.0.layer_norm3",
        "layer_norm",
    ] {
        add(&format!("{layer}.weight"), &[4], &[1.; 4]);
        add(&format!("{layer}.bias"), &[4], &[0.; 4]);
    }
    add("layers.0.linear1.weight", &[3, 4], &[0.; 12]);
    add("layers.0.linear1.bias", &[3], &[0.; 3]);
    add("layers.0.linear2.weight", &[4, 3], &[0.; 12]);
    add("layers.0.linear2.bias", &[4], &[0.; 4]);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let image_rows = [
        [1., -1., 0.5, 0.75],
        [2., 0.25, -1., 0.5],
        [0.5, -2., -1., 0.25],
        [0.25, 1., 2., -2.],
    ];
    let pos_rows = [[0.5, 0.25, -0.5, 2.]; 4];
    let memory_rows = (0..8)
        .map(|i| {
            [
                i as f32 * 0.25,
                (i % 3) as f32 * -0.5,
                -0.25,
                (i % 4) as f32 - 2.,
            ]
        })
        .collect::<Vec<_>>();
    let memory_pos = (0..8)
        .map(|i| [0.125, (i / 4) as f32, 0.5, -0.25])
        .collect::<Vec<_>>();
    let pointer = [2., -1.5, 1.25, 0.5];
    let pointer_pos = [-0.25, 0.5, 0.125, 1.];
    let widen = |rows: &[[f32; 4]]| {
        rows.iter()
            .flat_map(|row| row.iter().copied().chain([0.; 60]))
            .collect::<Vec<_>>()
    };
    let image = Tensor::from_f32(&[4, 1, 4], &image_rows.concat()).unwrap();
    let positions = Tensor::from_f32(&[4, 1, 4], &pos_rows.concat()).unwrap();
    let memory = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 4, 1, 64],
        &widen(&memory_rows)
            .into_iter()
            .flat_map(|x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let memory_positions = Tensor::from_f32(&[2, 4, 1, 64], &widen(&memory_pos)).unwrap();
    let pointers = Tensor::from_f32(&[1, 1, 64], &widen(&[pointer])).unwrap();
    let pointer_positions = Tensor::from_f32(&[1, 1, 64], &widen(&[pointer_pos])).unwrap();
    let plus = |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| a[i] + b[i]);
    let norm = |row: [f32; 4]| {
        let mean = row.iter().sum::<f32>() / 4.;
        let scale = (row.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / 4. + 1e-5).sqrt();
        row.map(|x| (x - mean) / scale)
    };
    let rotate = |[a, b, c, d]: [f32; 4], p: usize| {
        let (sx, cx) = ((p % 2) as f32).sin_cos();
        let (sy, cy) = ((p / 2) as f32).sin_cos();
        [
            a * cx - b * sx,
            a * sx + b * cx,
            c * cy - d * sy,
            c * sy + d * cy,
        ]
    };
    for with_pointers in [false, true] {
        let m = import_sam3_tracker_memory_attention_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            with_pointers,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let mut feeds = vec![
            ("vision_features", &image),
            ("vision_positions", &positions),
            ("memory_features", &memory),
            ("memory_positions", &memory_positions),
        ];
        if with_pointers {
            feeds.extend([
                ("object_pointers", &pointers),
                ("pointer_positions", &pointer_positions),
            ]);
        }
        let actual = session(m.graph, m.weights, "none").run(&feeds).unwrap();
        assert_eq!(actual[0].shape, [1, 4, 2, 2]);
        let mut expected = [0.; 16];
        for (p, (&image, &position)) in image_rows.iter().zip(&pos_rows).enumerate() {
            let residual = plus(image, position.map(|x| x * 0.1));
            let q = rotate(norm(residual), p);
            let mut sum = 0.;
            let mut mix = [0.; 4];
            for (key, value) in memory_rows
                .iter()
                .zip(&memory_pos)
                .enumerate()
                .map(|(i, (&v, &pe))| (rotate(plus(v, pe), i % 4), v))
                .chain(with_pointers.then_some((plus(pointer, pointer_pos), pointer)))
            {
                let weight = (q.iter().zip(key).map(|(&a, b)| a * b).sum::<f32>() * 0.5).exp();
                sum += weight;
                for i in 0..4 {
                    mix[i] += weight * value[i];
                }
            }
            let conditioned = norm(plus(residual, mix.map(|x| x / sum)));
            for c in 0..4 {
                expected[c * 4 + p] = conditioned[c];
            }
        }
        near(
            &actual[0].to_vec_f32(),
            &expected,
            "tracker video spatial/pointer attention",
        );
    }
}

#[test]
fn sam3_tracker_video_projects_and_packs_object_pointers() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"sam3_tracker_video", "image_size":4,
        "vision_config":{"fpn_hidden_size":8},
        "memory_encoder_output_channels":2
    });
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("tracker_model.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for (role, scale) in [("proj_in", 1.), ("layers.0", -1.), ("proj_out", 2.)] {
        let mut matrix = [0.; 64];
        for i in 0..8 {
            matrix[i * 9] = scale;
        }
        add(
            &format!("object_pointer_proj.{role}.weight"),
            &[8, 8],
            &matrix,
        );
        add(&format!("object_pointer_proj.{role}.bias"), &[8], &[1.; 8]);
    }
    let no_object = [1., 2., 3., 4., 5., 6., 7., 8.];
    add("no_object_pointer", &[1, 8], &no_object);
    let mut projection = [0.; 16];
    projection[0] = 1.;
    projection[2] = 2.;
    projection[12] = -0.5;
    projection[14] = 1.;
    add(
        "temporal_positional_encoding_projection_layer.weight",
        &[2, 8],
        &projection,
    );
    add(
        "temporal_positional_encoding_projection_layer.bias",
        &[2],
        &[0.25, -0.125],
    );
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let model =
        import_sam3_tracker_pointer_projection_checkpoint(root.path(), admission.clone(), options)
            .unwrap_or_else(|e| panic!("{e:#}"));
    let tokens = [-1.5_f32, -0.75, -0.5, -0.25, 0., 0.5, 1., 2.];
    let token_input = Tensor::from_f32(&[3, 8], &tokens.repeat(3)).unwrap();
    let scores = Tensor::from_f32(&[3, 1], &[1., 0., -1.]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("mask_token", &token_input),
            ("object_score_logits", &scores),
        ])
        .unwrap();
    let expected = tokens.map(|x| 1. + 2. * (1. - (x + 1.).max(0.)).max(0.));
    assert_eq!(out[0].shape, [3, 8]);
    let frame0 = [expected, no_object, no_object].concat();
    near(
        &out[0].to_vec_f32(),
        &frame0,
        "tracker projected and absent pointers",
    );
    check_sam3_frame_readout(root.path(), &tokens, &expected, &no_object);
    let frame1 = (0..24).map(|i| i as f32 * 0.25 - 1.).collect::<Vec<_>>();
    let frames = [frame0, frame1].concat();
    let frame_pointers = Tensor::from_f32(&[2, 3, 8], &frames).unwrap();
    let offsets = [-0.5_f32, 1.25];
    let offsets_input = Tensor::from_f32(&[2], &offsets).unwrap();
    fn check_sam3_frame_readout(
        path: &Path,
        token: &[f32; 8],
        pointer: &[f32; 8],
        absent: &[f32; 8],
    ) {
        let model = import_sam3_tracker_frame_readout_checkpoint(
            path,
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let masks = Tensor::from_f32(
            &[3, 1, 2, 2, 2],
            &[
                -1., -1., -1., -1., 2., 4., 6., 8., 10., 12., 14., 16., -2., -2., -2., -2., 1., 1.,
                1., 1., 2., 2., 2., 2.,
            ],
        )
        .unwrap();
        let ious = Tensor::from_f32(&[3, 1, 2], &[0.25, 0.75, 0.5, 0.5, 0.75, 0.25]).unwrap();
        let tokens = Tensor::from_f32(
            &[3, 1, 2, 8],
            &[[2.; 8], *token, *token, [2.; 8], [2.; 8], *token].concat(),
        )
        .unwrap();
        let score = Tensor::from_f32(&[3, 1, 1], &[1., 1., 0.]).unwrap();
        let outputs = session(model.graph, model.weights, "none")
            .run(&[
                ("mask_logits", &masks),
                ("iou_scores", &ious),
                ("mask_tokens", &tokens),
                ("object_score_logits", &score),
            ])
            .unwrap();
        assert_eq!(outputs[0].shape, [3, 1, 2, 2]);
        assert_eq!(outputs[1].shape, [3, 1, 4, 4]);
        assert_eq!(outputs[2].shape, [3, 8]);
        assert_eq!(
            outputs[0].to_vec_f32(),
            [
                2., 4., 6., 8., 10., 12., 14., 16., -1024., -1024., -1024., -1024.
            ]
        );
        let mut high = Vec::new();
        for base in [2., 10.] {
            for y in [0., 0.25, 0.75, 1.] {
                high.extend([0., 0.25, 0.75, 1.].map(|x| base + 4. * y + 2. * x));
            }
        }
        high.extend([-1024.; 16]);
        near(
            &outputs[1].to_vec_f32(),
            &high,
            "tracking readout half-pixel resize",
        );
        near(
            &outputs[2].to_vec_f32(),
            &[*pointer, *pointer, *absent].concat(),
            "tracking readout selects the matching token or absent pointer",
        );
    }
    for temporal in [true, false] {
        cfg["enable_temporal_pos_encoding_for_object_pointers"] = json!(temporal);
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let model =
            import_sam3_tracker_pointer_packing_checkpoint(root.path(), admission.clone(), options)
                .unwrap_or_else(|e| panic!("{e:#}"));
        let mut inputs = vec![("frame_pointers", &frame_pointers)];
        if temporal {
            inputs.push(("normalized_temporal_offsets", &offsets_input));
        }
        let out = session(model.graph, model.weights, "none")
            .run(&inputs)
            .unwrap();
        assert_eq!(out[0].shape, [8, 3, 2]);
        assert_eq!(out[1].shape, [8, 3, 2]);
        let mut expected = Vec::new();
        let mut positions = Vec::new();
        for (frame, offset) in offsets.into_iter().enumerate() {
            let t = offset / 100.;
            let xy = if temporal {
                [
                    0.25 + offset.sin() + 2. * t.sin(),
                    -0.125 - 0.5 * offset.cos() + t.cos(),
                ]
            } else {
                [0.; 2]
            };
            for split in 0..4 {
                for batch in 0..3 {
                    let start = 24 * frame + 8 * batch + 2 * split;
                    expected.extend_from_slice(&frames[start..start + 2]);
                    positions.extend(xy);
                }
            }
        }
        near(
            &out[0].to_vec_f32(),
            &expected,
            "tracker frame-major pointer lanes",
        );
        near(
            &out[1].to_vec_f32(),
            &positions,
            "tracker repeated pointer positions",
        );
    }
}

#[test]
fn sam3_tracker_video_frame_bank_reads_parent_before_replacing_a_slot() {
    use nxrt_session::{
        ExecutionProviderOrder,
        state::{BundleOwner, InvocationSession, StateValue},
    };
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"sam3_tracker_video", "num_maskmem":3, "memory_encoder_output_channels":2,
        "vision_config":{"backbone_feature_sizes":[[1,2]],"fpn_hidden_size":4}
    });
    write_checkpoint(
        root.path(),
        &cfg,
        &[SourceTensor {
            name: "tracker_model.memory_temporal_positional_encoding".into(),
            shape: vec![3, 1, 1, 2],
            dtype: "F32",
            bytes: [1_f32, 2., 10., 20., 100., 200.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        }],
        true,
    );
    let m = import_sam3_tracker_frame_bank_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        2.try_into().unwrap(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let owner = BundleOwner::new();
    let mut native = InvocationSession::new(
        quality::checked(m.graph),
        m.weights,
        ExecutionProviderOrder::new(crate::cpu_for_test("none")),
        &[("prior_frames", owner.clone())],
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let zero = |dtype| Tensor::zeros(dtype, vec![2, 2, 1, 2]).unwrap();
    let seed = native
        .initial_fields(
            "prior_frames",
            vec![
                ("features", zero(DataType::BFloat16)),
                ("positions", zero(DataType::Float32)),
                (
                    "pointers",
                    Tensor::zeros(DataType::Float32, vec![2, 1, 4]).unwrap(),
                ),
            ],
        )
        .unwrap();
    let indices = |data: &[i64]| {
        Tensor::from_raw(
            DataType::Int64,
            vec![data.len()],
            &data
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    };
    let mut step = |prior: &StateValue,
                    write: i64,
                    read: &[i64],
                    offsets: &[i64],
                    pointer_slots: &[i64],
                    value: f32| {
        let features = Tensor::from_raw(
            DataType::BFloat16,
            vec![2, 1, 2],
            &half::bf16::from_f32(value).to_le_bytes().repeat(4),
        )
        .unwrap();
        let positions = Tensor::from_f32(&[2, 1, 2], &[value, -value, 0., 1.]).unwrap();
        let pointer = Tensor::from_f32(&[1, 4], &[value, 2., 3., 4.]).unwrap();
        native
            .invoke(
                &[
                    ("write_slot", &indices(&[write])),
                    ("read_slots", &indices(read)),
                    ("read_pointer_slots", &indices(pointer_slots)),
                    ("relative_offsets", &indices(offsets)),
                    ("frame_features", &features),
                    ("frame_positions", &positions),
                    ("frame_pointer", &pointer),
                ],
                &[("prior_frames", prior)],
            )
            .unwrap()
    };
    let first = step(&seed, 1, &[], &[], &[], 7.);
    assert_eq!(first.tensor("memory_features").unwrap().shape, [0, 2, 1, 2]);
    let parent = first.state("next_frames").unwrap().clone();
    let second = step(&parent, 1, &[1], &[0], &[], 9.);
    assert_eq!(second.tensor("frame_pointers").unwrap().shape, [0, 1, 4]);
    assert_eq!(
        second.tensor("memory_features").unwrap().as_bytes(),
        half::bf16::from_f32(7.).to_le_bytes().repeat(4)
    );
    assert_eq!(
        second.tensor("memory_positions").unwrap().to_vec_f32(),
        [107., 193., 100., 201.]
    );
    let branch = step(&parent, 0, &[1], &[2], &[1], 3.);
    assert_eq!(
        branch.tensor("frame_pointers").unwrap().to_vec_f32(),
        [7., 2., 3., 4.]
    );
    assert_eq!(
        branch.tensor("memory_positions").unwrap().to_vec_f32(),
        [17., 13., 10., 21.]
    );
    let child = second.state("next_frames").unwrap().clone();
    let reader = import_sam3_tracker_frame_reader_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        2.try_into().unwrap(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut reader = InvocationSession::new(
        quality::checked(reader.graph),
        reader.weights,
        ExecutionProviderOrder::new(crate::cpu_for_test("none")),
        &[("prior_frames", owner)],
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for (version, value) in [(&parent, 7.), (&child, 9.)] {
        let result = reader
            .invoke(
                &[
                    ("read_slots", &indices(&[1])),
                    ("relative_offsets", &indices(&[0])),
                    ("read_pointer_slots", &indices(&[1])),
                ],
                &[("prior_frames", version)],
            )
            .unwrap();
        assert!(result.state("next_frames").is_err());
        assert_eq!(
            result.tensor("frame_pointers").unwrap().to_vec_f32(),
            [value, 2., 3., 4.]
        );
        assert_eq!(
            result.tensor("memory_positions").unwrap().to_vec_f32(),
            [100. + value, 200. - value, 100., 201.]
        );
    }
    let third = step(&child, 0, &[1], &[1], &[1], 4.);
    assert_eq!(
        third.tensor("frame_pointers").unwrap().to_vec_f32(),
        [9., 2., 3., 4.]
    );
    assert_eq!(
        third.tensor("memory_positions").unwrap().to_vec_f32(),
        [10., -7., 1., 3.]
    );
}

#[test]
fn sam3_tracker_video_selects_spatial_and_pointer_history_independently() {
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        json!({
            "model_type":"sam3_tracker_video",
            "max_cond_frame_num":3,
            "num_maskmem":5,
            "max_object_pointers_in_encoder":4
        })
        .to_string(),
    )
    .unwrap();
    let selector =
        import_sam3_tracker_frame_selector(root.path(), ImportOptions::default()).unwrap();
    let frame = |frame, slot| Sam3TrackerStoredFrame { frame, slot };
    let conditioning = [
        frame(8, 80),
        frame(2, 20),
        frame(6, 60),
        frame(4, 40),
        frame(9, 90),
    ];
    let tracked = [frame(1, 11), frame(3, 31), frame(2, 21), frame(7, 71)];
    let forward = selector
        .select(5, false, None, &conditioning, &tracked)
        .unwrap();
    assert_eq!(forward.read_slots, [40, 60, 80, 11, 21, 31]);
    assert_eq!(forward.relative_offsets, [0, 0, 0, 4, 3, 2]);
    assert_eq!(forward.read_pointer_slots, [20, 40, 31, 21]);
    assert_eq!(
        forward.normalized_temporal_offsets.unwrap(),
        [1., 1. / 3., 2. / 3., 1.]
    );
    let reverse = selector
        .select(5, true, 10.try_into().ok(), &conditioning, &tracked)
        .unwrap();
    assert_eq!(reverse.read_slots, [40, 60, 80, 90, 71]);
    assert_eq!(reverse.relative_offsets, [0, 0, 0, 4, 2]);
    assert_eq!(reverse.read_pointer_slots, [80, 60, 90, 71]);
    assert_eq!(
        reverse.normalized_temporal_offsets.unwrap(),
        [1., 1. / 3., 4. / 3., 2. / 3.]
    );
    assert!(selector.select(5, false, None, &[], &tracked).is_err());
}

#[test]
fn sam3_tracker_two_way_first_layer_replaces_tokens_before_cross_attention() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_tracker","mask_decoder_config":{
        "hidden_size":2,"mlp_dim":2,"num_hidden_layers":1,"num_attention_heads":1,"attention_downsample_rate":1}});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("mask_decoder.transformer.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for name in [
        "layers.0.self_attn",
        "layers.0.cross_attn_token_to_image",
        "layers.0.cross_attn_image_to_token",
        "final_attn_token_to_image",
    ] {
        for role in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let w = if name.contains("cross_attn_token_to_image") {
                [1., 0., 0., 1.]
            } else {
                [0.; 4]
            };
            add(&format!("{name}.{role}.weight"), &[2, 2], &w);
            add(&format!("{name}.{role}.bias"), &[2], &[0.; 2]);
        }
    }
    for name in ["layers.0.mlp.proj_in", "layers.0.mlp.proj_out"] {
        add(&format!("{name}.weight"), &[2, 2], &[0.; 4]);
        add(&format!("{name}.bias"), &[2], &[0.; 2]);
    }
    for name in [
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
        "layers.0.layer_norm3",
        "layers.0.layer_norm4",
        "layer_norm_final_attn",
    ] {
        add(&format!("{name}.weight"), &[2], &[1.; 2]);
        add(&format!("{name}.bias"), &[2], &[0.; 2]);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_sam3_tracker_two_way_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let point = Tensor::from_f32(&[1, 2, 2], &[-0.5, 0.5, 0.2, -0.2]).unwrap();
    let image = Tensor::from_f32(&[1, 3, 2], &[0.1, -0.1, -0.02, 0.02, 0.01, -0.01]).unwrap();
    let pos = Tensor::from_f32(&[1, 3, 2], &[1., -2., 3., -4., -5., 6.]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("point_embeddings", &point),
            ("image_embeddings", &image),
            ("image_positions", &pos),
        ])
        .unwrap();
    let norm = |x: f32| x / (x * x + 1e-5).sqrt();
    let reference = |target: f32, bias: [f32; 3]| {
        [-0.5_f32, 0.2]
            .map(|x| {
                let scores =
                    [3.2, 6.96, -10.98].map(|k| (x + target) * k * std::f32::consts::FRAC_1_SQRT_2);
                let e = std::array::from_fn::<_, 3, _>(|i| (scores[i] + bias[i]).exp());
                let x = (0.1 * e[0] - 0.02 * e[1] + 0.01 * e[2]) / e.iter().sum::<f32>();
                let token = norm(norm(norm(x)));
                [token, -token]
            })
            .concat()
    };
    assert_eq!(out[0].shape, [1, 2, 2]);
    assert_eq!(out[1].shape, [1, 3, 2]);
    near(
        &out[0].to_vec_f32(),
        &reference(0., [0.; 3]),
        "SAM3 tracker first token-to-image update",
    );
    near(
        &out[1].to_vec_f32(),
        &[0.1, -0.02, 0.01]
            .into_iter()
            .flat_map(|x| [norm(x), -norm(x)])
            .collect::<Vec<_>>(),
        "SAM3 tracker image output keeps raster rows and excludes positions",
    );
    for (use_target, use_bias) in [(true, false), (false, true), (true, true)] {
        let model = import_sam3_tracker_guided_two_way_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            TwoWayGuidance {
                target_embedding: use_target,
                attention_similarity: use_bias,
            },
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let target = Tensor::from_f32(&[1, 1, 2], &[4., -4.]).unwrap();
        let bias = Tensor::from_f32(&[1, 1, 1, 3], &[15., 0., 0.]).unwrap();
        let mut inputs = vec![
            ("point_embeddings", &point),
            ("image_embeddings", &image),
            ("image_positions", &pos),
        ];
        if use_target {
            inputs.push(("target_embedding", &target));
        }
        if use_bias {
            inputs.push(("attention_similarity", &bias));
        }
        let guided = session(model.graph, model.weights, "none")
            .run(&inputs)
            .unwrap();
        near(
            &guided[0].to_vec_f32(),
            &reference(
                if use_target { 4. } else { 0. },
                if use_bias { [15., 0., 0.] } else { [0.; 3] },
            ),
            "SAM3 tracker target-guided token-to-image update",
        );
        near(
            &guided[1].to_vec_f32(),
            &out[1].to_vec_f32(),
            "guidance does not directly bias image-to-token attention",
        );
    }
}

#[test]
fn sam3_tracker_decoder_restores_axes_and_preserves_token_identity_on_fallback() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_tracker","mask_decoder_config":{
        "hidden_size":8,"mlp_dim":8,"num_hidden_layers":1,"num_attention_heads":1,
        "attention_downsample_rate":2,"num_multimask_outputs":1,"iou_head_hidden_dim":8,
        "iou_head_depth":2}});
    let mut tensors = Vec::new();
    let mut put = |name: String, shape: &[usize], value: f32| {
        tensors.push(SourceTensor {
            name: format!("mask_decoder.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: value.to_le_bytes().repeat(shape.iter().product()),
        });
    };
    let mut affine = |name: &str, shape: &[usize], bias: f32| {
        let out = if name.starts_with("upscale_conv") {
            shape[1]
        } else {
            shape[0]
        };
        put(format!("{name}.weight"), shape, 0.);
        put(format!("{name}.bias"), &[out], bias);
    };
    for (name, width) in [
        ("layers.0.self_attn", 8),
        ("layers.0.cross_attn_token_to_image", 4),
        ("layers.0.cross_attn_image_to_token", 4),
        ("final_attn_token_to_image", 4),
    ] {
        for role in ["q_proj", "k_proj", "v_proj"] {
            affine(&format!("transformer.{name}.{role}"), &[width, 8], 0.);
        }
        affine(&format!("transformer.{name}.o_proj"), &[8, width], 0.);
    }
    for role in ["proj_in", "proj_out"] {
        affine(&format!("transformer.layers.0.mlp.{role}"), &[8, 8], 0.);
    }
    for (name, out, bias, middle) in [
        ("iou_prediction_head", 2, 0., false),
        ("pred_obj_score_head", 1, -2., true),
        ("output_hypernetworks_mlps.0", 1, 1., true),
        ("output_hypernetworks_mlps.1", 1, -2., true),
    ] {
        affine(&format!("{name}.proj_in"), &[8, 8], 0.);
        if middle {
            affine(&format!("{name}.layers.0"), &[8, 8], 0.);
        }
        affine(&format!("{name}.proj_out"), &[out, 8], bias);
    }
    affine("upscale_conv1", &[8, 2, 2, 2], 0.);
    affine("upscale_conv2", &[2, 1, 2, 2], 0.);
    affine("conv_s1", &[2, 8, 1, 1], 0.);
    affine("conv_s0", &[1, 8, 1, 1], 0.);
    tensors
        .iter_mut()
        .find(|x| x.name == "mask_decoder.conv_s0.weight")
        .unwrap()
        .bytes[..4]
        .copy_from_slice(&1f32.to_le_bytes());
    let mut put = |name: &str, shape: &[usize], value: f32| {
        tensors.push(SourceTensor {
            name: format!("mask_decoder.{name}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: value.to_le_bytes().repeat(shape.iter().product()),
        });
    };
    for (name, width) in [
        ("transformer.layers.0.layer_norm1", 8),
        ("transformer.layers.0.layer_norm2", 8),
        ("transformer.layers.0.layer_norm3", 8),
        ("transformer.layers.0.layer_norm4", 8),
        ("transformer.layer_norm_final_attn", 8),
        ("upscale_layer_norm", 2),
    ] {
        put(&format!("{name}.weight"), &[width], 1.);
        put(&format!("{name}.bias"), &[width], 0.);
    }
    put("obj_score_token.weight", &[1, 8], 0.);
    put("iou_token.weight", &[1, 8], 0.);
    put("mask_tokens.weight", &[2, 8], 0.);
    let weight = |t: &mut SourceTensor, idx: usize, value: f32| {
        t.bytes[idx * 4..idx * 4 + 4].copy_from_slice(&value.to_le_bytes());
    };
    for t in &mut tensors {
        if matches!(
            t.name.as_str(),
            "mask_decoder.transformer.layers.0.cross_attn_token_to_image.v_proj.weight"
                | "mask_decoder.transformer.layers.0.cross_attn_token_to_image.o_proj.weight"
        ) {
            weight(t, 0, 1.);
        }
        if t.name
            .starts_with("mask_decoder.transformer.layers.0.self_attn.")
            && t.name.ends_with(".weight")
        {
            for i in 0..8 {
                weight(t, 9 * i, 1.);
            }
        }
        if t.name == "mask_decoder.mask_tokens.weight" {
            weight(t, 2, 2.);
            weight(t, 3, -2.);
            weight(t, 8, 2.);
            weight(t, 9, -2.);
        }
        if t.name == "mask_decoder.iou_prediction_head.proj_out.bias" {
            weight(t, 1, 1.);
        }
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_tracker_mask_decoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let image = Tensor::from_f32(&[2, 8, 1, 2], &[0.; 32]).unwrap();
    let pos = Tensor::from_f32(&[1, 8, 1, 2], &[0.; 16]).unwrap();
    let sparse = Tensor::from_f32(&[2, 3, 1, 8], &[0.; 48]).unwrap();
    let mid = Tensor::from_f32(&[2, 8, 2, 4], &[0.; 128]).unwrap();
    let mut fine = [0.; 512];
    fine[..32].fill(0.025);
    fine[256..288].fill(1.);
    let fine = Tensor::from_f32(&[2, 8, 4, 8], &fine).unwrap();
    let feeds = [
        ("image_embeddings", &image),
        ("dense_prompt_embeddings", &image),
        ("image_positions", &pos),
        ("sparse_prompt_embeddings", &sparse),
        ("high_res_features.0", &fine),
        ("high_res_features.1", &mid),
    ];
    let out = session(m.graph, m.weights, "none").run(&feeds).unwrap();
    assert_eq!(
        out.iter().map(|t| t.shape.as_slice()).collect::<Vec<_>>(),
        [&[2, 3, 2, 4, 8][..], &[2, 3, 2], &[2, 3, 2, 8], &[2, 3, 1]]
    );
    let mut want = Vec::new();
    for x in [0.012749313f32, 0.8413447] {
        for _ in 0..3 {
            want.extend([x; 32]);
            want.extend([-2. * x; 32]);
        }
    }
    near(
        &out[0].to_vec_f32(),
        &want,
        "SAM3 tracker masks follow image and prompt set order",
    );
    near(
        &out[1].to_vec_f32(),
        &[0.5, 0.7310586].repeat(6),
        "SAM3 tracker IoU sigmoid",
    );
    let tokens = out[2].to_vec_f32();
    assert!(
        (tokens[0] - tokens[8]).abs() > 1e-3,
        "fixture must distinguish mask tokens"
    );
    near(
        &out[3].to_vec_f32(),
        &[-2.; 6],
        "SAM3 tracker raw object scores",
    );
    for multimask in [false, true] {
        let m = import_sam3_tracker_selected_masks_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            multimask,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(m.mask_candidates, 1);
        let selected = session(m.graph, m.weights, "none").run(&feeds).unwrap();
        assert_eq!(selected[0].shape, [2, 3, 1, 4, 8]);
        assert_eq!(selected[1].shape, [2, 3, 1]);
        assert_eq!(selected[2].shape, [2, 3, 1, 8]);
        let mut want_masks = Vec::new();
        let mut want_scores = Vec::new();
        let mut want_tokens = Vec::new();
        for set in 0..6 {
            let candidate = usize::from(multimask || set < 3);
            let start = (2 * set + candidate) * 32;
            want_masks.extend_from_slice(&want[start..start + 32]);
            want_scores.push([0.5, 0.7310586][candidate]);
            let start = (2 * set + usize::from(multimask)) * 8;
            want_tokens.extend_from_slice(&tokens[start..start + 8]);
        }
        near(
            &selected[0].to_vec_f32(),
            &want_masks,
            "selected tracker mask",
        );
        near(
            &selected[1].to_vec_f32(),
            &want_scores,
            "selected tracker IoU",
        );
        near(
            &selected[2].to_vec_f32(),
            &want_tokens,
            "single-mask fallback retains token zero",
        );
        near(
            &selected[3].to_vec_f32(),
            &[-2.; 6],
            "selection leaves object scores unchanged",
        );
    }
    check_sam3_guided_masks(root.path(), &feeds);
    let mut cfg = cfg;
    cfg["prompt_encoder_config"] = json!({"hidden_size":8,"image_size":4,"patch_size":2});
    for (name, shape, value) in [
        (
            "prompt_encoder.shared_embedding.positional_embedding",
            &[2, 4][..],
            0.,
        ),
        ("prompt_encoder.point_embed.weight", &[4, 8], 0.),
        ("prompt_encoder.not_a_point_embed.weight", &[1, 8], 0.),
        ("prompt_encoder.no_mask_embed.weight", &[1, 8], 0.),
        ("shared_image_embedding.positional_embedding", &[2, 4], 0.),
    ] {
        tensors.push(SourceTensor {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: f32::to_le_bytes(value).repeat(shape.iter().product()),
        });
    }
    let path = root.path().join("composed");
    fs::create_dir(&path).unwrap();
    write_checkpoint(&path, &cfg, &tensors, true);
    let image = Tensor::from_f32(&[2, 8, 2, 2], &[0.; 64]).unwrap();
    let fine = Tensor::from_f32(&[2, 8, 8, 8], &[0.025; 1024]).unwrap();
    let mid = Tensor::from_f32(&[2, 8, 4, 4], &[0.; 256]).unwrap();
    let points = Tensor::from_f32(&[2, 3, 1, 2], &[0.; 12]).unwrap();
    let labels = Tensor::from_i64(&[2, 3, 1], &[-1; 6]).unwrap();
    let sparse = Tensor::from_f32(&[2, 3, 2, 8], &[0.; 96]).unwrap();
    let pos = Tensor::from_f32(&[1, 8, 2, 2], &[[0.; 16], [1.; 16]].concat()).unwrap();
    let shared = [
        ("image_embeddings", &image),
        ("high_res_features.0", &fine),
        ("high_res_features.1", &mid),
    ];
    let staged = import_sam3_tracker_selected_masks_checkpoint(
        &path,
        Arc::new(Admission::default()),
        false,
        ImportOptions::default(),
    )
    .unwrap();
    let expected = session(staged.graph, staged.weights, "none")
        .run(&[
            shared[0],
            shared[1],
            shared[2],
            ("dense_prompt_embeddings", &image),
            ("image_positions", &pos),
            ("sparse_prompt_embeddings", &sparse),
        ])
        .unwrap();
    let model = import_sam3_tracker_sparse_mask_checkpoint(
        &path,
        Arc::new(Admission::default()),
        Sam3TrackerSparsePrompts::Points,
        false,
        ImportOptions::default(),
    )
    .unwrap();
    let actual = session(model.graph, model.weights, "none")
        .run(&[
            shared[0],
            shared[1],
            shared[2],
            ("input_points", &points),
            ("input_labels", &labels),
        ])
        .unwrap();
    assert_eq!(actual.len(), 4);
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a.shape, b.shape);
        near(
            &a.to_vec_f32(),
            &b.to_vec_f32(),
            "composed tracker with point prompts",
        );
    }
    let video_path = root.path().join("video");
    fs::create_dir(&video_path).unwrap();
    let mut video = cfg.clone();
    video["model_type"] = json!("sam3_tracker_video");
    video["architectures"] = json!(["Sam3TrackerVideoModel"]);
    video["image_size"] = json!(4);
    video["mask_decoder_config"]["model_type"] = json!("sam3_tracker_video_mask_decoder");
    video["prompt_encoder_config"]["model_type"] = json!("sam3_tracker_video_prompt_encoder");
    let mut video_weights = tensors.clone();
    video_weights.push(SourceTensor {
        name: "no_memory_embedding".into(),
        shape: vec![1, 1, 8],
        dtype: "F32",
        bytes: [0.5_f32, 0., 0., 0., 0., 0., 0., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
    });
    write_checkpoint(&video_path, &video, &video_weights, true);
    let video_no_points = Tensor::from_f32(&[2, 1, 1, 2], &[0.; 4]).unwrap();
    let video_no_labels = Tensor::from_i64(&[2, 1, 1], &[-1; 2]).unwrap();
    let mut video_points = shared.to_vec();
    video_points.extend([
        ("input_points", &video_no_points),
        ("input_labels", &video_no_labels),
    ]);
    let run_video = |mode, inputs: &[(&str, &Tensor)]| {
        let model = import_sam3_tracker_video_masks_checkpoint(
            &video_path,
            Arc::new(Admission::default()),
            mode,
            false,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        session(model.graph, model.weights, "none")
            .run(inputs)
            .unwrap()
    };
    let no_prompt = run_video(None, &shared);
    let padded = run_video(Some(Sam3TrackerSparsePrompts::Points), &video_points);
    assert_eq!(no_prompt.len(), 4);
    assert_eq!(no_prompt[0].shape, [2, 1, 1, 8, 8]);
    for (a, b) in no_prompt.iter().zip(padded) {
        assert_eq!(a.shape, b.shape);
        near(
            &a.to_vec_f32(),
            &b.to_vec_f32(),
            "video implicit no-point prompts",
        );
    }
    let mut biased_data = [0.; 64];
    biased_data[..4].fill(0.5);
    biased_data[32..36].fill(0.5);
    let biased = Tensor::from_f32(&[2, 8, 2, 2], &biased_data).unwrap();
    let mut biased_points = video_points.clone();
    biased_points[0] = ("image_embeddings", &biased);
    let mode = Sam3TrackerSparsePrompts::Points;
    let with_bias = run_video(Some(mode), &biased_points);
    assert!(
        (with_bias[2].to_vec_f32()[0] - no_prompt[2].to_vec_f32()[0]).abs() > 1e-3,
        "fixture must distinguish raw and biased frame features"
    );
    for (enabled, expected) in [(true, &with_bias), (false, &no_prompt)] {
        video["num_maskmem"] = json!(if enabled { 7 } else { 0 });
        fs::write(video_path.join("config.json"), video.to_string()).unwrap();
        let model = import_sam3_tracker_video_initial_masks_checkpoint(
            &video_path,
            Arc::new(Admission::default()),
            mode,
            false,
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            model
                .weights
                .named_initializer("no_memory_embedding")
                .is_some(),
            enabled
        );
        let out = session(model.graph, model.weights, "none")
            .run(&video_points)
            .unwrap();
        for (actual, expected) in out.iter().zip(expected) {
            assert_eq!(actual.shape, expected.shape);
            near(
                &actual.to_vec_f32(),
                &expected.to_vec_f32(),
                "video first-frame conditioning",
            );
        }
    }
    video_replay::check(root.path(), video, video_weights);
    let (mut backbone, tower) = windowed_tower();
    backbone["image_size"] = json!(4);
    cfg["vision_config"] = json!({"backbone_config":backbone,"fpn_hidden_size":8,
        "scale_factors":[2.,1.,0.5],"backbone_feature_sizes":[[8,8],[4,4],[2,2]]});
    tensors.extend(tower.into_iter().map(|mut role| {
        role.name = format!("vision_encoder.backbone.{}", role.name);
        role
    }));
    let mut put = |name: String, shape: &[usize], fill: f32| {
        tensors.push(SourceTensor {
            name,
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: fill.to_le_bytes().repeat(shape.iter().product()),
        })
    };
    for (i, inner) in [2, 4, 4].into_iter().enumerate() {
        let stem = format!("vision_encoder.neck.fpn_layers.{i}");
        for (name, shape, bias) in [
            ("proj1", vec![8, inner, 1, 1], 0.),
            ("proj2", vec![8, 8, 3, 3], if i == 0 { 0.025 } else { 0. }),
        ] {
            put(format!("{stem}.{name}.weight"), &shape, 0.);
            put(format!("{stem}.{name}.bias"), &[8], bias);
        }
        if i == 0 {
            put(format!("{stem}.scale_layers.0.weight"), &[4, 2, 2, 2], 0.);
            put(format!("{stem}.scale_layers.0.bias"), &[2], 0.);
        }
    }
    put("no_memory_embedding".into(), &[1, 1, 8], 0.);
    for (role, shape, value) in [
        ("conv1.weight", &[4, 1, 2, 2][..], 0.),
        ("conv1.bias", &[4], 0.),
        ("conv2.weight", &[16, 4, 2, 2], 0.),
        ("conv2.bias", &[16], 0.),
        ("conv3.weight", &[8, 16, 1, 1], 0.),
        ("conv3.bias", &[8], 0.25),
        ("layer_norm1.weight", &[4], 1.),
        ("layer_norm1.bias", &[4], 0.),
        ("layer_norm2.weight", &[16], 1.),
        ("layer_norm2.bias", &[16], 0.),
    ] {
        put(format!("prompt_encoder.mask_embed.{role}"), shape, value);
    }
    let path = root.path().join("pixels");
    fs::create_dir(&path).unwrap();
    write_checkpoint(&path, &cfg, &tensors, true);
    let model = import_sam3_tracker_image_masks_checkpoint(
        &path,
        Arc::new(Admission::default()),
        Sam3TrackerSparsePrompts::Points,
        false,
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.image_shape, [1, 4, 4]);
    assert!(
        model
            .weights
            .named_initializer("no_memory_embedding")
            .is_some()
    );
    let pixels = Tensor::from_f32(&[2, 1, 4, 4], &[0.; 32]).unwrap();
    let output = session(model.graph, model.weights, "none")
        .run(&[
            ("pixel_values", &pixels),
            ("input_points", &points),
            ("input_labels", &labels),
        ])
        .unwrap();
    for (a, b) in output.iter().zip(expected) {
        assert_eq!(a.shape, b.shape);
        near(
            &a.to_vec_f32(),
            &b.to_vec_f32(),
            "tracker first-frame pixel composition",
        );
    }
    check_sam3_mask_feedback(&path, &pixels, &image, &fine, &mid, &pos);
    let video_path = root.path().join("video_feedback");
    fs::create_dir(&video_path).unwrap();
    let mut video = cfg.clone();
    video["model_type"] = json!("sam3_tracker_video");
    video["architectures"] = json!(["Sam3TrackerVideoModel"]);
    video["image_size"] = json!(4);
    video["mask_decoder_config"]["model_type"] = json!("sam3_tracker_video_mask_decoder");
    video["prompt_encoder_config"]["model_type"] = json!("sam3_tracker_video_prompt_encoder");
    write_checkpoint(&video_path, &video, &tensors, true);
    check_sam3_video_mask_feedback(&path, &video_path, [&image, &fine, &mid]);
    // Make a missing or double-applied no-memory bias observable. The prompt
    // coordinate side differs from the normalized input side but has the same grid.
    let reuse = root.path().join("reuse");
    fs::create_dir(&reuse).unwrap();
    let mut interactive = cfg.clone();
    interactive["prompt_encoder_config"]["image_size"] = json!(6);
    interactive["prompt_encoder_config"]["patch_size"] = json!(3);
    tensors
        .iter_mut()
        .find(|t| t.name == "no_memory_embedding")
        .unwrap()
        .bytes = 0.125_f32.to_le_bytes().repeat(8);
    write_checkpoint(&reuse, &interactive, &tensors, true);
    check_reusable_image_features(&reuse, &pixels);
    cfg["vision_config"]["backbone_feature_sizes"][2] = json!([3, 3]);
    fs::write(path.join("config.json"), cfg.to_string()).unwrap();
    let error = import_sam3_tracker_image_features_checkpoint(
        &path,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .err()
    .expect("the standalone encoder must reject inconsistent grids");
    assert!(
        error.to_string().contains("tracker declares feature sizes"),
        "{error:#}"
    );
    let error = import_sam3_tracker_image_masks_checkpoint(
        &path,
        Arc::new(Admission::default()),
        Sam3TrackerSparsePrompts::Points,
        false,
        ImportOptions::default(),
    )
    .err()
    .expect("inconsistent grids must be rejected");
    assert!(
        error.to_string().contains("tracker declares feature sizes"),
        "{error:#}"
    );
}

fn check_reusable_image_features(path: &Path, pixels: &Tensor) {
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let encoder = import_sam3_tracker_image_features_checkpoint(path, admission.clone(), opts)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(encoder.image_shape, [1, 4, 4]);
    assert_eq!(encoder.prompt_image_side, 6);
    assert!(
        encoder
            .weights
            .named_initializer("no_memory_embedding")
            .is_some()
    );
    assert!(
        encoder
            .weights
            .named_initializer("mask_decoder.mask_tokens.weight")
            .is_none()
    );
    assert!(
        encoder
            .weights
            .named_initializer("prompt_encoder.point_embed.weight")
            .is_none()
    );
    let outputs = encoder
        .graph
        .outputs()
        .iter()
        .map(|&id| {
            encoder
                .graph
                .value(id)
                .name
                .clone()
                .expect("named tracker output")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        outputs
            .iter()
            .map(|name| name.as_ref())
            .collect::<Vec<&str>>(),
        [
            "image_embeddings",
            "high_res_features.0",
            "high_res_features.1"
        ]
    );
    // Drop the image session before any prompt edits.
    let maps = session(encoder.graph, encoder.weights, "none")
        .run(&[("pixel_values", pixels)])
        .unwrap();
    assert_eq!(maps.len(), 3);
    for (map, side, value) in [
        (&maps[0], 2, 0.125),
        (&maps[1], 8, 0.025),
        (&maps[2], 4, 0.),
    ] {
        assert_eq!(map.shape, [2, 8, side, side]);
        near(
            &map.to_vec_f32(),
            &vec![value; 16 * side * side],
            "prepared tracker features",
        );
    }
    let shared: Vec<(&str, &Tensor)> = outputs
        .iter()
        .map(|name| name.as_ref())
        .zip(&maps)
        .collect();
    let points = Tensor::from_f32(&[2, 1, 2, 2], &[1., 1., 4., 4., 2., 2., 3., 4.]).unwrap();
    let labels = Tensor::from_i64(&[2, 1, 2], &[1, 0, 0, 1]).unwrap();
    let boxes = Tensor::from_f32(&[2, 1, 4], &[0., 0., 5., 5., 1., 2., 4., 5.]).unwrap();
    let mode = Sam3TrackerSparsePrompts::PointsAndBoxes;
    let compare = |split: onnx_transformers_importer::ImportedSam3TrackerMaskDecoder,
                   fused: onnx_transformers_importer::ImportedSam3TrackerImageMasks,
                   previous: Option<&Tensor>| {
        let mut edits = vec![
            ("input_points", &points),
            ("input_labels", &labels),
            ("input_boxes", &boxes),
        ];
        if let Some(mask) = previous {
            edits.push(("input_masks", mask));
        }
        let mut cached = shared.clone();
        cached.extend_from_slice(&edits);
        edits.push(("pixel_values", pixels));
        let actual = session(split.graph, split.weights, "none")
            .run(&cached)
            .unwrap();
        let expected = session(fused.graph, fused.weights, "none")
            .run(&edits)
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.shape, b.shape);
            near(&a.to_vec_f32(), &b.to_vec_f32(), "reused tracker features");
        }
        assert_eq!(actual[0].shape, [2, 1, 1, 8, 8]);
        // One prompt set and one candidate per image. Feed unthresholded logits.
        Tensor::from_f32(&[2, 1, 8, 8], &actual[0].to_vec_f32()).unwrap()
    };
    let first = compare(
        import_sam3_tracker_sparse_mask_checkpoint(path, admission.clone(), mode, false, opts)
            .unwrap(),
        import_sam3_tracker_image_masks_checkpoint(path, admission.clone(), mode, false, opts)
            .unwrap(),
        None,
    );
    compare(
        import_sam3_tracker_mask_feedback_checkpoint(
            path,
            admission.clone(),
            Some(mode),
            false,
            opts,
        )
        .unwrap(),
        import_sam3_tracker_image_mask_feedback_checkpoint(
            path,
            admission,
            Some(mode),
            false,
            opts,
        )
        .unwrap(),
        Some(&first),
    );
}

fn check_sam3_guided_masks(path: &Path, feeds: &[(&str, &Tensor); 6]) {
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let guidance = TwoWayGuidance {
        target_embedding: true,
        attention_similarity: true,
    };
    let bias_rows = [12., 0., 0., 12., 12., 0., 0., 12., 12., 0., 0., 12.];
    let bias = Tensor::from_f32(&[6, 1, 1, 2], &bias_rows).unwrap();
    let target_row = [0., 0., 0., 0., 1., -1., 0., 0.];
    let target = Tensor::from_f32(&[1, 1, 8], &target_row).unwrap();
    let mut image = [0.; 32];
    image[..2].copy_from_slice(&[4., -4.]);
    image[16..18].copy_from_slice(&[6., -6.]);
    let image = Tensor::from_f32(&[2, 8, 1, 2], &image).unwrap();
    let mut guided_feeds = feeds.to_vec();
    guided_feeds[0] = ("image_embeddings", &image);
    guided_feeds.extend([
        ("attention_similarity", &bias),
        ("target_embedding", &target),
    ]);
    let selected =
        import_sam3_tracker_guided_masks_checkpoint(path, admission.clone(), false, guidance, opts)
            .unwrap_or_else(|e| panic!("{e:#}"));
    let selected = session(selected.graph, selected.weights, "none")
        .run(&guided_feeds)
        .unwrap();
    let staged = import_sam3_tracker_guided_two_way_checkpoint(path, admission, guidance, opts)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut tokens = [0.; 40];
    tokens[18..20].copy_from_slice(&[2., -2.]);
    tokens[24..26].copy_from_slice(&[2., -2.]);
    let tokens = Tensor::from_f32(&[6, 5, 8], &tokens.repeat(6)).unwrap();
    let mut raster = [0.; 96];
    for (set, a) in [4., 4., 4., 6., 6., 6.].into_iter().enumerate() {
        raster[16 * set] = a;
        raster[16 * set + 8] = -a;
    }
    let raster = Tensor::from_f32(&[6, 2, 8], &raster).unwrap();
    let pos = Tensor::from_f32(&[6, 2, 8], &[0.; 96]).unwrap();
    let staged = session(staged.graph, staged.weights, "none")
        .run(&[
            ("point_embeddings", &tokens),
            ("image_embeddings", &raster),
            ("image_positions", &pos),
            ("attention_similarity", &bias),
            ("target_embedding", &target),
        ])
        .unwrap();
    let staged = staged[0].to_vec_f32();
    let expected = (0..6)
        .flat_map(|set| &staged[40 * set + 16..40 * set + 24])
        .copied()
        .collect::<Vec<_>>();
    assert!((expected[0] - expected[8]).abs() > 1.);
    assert_eq!(selected[2].shape, [2, 3, 1, 8]);
    near(
        &selected[2].to_vec_f32(),
        &expected,
        "guided primary mask tokens",
    );
}

fn check_sam3_mask_feedback(
    path: &Path,
    pixels: &Tensor,
    image: &Tensor,
    fine: &Tensor,
    mid: &Tensor,
    pos: &Tensor,
) {
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let staged =
        import_sam3_tracker_selected_masks_checkpoint(path, admission.clone(), false, opts)
            .unwrap();
    let sparse = Tensor::from_f32(&[2, 1, 2, 8], &[0.; 32]).unwrap();
    let dense = Tensor::from_f32(&[2, 8, 2, 2], &[0.25; 64]).unwrap();
    let shares = [
        ("image_embeddings", image),
        ("high_res_features.0", fine),
        ("high_res_features.1", mid),
    ];
    let expected = session(staged.graph, staged.weights, "none")
        .run(&[
            shares[0],
            shares[1],
            shares[2],
            ("dense_prompt_embeddings", &dense),
            ("sparse_prompt_embeddings", &sparse),
            ("image_positions", pos),
        ])
        .unwrap();
    let m =
        import_sam3_tracker_mask_feedback_checkpoint(path, admission.clone(), None, false, opts)
            .unwrap();
    assert!(
        m.weights
            .named_initializer("prompt_encoder.no_mask_embed.weight")
            .is_none()
    );
    assert!(
        m.weights
            .named_initializer("prompt_encoder.mask_embed.conv3.weight")
            .is_some()
    );
    let mut native = session(m.graph, m.weights, "none");
    let model =
        import_sam3_tracker_image_mask_feedback_checkpoint(path, admission, None, false, opts)
            .unwrap_or_else(|e| panic!("{e:#}"));
    let mut pixel_graph = session(model.graph, model.weights, "none");
    for shape in [[2, 1, 8, 8], [2, 1, 13, 17]] {
        let input = Tensor::from_f32(&shape, &vec![0.5; shape.iter().product()]).unwrap();
        let out = native
            .run(&[shares[0], shares[1], shares[2], ("input_masks", &input)])
            .unwrap();
        let pixel_out = pixel_graph
            .run(&[("pixel_values", pixels), ("input_masks", &input)])
            .unwrap();
        for (outputs, label) in [
            (out, "tracker mask-only feedback"),
            (pixel_out, "tracker first-frame pixel and mask feedback"),
        ] {
            assert_eq!(outputs.len(), expected.len());
            for (actual, expected) in outputs.iter().zip(&expected) {
                assert_eq!(actual.shape, expected.shape);
                near(&actual.to_vec_f32(), &expected.to_vec_f32(), label);
            }
        }
    }
}

fn check_sam3_video_mask_feedback(
    image_path: &Path,
    video_path: &Path,
    [image, fine, middle]: [&Tensor; 3],
) {
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let logits = Tensor::from_f32(&[2, 1, 13, 17], &[0.75; 442]).unwrap();
    let points = Tensor::from_f32(&[2, 1, 1, 2], &[0., 1., 1., 0.]).unwrap();
    let labels = Tensor::from_i64(&[2, 1, 1], &[1, 0]).unwrap();
    for mode in [None, Some(Sam3TrackerSparsePrompts::Points)] {
        let reference = import_sam3_tracker_mask_feedback_checkpoint(
            image_path,
            admission.clone(),
            mode,
            false,
            options,
        )
        .unwrap();
        let video = import_sam3_tracker_video_mask_feedback_checkpoint(
            video_path,
            admission.clone(),
            mode,
            false,
            options,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            video
                .weights
                .named_initializer("prompt_encoder.no_mask_embed.weight")
                .is_none()
        );
        let mut feeds = vec![
            ("image_embeddings", image),
            ("high_res_features.0", fine),
            ("high_res_features.1", middle),
            ("input_masks", &logits),
        ];
        if mode.is_some() {
            feeds.extend([("input_points", &points), ("input_labels", &labels)]);
        }
        let expected = session(reference.graph, reference.weights, "none")
            .run(&feeds)
            .unwrap();
        let actual = session(video.graph, video.weights, "none")
            .run(&feeds)
            .unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.shape, expected.shape);
            near(
                &actual.to_vec_f32(),
                &expected.to_vec_f32(),
                "Tracker Video explicit mask feedback",
            );
        }
    }
}

#[test]
fn sam3_tracker_video_override_uses_external_mask_presence_and_learned_pointer_input() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type":"sam3_tracker_video", "image_size":8,
        "prompt_encoder_config":{"patch_size":8}
    });
    let mut kernel = [0_f32; 16];
    kernel[0] = 3.;
    kernel[15] = -2.;
    let weights = [
        SourceTensor {
            name: "tracker_model.mask_downsample.weight".into(),
            shape: vec![1, 1, 4, 4],
            dtype: "F32",
            bytes: kernel.into_iter().flat_map(f32::to_le_bytes).collect(),
        },
        SourceTensor {
            name: "tracker_model.mask_downsample.bias".into(),
            shape: vec![1],
            dtype: "F32",
            bytes: 0.25_f32.to_le_bytes().to_vec(),
        },
    ];
    write_checkpoint(root.path(), &config, &weights, true);
    let m = import_sam3_tracker_video_mask_override_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let stroke = [0., 0., 0., 0., 1., 1., 1., 1.];
    let input = Tensor::from_f32(
        &[2, 1, 8, 8],
        &[[0.; 64].to_vec(), stroke.repeat(8)].concat(),
    )
    .unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("input_masks", &input)])
        .unwrap();
    let [low, high, iou, score, pointer] = out.as_slice() else {
        panic!("expected five override outputs")
    };
    assert_eq!(low.shape, [2, 1, 4, 4]);
    assert_eq!(high.shape, [2, 1, 8, 8]);
    assert_eq!(iou.shape, [2, 1]);
    assert_eq!(score.shape, [2, 1, 1]);
    assert_eq!(pointer.shape, [2, 1, 2, 2]);
    near(
        &low.to_vec_f32(),
        &[vec![-10.; 16], [-10., -7.5, 7.5, 10.].repeat(4)].concat(),
        "override low-resolution antialiasing",
    );
    assert_eq!(
        high.to_vec_f32(),
        [vec![-10.; 64], stroke.map(|x| x * 20. - 10.).repeat(8)].concat()
    );
    assert_eq!(iou.to_vec_f32(), [1., 1.]);
    assert_eq!(score.to_vec_f32(), [-10., 10.]);
    assert_eq!(
        pointer.to_vec_f32(),
        [0.25, 0.25, 0.25, 0.25, 0.25, 1.25, 0.25, 1.25]
    );
}

fn windowed_tower() -> (serde_json::Value, Vec<SourceTensor>) {
    let cfg = json!({"model_type":"sam3_vit_model","image_size":3,"patch_size":1,
        "pretrain_image_size":3,"num_channels":1,"hidden_size":4,
        "num_hidden_layers":1,"num_attention_heads":1,"intermediate_size":4,
        "window_size":2,"global_attn_indexes":[],"layer_norm_eps":0.25});
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let id = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    add(
        "embeddings.patch_embeddings.projection.weight",
        &[4, 1, 1, 1],
        &[1., -1., 0., 0.],
    );
    add("embeddings.position_embeddings", &[1, 9, 4], &[0.; 36]);
    for norm in ["layer_norm", "layers.0.layer_norm1", "layers.0.layer_norm2"] {
        add(&format!("{norm}.weight"), &[4], &[1.; 4]);
        add(&format!("{norm}.bias"), &[4], &[0.; 4]);
    }
    for (role, values) in [
        ("attention.q_proj", [0.; 16]),
        ("attention.k_proj", [0.; 16]),
        ("attention.v_proj", id),
        ("attention.o_proj", id),
        ("mlp.fc1", [0.; 16]),
        ("mlp.fc2", [0.; 16]),
    ] {
        add(&format!("layers.0.{role}.weight"), &[4, 4], &values);
        add(&format!("layers.0.{role}.bias"), &[4], &[0.; 4]);
    }
    (cfg, tensors)
}

#[test]
fn sam3_vision_rejects_custom_nested_backbone_before_reading_weights() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "sam3_vision_model",
        "backbone_config": {
            "model_type": "sam3_vit_model",
            "auto_map": {"AutoModel": "custom.CustomBackbone"}
        }
    });
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let error = import_sam3_vision_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .err()
    .expect("custom nested SAM3 backbone must not be imported");
    assert!(
        error
            .to_string()
            .contains("built-in Sam3ViTModel configuration"),
        "{error:#}"
    );
}

#[test]
fn sam3_tower_pads_normalized_windows_and_restores_raster_order() {
    let root = tempfile::tempdir().unwrap();
    let (cfg, tensors) = windowed_tower();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_sam3_vit_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let pixels = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let input = Tensor::from_f32(
        &[2, 1, 3, 3],
        &pixels
            .into_iter()
            .chain(pixels.map(|x| -x))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 9, 4]);
    let norm = |x: f32| x / (0.5 * x * x + 0.25).sqrt();
    let normed = pixels.map(norm);
    let twice = normed.map(norm);
    let windows = [
        (twice[0] + twice[1] + twice[3] + twice[4]) * 0.25,
        (twice[2] + twice[5]) * 0.25,
        (twice[6] + twice[7]) * 0.25,
        twice[8] * 0.25,
    ];
    let expected = (0..2)
        .flat_map(|b| {
            (0..9).flat_map(move |i| {
                let y = (normed[i] + windows[(i / 3 / 2) * 2 + (i % 3 / 2)])
                    * if b == 0 { 1. } else { -1. };
                [y, -y, 0., 0.]
            })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 local padding and residual",
    );
}

#[test]
fn sam3_parent_vision_projects_all_four_scales_and_positions() {
    check_sam3_pyramid(
        "sam3",
        "Sam3Model",
        "vision_encoder.backbone.",
        "vision_encoder.neck.",
    );
}

#[test]
fn sam3_tracker_vision_reads_canonical_and_wrapped_backbone_neck_pairs() {
    for (backbone, neck) in [
        ("vision_encoder.backbone.", "vision_encoder.neck."),
        (
            "tracker_model.detector_model.vision_encoder.backbone.",
            "tracker_model.tracker_neck.",
        ),
    ] {
        check_sam3_pyramid("sam3_tracker", "Sam3TrackerModel", backbone, neck);
    }
}

#[test]
fn sam3_tracker_video_pixel_features_keep_raw_skips_and_coarse_raster_order() {
    let root = tempfile::tempdir().unwrap();
    let (mut cfg, tensors) = pyramid_fixture(
        "sam3_tracker_video",
        "Sam3TrackerVideoModel",
        "vision_encoder.backbone.",
        "vision_encoder.neck.",
    );
    cfg["image_size"] = json!(3);
    cfg["vision_config"]["backbone_config"]["image_size"] = json!(4);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let options = ImportOptions::default();
    let model =
        import_sam3_tracker_video_vision_checkpoint(root.path(), admission.clone(), options)
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.image_shape, [1, 3, 3]);
    assert!(
        model
            .weights
            .named_initializer("vision_encoder.neck.fpn_layers.3.proj1.weight")
            .is_none()
    );
    let pixels = Tensor::from_f32(
        &[2, 1, 3, 3],
        &(0..18).map(|i| (i as f32 - 9.) / 5.).collect::<Vec<_>>(),
    )
    .unwrap();
    let features = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    cfg["model_type"] = json!("sam3_tracker");
    cfg["architectures"] = json!(["Sam3TrackerModel"]);
    cfg["vision_config"]["backbone_config"]["image_size"] = json!(3);
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let reference = import_sam3_vision_checkpoint(root.path(), admission, options).unwrap();
    let reference = session(reference.graph, reference.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    assert_eq!(features.len(), 5);
    for (level, actual) in features[..3].iter().enumerate() {
        assert_eq!(actual.shape, reference[1 + level * 2].shape);
        near(
            &actual.to_vec_f32(),
            &reference[1 + level * 2].to_vec_f32(),
            "tracker raw video pyramid",
        );
    }
    for (actual, reference) in features[3..].iter().zip(&reference[5..7]) {
        assert_eq!(actual.shape, [9, 2, 4]);
        let reference = reference.to_vec_f32();
        let rows = (0..9)
            .flat_map(|pixel| (0..8).map(move |lane| lane * 9 + pixel))
            .map(|index| reference[index])
            .collect::<Vec<_>>();
        near(&actual.to_vec_f32(), &rows, "tracker video raster order");
    }
}

#[test]
fn sam3_tracker_vision_rejects_mixed_weight_layouts() {
    let root = tempfile::tempdir().unwrap();
    let (config, tensors) = pyramid_fixture(
        "sam3_tracker",
        "Sam3TrackerModel",
        "vision_encoder.backbone.",
        "tracker_model.tracker_neck.",
    );
    write_checkpoint(root.path(), &config, &tensors, true);
    let error = import_sam3_vision_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .err()
    .expect("mixed tracker vision layouts must not bind");
    assert!(
        error.to_string().contains("without mixing layouts"),
        "{error:#}"
    );
}

fn pyramid_fixture(
    model: &str,
    architecture: &str,
    backbone_prefix: &str,
    neck_prefix: &str,
) -> (serde_json::Value, Vec<SourceTensor>) {
    let (backbone, mut tensors) = windowed_tower();
    for weight in &mut tensors {
        weight.name = format!("{backbone_prefix}{}", weight.name);
    }
    let mut add = |key: String, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: format!("{neck_prefix}{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    for (i, intermediate) in [1, 2, 4, 4].into_iter().enumerate() {
        let stem = format!("fpn_layers.{i}");
        if i < 2 {
            let mut w = [0.; 32];
            w[..4].fill(1.);
            add(format!("{stem}.scale_layers.0.weight"), &[4, 2, 2, 2], &w);
            add(format!("{stem}.scale_layers.0.bias"), &[2], &[0.; 2]);
            if i == 0 {
                add(
                    format!("{stem}.scale_layers.2.weight"),
                    &[2, 1, 2, 2],
                    &[1., 1., 1., 1., 0., 0., 0., 0.],
                );
                add(format!("{stem}.scale_layers.2.bias"), &[1], &[0.]);
            }
        }
        let mut w = vec![0.; 4 * intermediate];
        w[0] = 1.;
        add(format!("{stem}.proj1.weight"), &[4, intermediate, 1, 1], &w);
        add(format!("{stem}.proj1.bias"), &[4], &[0.; 4]);
        let mut w = [0.; 144];
        w[4] = 1.;
        add(format!("{stem}.proj2.weight"), &[4, 4, 3, 3], &w);
        add(format!("{stem}.proj2.bias"), &[4], &[0.; 4]);
    }
    let cfg = json!({"model_type":model,"architectures":[architecture],"vision_config":{
        "model_type":"sam3_vision_model","backbone_config":backbone,"fpn_hidden_size":4,
        "scale_factors":[4., 2., 1., 0.5]}});
    (cfg, tensors)
}

fn check_sam3_pyramid(model: &str, architecture: &str, backbone: &str, neck: &str) {
    let root = tempfile::tempdir().unwrap();
    let (cfg, tensors) = pyramid_fixture(model, architecture, backbone, neck);
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_sam3_vision_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for key in [
        format!("{backbone}embeddings.patch_embeddings.projection.weight"),
        format!("{neck}fpn_layers.0.scale_layers.2.weight"),
    ] {
        let weight = m.weights.named_initializer(&key).unwrap();
        let WeightRef::External { path, offset, .. } = weight.weight() else {
            panic!("expected original checkpoint range for {key}")
        };
        assert_eq!((path, *offset), (&windows[&key].0, windows[&key].1));
    }
    let input = Tensor::from_f32(
        &[2, 1, 3, 3],
        &[
            1., 2., 3., 4., 5., 6., 7., 8., 9., -1., -2., -3., -4., -5., -6., -7., -8., -9.,
        ],
    )
    .unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(out.len(), 9);
    let hidden = out[0].to_vec_f32();
    for (i, side) in [12, 6, 3, 1].into_iter().enumerate() {
        let feature = &out[1 + 2 * i];
        let positions = &out[2 + 2 * i];
        assert_eq!(feature.shape, [2, 4, side, side]);
        assert_eq!(positions.shape, feature.shape);
        let values = feature.to_vec_f32();
        let pos = positions.to_vec_f32();
        for b in 0..2 {
            let raster = |r, c| hidden[36 * b + 4 * (3 * r + c)];
            for r in 0..side {
                for c in 0..side {
                    let expected = match i {
                        // A high-accuracy GELU approximation at the fixture's limited logits.
                        0 => {
                            let x: f32 = raster(r / 4, c / 4);
                            let a = x.abs() / std::f32::consts::SQRT_2;
                            let t = (1. + 0.3275911 * a).recip();
                            let erf = 1.
                                - ((((1.0614054 * t - 1.453152) * t + 1.4214138) * t - 0.28449672)
                                    * t
                                    + 0.2548296)
                                    * t
                                    * (-a * a).exp();
                            x * 0.5 * (1. + erf.copysign(x))
                        }
                        1 => raster(r / 2, c / 2),
                        2 => raster(r, c),
                        _ => [raster(0, 0), raster(0, 1), raster(1, 0), raster(1, 1)]
                            .into_iter()
                            .fold(f32::NEG_INFINITY, f32::max),
                    };
                    let index = 4 * b * side * side + r * side + c;
                    near(&[values[index]], &[expected], "SAM3 scale feature");
                    let phase =
                        |p: usize| (p + 1) as f32 / (side as f32 + 1e-6) * std::f32::consts::TAU;
                    for (ch, v) in [
                        phase(r).sin(),
                        phase(r).cos(),
                        phase(c).sin(),
                        phase(c).cos(),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        near(
                            &[pos[index + ch * side * side]],
                            &[v],
                            "SAM3 normalized y/x positions",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sam3_tiled_patch_positions_wrap_both_spatial_axes() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"sam3_vit_model","architectures":["Sam3ViTModel"],
        "image_size":[7,11],"pretrain_image_size":4,"patch_size":2,"num_channels":1,"hidden_size":2});
    let tensors = [
        (
            "embeddings.patch_embeddings.projection.weight",
            vec![2, 1, 2, 2],
            [1f32, 0., 0., 0., 0., 0., 0., -0.5],
        ),
        (
            "embeddings.position_embeddings",
            vec![1, 4, 2],
            [0., 1., 10., 20., 100., 200., 1000., 2000.],
        ),
    ]
    .map(|(key, shape, data)| SourceTensor {
        name: key.into(),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    let model = import_sam3_vit_patch_stem_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.patch_grid, [3, 5]);
    let key = "embeddings.position_embeddings";
    let weight = model.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight.weight()
    else {
        panic!("expected original position range")
    };
    assert_eq!(
        (path, *offset, dims.as_slice()),
        (&windows[key].0, windows[key].1, &[1, 4, 2][..])
    );
    let pixels = (0..154)
        .map(|i| (i as f32 - 50.) * 0.25)
        .collect::<Vec<_>>();
    let input = Tensor::from_f32(&[2, 1, 7, 11], &pixels).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    let table = [[0., 1.], [10., 20.], [100., 200.], [1000., 2000.]];
    let mut expected = Vec::new();
    for image in pixels.chunks_exact(77) {
        for r in 0..3 {
            for c in 0..5 {
                let [x, y] = table[(r % 2) * 2 + c % 2];
                expected.extend([
                    x + image[(2 * r) * 11 + 2 * c],
                    y - 0.5 * image[(2 * r + 1) * 11 + 2 * c + 1],
                ]);
            }
        }
    }
    assert_eq!(out[0].shape, [2, 15, 2]);
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 raster offsets and periodic positions",
    );
}
