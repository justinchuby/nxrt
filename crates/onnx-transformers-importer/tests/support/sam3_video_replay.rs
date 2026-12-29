use super::*;
use nxrt_engine::pipeline::frame_bank::{
    EncodedTrackingFrameRequest, FrameBankSlots, FrameHistoryKind, FrameMaskProjector,
};
use nxrt_engine::pipeline::frame_bank::{
    ExternalMaskFrameInitializer, FrameBankRuntime, FrameDetector, FrameHistory,
    FrameMemoryEncoder, FramePromptEncoder, FramePropagation, FrameUpdatePlan, FrameUpdateRuntime,
    PreparedTrackingFrame, PropagatedFrameUpdate, PyramidFrameDetector, TrackingFrameRequest,
    TrackingFrameRuntime, TrackingFrameVision,
};
use nxrt_preprocess::{
    image::{ImagePreprocessor, ImageTensorData},
    video_input::{SampledVideo, VideoStreamInfo},
};
use nxrt_session::{
    ExecutionProviderOrder,
    state::{BundleOwner, InvocationSession, StateHandle, StateValue},
};
use onnx_transformers_importer::{
    ImportedSam3TrackerVideoComponents, ImportedSam3TrackerVideoExternalMaskComponents,
    ImportedSam3VideoParent, Sam3VideoFrameObservation, Sam3VideoFrameState,
    Sam3VideoPreparedUpdate, Sam3VideoTrackPrediction,
    import_sam3_tracker_video_external_mask_components, import_sam3_video_parent,
};
use onnx_transformers_importer::{Sam3VideoFramePlan, finish_sam3_video_results};
use std::{collections::BTreeMap, num::NonZeroUsize};

pub(super) fn check(root: &Path, mut config: serde_json::Value, mut tensors: Vec<SourceTensor>) {
    let path = root.join("video_replay");
    fs::create_dir(&path).unwrap();
    let (backbone, vision_weights) = vision_fixture();
    tensors.extend(vision_weights);
    config["vision_config"] = json!({
        "model_type":"sam3_vision_model",
        "backbone_config":backbone,
        "fpn_hidden_size":8,
        "backbone_feature_sizes":[[8,8],[4,4],[2,2]]
    });
    config["num_maskmem"] = json!(3);
    config["max_object_pointers_in_encoder"] = json!(3);
    config["memory_encoder_hidden_size"] = json!(8);
    config["memory_encoder_output_channels"] = json!(4);
    config["mask_downsampler_embed_dim"] = json!(8);
    config["mask_downsampler_stride"] = json!(16);
    config["mask_downsampler_total_stride"] = json!(16);
    config["mask_downsampler_kernel_size"] = json!(1);
    config["mask_downsampler_padding"] = json!(0);
    config["memory_fuser_num_layers"] = json!(0);
    config["enable_occlusion_spatial_embedding"] = json!(false);
    config["memory_attention_hidden_size"] = json!(8);
    config["memory_attention_num_layers"] = json!(1);
    config["memory_attention_rope_feat_sizes"] = json!([2, 2]);
    config["memory_attention_feed_forward_hidden_size"] = json!(8);
    config["enable_temporal_pos_encoding_for_object_pointers"] = json!(false);

    for t in &mut tensors {
        if t.name == "mask_decoder.pred_obj_score_head.proj_out.bias" {
            t.bytes.copy_from_slice(&1f32.to_le_bytes());
        }
        if matches!(
            t.name.as_str(),
            "mask_decoder.output_hypernetworks_mlps.0.proj_in.weight"
                | "mask_decoder.output_hypernetworks_mlps.0.layers.0.weight"
                | "mask_decoder.output_hypernetworks_mlps.0.proj_out.weight"
        ) {
            t.bytes[..4].copy_from_slice(&1f32.to_le_bytes());
        }
    }
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let matrix = |out: usize, input: usize, diagonal: f32| {
        let mut values = vec![0.; out * input];
        for i in 0..out.min(input) {
            values[i * (input + 1)] = diagonal;
        }
        values
    };
    let mut affine = |name: &str, shape: &[usize], diagonal: f32| {
        let mut weight = matrix(shape[0], shape[1], diagonal);
        weight.resize(shape.iter().product(), 0.);
        add(&format!("{name}.weight"), shape, &weight);
        add(&format!("{name}.bias"), &[shape[0]], &vec![0.; shape[0]]);
    };
    for name in ["proj_in", "layers.0", "proj_out"] {
        affine(&format!("object_pointer_proj.{name}"), &[8, 8], 1.);
    }
    affine(
        "memory_encoder.mask_downsampler.layers.0.conv",
        &[256, 1, 1, 1],
        1.,
    );
    affine(
        "memory_encoder.mask_downsampler.final_conv",
        &[8, 256, 1, 1],
        0.125,
    );
    affine("memory_encoder.feature_projection", &[8, 8, 1, 1], 1.);
    affine("memory_encoder.projection", &[4, 8, 1, 1], 1.);
    for (attention, cross) in [("self_attn", false), ("cross_attn_image", true)] {
        for role in ["q", "k", "v", "o"] {
            let width = if cross && matches!(role, "k" | "v") {
                4
            } else {
                8
            };
            let gain = if cross && matches!(role, "v" | "o") {
                1.
            } else {
                0.
            };
            affine(
                &format!("memory_attention.layers.0.{attention}.{role}_proj"),
                &[8, width],
                gain,
            );
        }
    }
    for layer in ["linear1", "linear2"] {
        affine(&format!("memory_attention.layers.0.{layer}"), &[8, 8], 0.);
    }
    affine("mask_downsample", &[1, 1, 4, 4], 1.);
    for (layer, shape) in [
        ("conv1", &[4, 1, 2, 2][..]),
        ("conv2", &[16, 4, 2, 2]),
        ("conv3", &[8, 16, 1, 1]),
    ] {
        affine(&format!("prompt_encoder.mask_embed.{layer}"), shape, 0.);
    }
    for (layer, width) in [("layer_norm1", 4), ("layer_norm2", 16)] {
        let name = format!("prompt_encoder.mask_embed.{layer}");
        add(&format!("{name}.weight"), &[width], &vec![1.; width]);
        add(&format!("{name}.bias"), &[width], &vec![0.; width]);
    }
    for name in [
        "memory_attention.layers.0.layer_norm1",
        "memory_attention.layers.0.layer_norm2",
        "memory_attention.layers.0.layer_norm3",
        "memory_attention.layer_norm",
    ] {
        add(&format!("{name}.weight"), &[8], &[1.; 8]);
        add(&format!("{name}.bias"), &[8], &[0.; 8]);
    }
    add(
        "memory_encoder.mask_downsampler.layers.0.layer_norm.weight",
        &[256],
        &[1.; 256],
    );
    add(
        "memory_encoder.mask_downsampler.layers.0.layer_norm.bias",
        &[256],
        &[0.; 256],
    );
    add("no_object_pointer", &[1, 8], &[0.; 8]);
    add(
        "memory_temporal_positional_encoding",
        &[3, 1, 1, 4],
        &[0.125; 12],
    );
    write_checkpoint(&path, &config, &tensors, true);

    let options = ImportOptions::default();
    let admission = Arc::new(Admission::default());
    let vision = import_sam3_tracker_video_vision_checkpoint(&path, admission.clone(), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(vision.image_shape, [3, 4, 4]);
    let path = root.join("wrapped_video_replay");
    fs::create_dir(&path).unwrap();
    for weight in &mut tensors {
        weight.name = if let Some(role) = weight.name.strip_prefix("vision_encoder.neck.") {
            format!("tracker_neck.{role}")
        } else if weight.name.starts_with("vision_encoder.backbone.") {
            format!("detector_model.{}", weight.name)
        } else {
            format!("tracker_model.{}", weight.name)
        };
    }
    tensors.extend(
        tensors
            .iter()
            .filter_map(|weight| {
                let role = weight.name.strip_prefix("tracker_neck.")?;
                let mut unused = weight.clone();
                unused.name = format!("detector_model.vision_encoder.neck.{role}");
                unused.bytes.fill(0);
                Some(unused)
            })
            .collect::<Vec<_>>(),
    );
    let (mut detector_config, mut detector_tensors) = detector_head_fixture();
    add_sam3_detector_text(&mut detector_config, &mut detector_tensors);
    detector_config["vision_config"] = config["vision_config"].clone();
    detector_config["mask_decoder_config"]["num_upsampling_stages"] = json!(2);
    for stage in 0..2 {
        for (role, shape) in [
            (format!("conv_layers.{stage}.weight"), vec![8, 8, 3, 3]),
            (format!("conv_layers.{stage}.bias"), vec![8]),
            (format!("norms.{stage}.weight"), vec![8]),
            (format!("norms.{stage}.bias"), vec![8]),
        ] {
            detector_tensors.push(SourceTensor {
                name: format!("mask_decoder.pixel_decoder.{role}"),
                dtype: "F32",
                bytes: vec![0; 4 * shape.iter().product::<usize>()],
                shape,
            });
        }
    }
    tensors.extend(detector_tensors.into_iter().map(|mut tensor| {
        tensor.name = format!("detector_model.{}", tensor.name);
        tensor
    }));
    let config = json!({
        "model_type": "sam3_video",
        "architectures": ["Sam3VideoModel"],
        "low_res_mask_size": 8,
        "detector_config": detector_config,
        "tracker_config": config,
    });
    write_checkpoint(&path, &config, &tensors, true);
    fs::write(
        path.join("processor_config.json"),
        json!({
            "processor_class": "Sam3VideoProcessor",
            "image_processor": {
                "image_processor_type": "Sam3ImageProcessor",
                "size": {"height": 4, "width": 4},
                "rescale_factor": 1. / 128.,
                "image_mean": [0., 0., 0.],
                "image_std": [1., 1., 1.],
            }
        })
        .to_string(),
    )
    .unwrap();
    const BANK_CAPACITY: usize = 4;
    let ImportedSam3VideoParent {
        frame_program: program,
        prompt,
        detector_vision,
        detector_head: detector,
        detection_filter: filter,
        tracker,
        external_mask: composed_external,
        planner: policy,
    } = import_sam3_video_parent(
        &path,
        admission.clone(),
        NonZeroUsize::new(BANK_CAPACITY).unwrap(),
        Sam3TrackerSparsePrompts::Points,
        false,
        options,
    )
    .unwrap_or_else(|error| panic!("{error:#}"));
    let preprocessor = ImagePreprocessor::from_input_and_program(&[1, 3, 4, 4], &program).unwrap();
    let projection = policy
        .build_output_mask_projection(options.graph_limits)
        .unwrap();
    let mut projector = FrameMaskProjector::new(
        session(projection, Arc::new(WeightStore::new()), "none"),
        NonZeroUsize::new(70).unwrap(),
    )
    .unwrap();
    let size = [NonZeroUsize::new(5).unwrap(), NonZeroUsize::new(7).unwrap()];
    let empty = Tensor::zeros(DataType::Float32, vec![0, 1, 8, 8]).unwrap();
    let empty = projector.project(&empty, size).unwrap();
    assert_eq!(empty.shape, [0, 1, 5, 7]);
    assert_eq!(empty.dtype, DataType::Bool);
    let oversized = Tensor::zeros(DataType::Float32, vec![3, 1, 8, 8]).unwrap();
    let error = projector
        .project(&oversized, size)
        .expect_err("combined output budget must reject three masks");
    assert!(error.to_string().contains("70-pixel output budget"));
    let mut complete_output =
        |plan: &Sam3VideoFramePlan, visible: BTreeMap<usize, Vec<f32>>, size| {
            let scores = plan.output_scores().collect::<Vec<_>>();
            assert!(
                visible
                    .keys()
                    .copied()
                    .eq(scores.iter().map(|row| row.object_id))
            );
            let logits = visible
                .values()
                .flat_map(|row| row.iter().copied())
                .collect::<Vec<_>>();
            let logits = Tensor::from_f32(&[scores.len(), 1, 8, 8], &logits)?;
            let binary = projector.project(&logits, size)?;
            let mut bytes = binary.try_as_host_bytes()?.to_vec();
            let regions = finish_sam3_video_results(size, &mut bytes, &scores)?;
            Ok::<_, anyhow::Error>((visible, regions, bytes))
        };
    let skip_levels = detector.skip_levels;
    let detector = FrameDetector::new(session(detector.graph, detector.weights, "none")).unwrap();
    assert!(
        detector_vision
            .weights
            .named_initializer("detector_model.vision_encoder.neck.fpn_layers.0.proj2.bias")
            .is_some()
    );
    assert!(
        detector_vision
            .weights
            .named_initializer("tracker_neck.fpn_layers.0.proj2.bias")
            .is_none()
    );
    let detector = PyramidFrameDetector::new(
        session(detector_vision.graph, detector_vision.weights, "none"),
        detector,
        skip_levels,
    )
    .unwrap();
    let mut prompt_encoder = FramePromptEncoder::new(
        session(prompt.graph, prompt.weights, "none"),
        "pooler_output",
    )
    .unwrap();
    let error = prompt_encoder
        .encode(7, &[1, 2], &[true])
        .err()
        .expect("misaligned token keep mask must be rejected");
    assert!(error.to_string().contains("2 token IDs and 1 keep flags"));
    let prompt = prompt_encoder.encode(7, &[1, 2], &[true, false]).unwrap();
    let second = prompt_encoder.encode(2, &[0, 2], &[true, true]).unwrap();
    assert_eq!(prompt.as_prompt().mask.as_bytes(), [1, 0]);
    assert_eq!(second.as_prompt().mask.as_bytes(), [1, 1]);
    let ImportedSam3TrackerVideoComponents {
        vision: parent_vision,
        initial_masks: initial,
        propagation_masks: masks,
        readout,
        predicted_memory: entry,
        attention,
        attention_without_pointers,
        pointer_packing: packing,
        reader,
        writer,
        selector,
        ..
    } = tracker;
    assert!(
        parent_vision
            .weights
            .named_initializer("tracker_neck.fpn_layers.0.proj2.bias")
            .is_some()
    );
    assert!(
        parent_vision
            .weights
            .named_initializer("detector_model.vision_encoder.neck.fpn_layers.0.proj2.bias")
            .is_none()
    );
    let ImportedSam3TrackerVideoExternalMaskComponents {
        prepare: external,
        pointer_decoder: external_masks,
        pointer_gate: gate,
    } = import_sam3_tracker_video_external_mask_components(&path, admission.clone(), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(writer.graph.inputs().len(), 5);
    assert_eq!(writer.graph.outputs().len(), 1);
    let mut invalid = config;
    invalid["tracker_config"]["auto_map"] = json!({"AutoModel":"custom.Tracker"});
    fs::write(path.join("config.json"), invalid.to_string()).unwrap();
    let error = import_sam3_tracker_frame_selector(&path, options)
        .err()
        .expect("custom nested tracker config must be rejected");
    assert!(format!("{error:#}").contains("auto_map"), "{error:#}");
    let owner = BundleOwner::new();
    let native = |graph, weights| {
        InvocationSession::new(
            quality::checked(graph),
            weights,
            ExecutionProviderOrder::new(crate::cpu_for_test("none")),
            &[("prior_frames", owner.clone())],
        )
        .unwrap_or_else(|e| panic!("{e:#}"))
    };
    let seed_fields = || {
        vec![
            (
                "features",
                Tensor::zeros(DataType::BFloat16, vec![BANK_CAPACITY, 4, 1, 4]).unwrap(),
            ),
            (
                "positions",
                Tensor::zeros(DataType::Float32, vec![BANK_CAPACITY, 4, 1, 4]).unwrap(),
            ),
            (
                "pointers",
                Tensor::zeros(DataType::Float32, vec![BANK_CAPACITY, 1, 8]).unwrap(),
            ),
        ]
    };
    #[derive(Clone)]
    struct History {
        policy: Sam3VideoFrameState,
        slots: FrameBankSlots,
    }
    impl History {
        fn placements(
            &self,
            object: usize,
        ) -> anyhow::Result<(Vec<Sam3TrackerStoredFrame>, Vec<Sam3TrackerStoredFrame>)> {
            let mut conditioning = Vec::new();
            let mut tracked = Vec::new();
            for entry in self.slots.object_history(object) {
                let frame = Sam3TrackerStoredFrame {
                    frame: entry.frame,
                    slot: i64::try_from(entry.slot)?,
                };
                match entry.kind {
                    FrameHistoryKind::Conditioning => conditioning.push(frame),
                    FrameHistoryKind::Tracked => tracked.push(frame),
                }
            }
            Ok((conditioning, tracked))
        }
    }
    const SEED_BYTES: usize = BANK_CAPACITY * (4 * 4 * (2 + 4) + 8 * 4);
    let error = FrameBankRuntime::new_zeroed(
        native(reader.graph.clone(), reader.weights.clone()),
        native(writer.graph.clone(), writer.weights.clone()),
        NonZeroUsize::MIN,
        NonZeroUsize::new(SEED_BYTES - 1).unwrap(),
        (),
    )
    .err()
    .expect("one byte below the combined seed must fail");
    assert!(
        error
            .to_string()
            .contains(&format!("seed needs {SEED_BYTES} bytes")),
        "{error:#}"
    );
    let mut bank = FrameBankRuntime::new_zeroed(
        native(reader.graph.clone(), reader.weights.clone()),
        native(writer.graph.clone(), writer.weights.clone()),
        NonZeroUsize::MIN,
        NonZeroUsize::new(SEED_BYTES).unwrap(),
        History {
            policy: Sam3VideoFrameState::default(),
            slots: FrameBankSlots::new(NonZeroUsize::new(BANK_CAPACITY).unwrap()),
        },
    )
    .unwrap();
    let update = FrameUpdateRuntime::new(
        FramePropagation::new(
            session(packing.graph.clone(), packing.weights.clone(), "none"),
            session(attention.graph.clone(), attention.weights.clone(), "none"),
            session(
                attention_without_pointers.graph.clone(),
                attention_without_pointers.weights.clone(),
                "none",
            ),
            session(masks.graph.clone(), masks.weights.clone(), "none"),
            session(readout.graph.clone(), readout.weights.clone(), "none"),
        )
        .unwrap(),
        FrameMemoryEncoder::new(session(entry.graph.clone(), entry.weights.clone(), "none"))
            .unwrap(),
        ExternalMaskFrameInitializer::new(
            session(
                composed_external.graph.clone(),
                composed_external.weights.clone(),
                "none",
            ),
            session(entry.graph.clone(), entry.weights.clone(), "none"),
        )
        .unwrap(),
    );
    let mut writer = native(writer.graph, writer.weights);
    let mut reader = native(reader.graph, reader.weights);
    let seed = writer
        .initial_fields("prior_frames", seed_fields())
        .unwrap();
    let mut initial_masks = session(initial.graph, initial.weights, "none");
    let mut vision_session = session(vision.graph, vision.weights, "none");
    let frame_vision = TrackingFrameVision::new(
        session(parent_vision.graph, parent_vision.weights, "none"),
        detector,
    )
    .unwrap();
    let mut driver = TrackingFrameRuntime::new(frame_vision, update);
    let mut masks = session(masks.graph, masks.weights, "none");
    let mut readout = session(readout.graph, readout.weights, "none");
    let mut external = session(external.graph, external.weights, "none");
    assert!(
        composed_external
            .graph
            .topological_order()
            .unwrap()
            .into_iter()
            .all(|id| composed_external.graph.node(id).op_type != "ConvTranspose")
    );
    let mut composed_external = session(composed_external.graph, composed_external.weights, "none");
    let mut external_masks = session(external_masks.graph, external_masks.weights, "none");
    let mut gate = session(gate.graph, gate.weights, "none");
    let mut entry = session(entry.graph, entry.weights, "none");
    let mut attention = session(attention.graph, attention.weights, "none");
    let mut spatial_attention = session(
        attention_without_pointers.graph,
        attention_without_pointers.weights,
        "none",
    );
    let mut packing = session(packing.graph, packing.weights, "none");

    let points = Tensor::from_f32(&[1, 1, 1, 2], &[0., 0.]).unwrap();
    let labels = Tensor::from_i64(&[1, 1, 1], &[1]).unwrap();
    struct Committed {
        bank: StateValue,
        conditioning: Vec<Sam3TrackerStoredFrame>,
        tracked: Vec<Sam3TrackerStoredFrame>,
    }
    let state = StateHandle::new(Committed {
        bank: seed,
        conditioning: Vec::new(),
        tracked: Vec::new(),
    });
    let mut first_memory: Option<Tensor> = None;
    for (ordinal, frame) in [0, 1, 4].into_iter().enumerate() {
        let prior = state.pin().unwrap();
        let committed = prior.get();
        let rgb = (0..35)
            .flat_map(|pixel| [(64 + ordinal * 32 + pixel * 3) as u8, 17, 237])
            .collect::<Vec<_>>();
        let prepared = preprocessor
            .preprocess_sampled_video_frames(SampledVideo {
                info: VideoStreamInfo {
                    width: 7,
                    height: 5,
                    fps: 24.,
                    frame_count: 5,
                },
                indices: vec![frame as u32],
                frames: vec![rgb],
            })
            .unwrap();
        let original = prepared.tensor("original_sizes").unwrap();
        let ImageTensorData::Int64(hw) = &original.data else {
            panic!("expected original frame dimensions as Int64 [height, width]");
        };
        assert_eq!(hw, &[5, 7]);
        let [height, width]: [i64; 2] = hw.as_slice().try_into().unwrap();
        let original_size =
            [height, width].map(|n| NonZeroUsize::new(usize::try_from(n).unwrap()).unwrap());
        let prepared = prepared.tensor("pixel_values").unwrap();
        assert_eq!(prepared.shape, [1, 3, 4, 4]);
        let ImageTensorData::Fp32(nchw) = &prepared.data else {
            panic!("expected Float32 normalized frame");
        };
        let pixels = Tensor::from_f32(&[1, 3, 4, 4], nchw).unwrap();
        let prompts = [prompt.as_prompt(), second.as_prompt()];
        let standalone = vision_session.run(&[("pixel_values", &pixels)]).unwrap();
        let [fine, middle, coarse, vision, vision_pos] = standalone.as_slice() else {
            panic!("expected three maps and two raster outputs");
        };
        let assert_prepared = |prepared: &PreparedTrackingFrame| {
            let raw = prepared.propagation_input();
            let actual = [
                raw.fine_features,
                raw.middle_features,
                prepared.image_embeddings(),
                raw.vision_features,
                raw.vision_positions,
            ];
            for (actual, expected) in actual.into_iter().zip(&standalone) {
                assert_eq!(actual.shape, expected.shape);
                assert_eq!(actual.as_bytes(), expected.as_bytes());
            }
        };
        let decoded = if frame == 0 {
            let mut feeds = decoder_feeds(coarse, fine, middle).to_vec();
            feeds.extend([("input_points", &points), ("input_labels", &labels)]);
            initial_masks.run(&feeds).unwrap()
        } else {
            let plan = selector
                .select(
                    frame,
                    false,
                    None,
                    &committed.conditioning,
                    &committed.tracked,
                )
                .unwrap();
            let indices = |data: &[i64]| Tensor::from_i64(&[data.len()], data).unwrap();
            let history = reader
                .invoke(
                    &[
                        ("read_slots", &indices(&plan.read_slots)),
                        ("relative_offsets", &indices(&plan.relative_offsets)),
                        ("read_pointer_slots", &indices(&plan.read_pointer_slots)),
                    ],
                    &[("prior_frames", &committed.bank)],
                )
                .unwrap();
            assert_eq!(plan.read_slots, [0]);
            assert_eq!(plan.read_pointer_slots, [0]);
            let memory = history.tensor("memory_features").unwrap();
            assert_eq!(
                &memory.as_bytes()[..32],
                first_memory.as_ref().unwrap().as_bytes()
            );
            let packed = packing
                .run(&[("frame_pointers", history.tensor("frame_pointers").unwrap())])
                .unwrap();
            let positions = history.tensor("memory_positions").unwrap();
            let mut condition = |features| {
                attention
                    .run(&[
                        ("vision_features", vision),
                        ("vision_positions", vision_pos),
                        ("memory_features", features),
                        ("memory_positions", positions),
                        ("object_pointers", &packed[0]),
                        ("pointer_positions", &packed[1]),
                    ])
                    .unwrap()
            };
            let conditioned = condition(memory);
            if frame == 1 {
                let reverse = selector
                    .select(
                        frame,
                        true,
                        None,
                        &committed.conditioning,
                        &committed.tracked,
                    )
                    .unwrap();
                assert_eq!(reverse.read_slots, [0]);
                assert!(reverse.read_pointer_slots.is_empty());
                let spatial = spatial_attention
                    .run(&[
                        ("vision_features", vision),
                        ("vision_positions", vision_pos),
                        ("memory_features", memory),
                        ("memory_positions", positions),
                    ])
                    .unwrap();
                assert_eq!(spatial[0].shape, conditioned[0].shape);
                assert!(spatial[0].to_vec_f32().iter().all(|x| x.is_finite()));
                assert_ne!(spatial[0].as_bytes(), conditioned[0].as_bytes());
            }
            let zero = Tensor::zeros(DataType::BFloat16, memory.shape.to_vec()).unwrap();
            let without_spatial_memory = condition(&zero);
            assert!(
                conditioned[0]
                    .to_vec_f32()
                    .iter()
                    .zip(without_spatial_memory[0].to_vec_f32())
                    .any(|(&x, y)| (x - y).abs() > 1e-3)
            );
            let decoded = masks
                .run(&decoder_feeds(&conditioned[0], fine, middle))
                .unwrap();
            let ablated = masks
                .run(&decoder_feeds(&without_spatial_memory[0], fine, middle))
                .unwrap();
            assert!(
                decoded[0]
                    .to_vec_f32()
                    .iter()
                    .zip(ablated[0].to_vec_f32())
                    .any(|(&x, y)| (x - y).abs() > 1e-5),
                "frame {frame}: committed spatial memory must affect mask logits"
            );
            decoded
        };
        let mut selected = readout
            .run(&[
                ("mask_logits", &decoded[0]),
                ("iou_scores", &decoded[1]),
                ("mask_tokens", &decoded[2]),
                ("object_score_logits", &decoded[3]),
            ])
            .unwrap();
        assert_eq!(selected[0].shape, [1, 1, 8, 8]);
        assert!(selected[0].to_vec_f32().iter().any(|&x| x > 0.));
        if frame == 0 {
            let external_mask = Tensor::from_f32(&[1, 1, 4, 4], &[1.; 16]).unwrap();
            let supplied = external.run(&[("input_masks", &external_mask)]).unwrap();
            let mut feeds = decoder_feeds(coarse, fine, middle).to_vec();
            feeds.push(("input_masks", &supplied[4]));
            let candidate = external_masks.run(&feeds).unwrap();
            let pointer = readout
                .run(&[
                    ("mask_logits", &candidate[0]),
                    ("iou_scores", &candidate[1]),
                    ("mask_tokens", &candidate[2]),
                    ("object_score_logits", &candidate[3]),
                ])
                .unwrap();
            let gated = gate
                .run(&[
                    ("decoded_object_pointer", &pointer[2]),
                    ("object_score_logits", &supplied[3]),
                ])
                .unwrap();
            assert_eq!(gated[0].as_bytes(), pointer[2].as_bytes());
            assert!(pointer[2].to_vec_f32().iter().any(|&x| x != 0.));
            let empty_mask = Tensor::zeros(DataType::Float32, vec![1, 1, 4, 4]).unwrap();
            let empty_override = external.run(&[("input_masks", &empty_mask)]).unwrap();
            let absent = gate
                .run(&[
                    ("decoded_object_pointer", &pointer[2]),
                    ("object_score_logits", &empty_override[3]),
                ])
                .unwrap();
            assert_eq!(absent[0].to_vec_f32(), [0.; 8]);
            assert_eq!(supplied[1].to_vec_f32(), [10.; 16]);
            let mut run_composed = |mask: &Tensor| {
                let mut feeds = decoder_feeds(coarse, fine, middle).to_vec();
                feeds.push(("input_masks", mask));
                composed_external.run(&feeds).unwrap()
            };
            let present = run_composed(&external_mask);
            let empty = run_composed(&empty_mask);
            for (actual, expected) in [(&present, &supplied), (&empty, &empty_override)] {
                for (actual, expected) in actual[..4].iter().zip(&expected[..4]) {
                    assert_eq!(actual.shape, expected.shape);
                    assert_eq!(actual.as_bytes(), expected.as_bytes());
                }
            }
            assert_eq!(present[4].as_bytes(), gated[0].as_bytes());
            assert_eq!(empty[4].as_bytes(), absent[0].as_bytes());
            selected = vec![present[0].clone(), present[1].clone(), present[4].clone()];
        }
        let memory_mask = if frame == 0 {
            &selected[1]
        } else {
            &selected[0]
        };
        let encoded = entry
            .run(&[("vision_features", vision), ("mask_logits", memory_mask)])
            .unwrap();
        assert_eq!(encoded[0].shape, [4, 1, 4]);
        assert!(decoded[3].to_vec_f32()[0] > 0.);
        let driver_prior = bank.pin().unwrap();
        let stored = Sam3TrackerStoredFrame {
            frame,
            slot: ordinal as i64,
        };
        let expected_slot = usize::from(frame != 0);
        let before_reuse = (frame == 4).then(|| {
            assert_eq!(driver_prior.get().metadata().slots.slot(0, 1), Some(1));
            bank.read(&driver_prior, &[1], &[0], &[1]).unwrap()
        });
        let (result, (visible, regions, binary)) = if frame == 0 {
            // Lossless encoding of the first staged 7x5 RGB frame.
            let png = [
                137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0, 0,
                5, 8, 2, 0, 0, 0, 6, 248, 97, 143, 0, 0, 0, 96, 73, 68, 65, 84, 120, 156, 13, 200,
                225, 6, 131, 80, 0, 128, 209, 251, 10, 223, 27, 141, 17, 49, 198, 136, 24, 17, 35,
                98, 140, 17, 17, 17, 35, 70, 140, 17, 17, 35, 122, 187, 239, 29, 118, 207, 207, 19,
                14, 120, 196, 4, 83, 60, 225, 25, 47, 24, 50, 204, 241, 138, 5, 150, 120, 195, 42,
                110, 141, 119, 124, 224, 19, 27, 108, 177, 139, 219, 227, 128, 47, 28, 241, 141,
                19, 126, 226, 126, 113, 198, 5, 87, 252, 225, 134, 59, 254, 1, 67, 203, 50, 116,
                83, 173, 125, 134, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
            ];
            let error = driver
                .run_encoded(
                    &mut bank,
                    &preprocessor,
                    EncodedTrackingFrameRequest {
                        expected_version: driver_prior.version(),
                        image: &png[..20],
                        prompts: &prompts,
                        histories: vec![],
                    },
                    |_, _, _, _| -> anyhow::Result<(_, ())> {
                        panic!("invalid frame must not reach policy")
                    },
                )
                .err()
                .expect("truncated PNG must fail before execution");
            assert!(
                error
                    .to_string()
                    .contains("preprocess the encoded tracking frame")
            );
            assert_eq!(bank.pin().unwrap().version(), driver_prior.version());
            let repeated = [prompt.as_prompt(), prompt.as_prompt()];
            let error = driver
                .run(
                    &mut bank,
                    TrackingFrameRequest {
                        expected_version: driver_prior.version(),
                        pixels: &pixels,
                        prompts: &repeated,
                        histories: vec![],
                    },
                    |_, _, _| -> anyhow::Result<(_, ())> {
                        panic!("invalid prompts must not reach policy")
                    },
                )
                .err()
                .expect("duplicate prompt IDs must fail before execution");
            assert!(error.to_string().contains("duplicate detector prompt ID 7"));
            assert_eq!(bank.pin().unwrap().version(), driver_prior.version());
            driver
                .run_encoded(
                    &mut bank,
                    &preprocessor,
                    EncodedTrackingFrameRequest {
                        expected_version: driver_prior.version(),
                        image: &png,
                        prompts: &prompts,
                        histories: vec![],
                    },
                    |prior, prepared_frame, predictions, source_size| {
                        assert_eq!(source_size, original_size);
                        assert_prepared(prepared_frame);
                        let detected = &prepared_frame.detections;
                        assert_eq!(
                            detected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                            [7, 2]
                        );
                        let pixels = policy.association_pixels([8, 8]).unwrap();
                        let detector_rows = detected
                            .iter()
                            .map(|(id, output)| {
                                assert_eq!(output.mask_logits.shape, [1, 2, 8, 8]);
                                (
                                    *id,
                                    output.class_logits.to_vec_f32(),
                                    output.presence_logits.to_vec_f32()[0],
                                    output.mask_logits.to_vec_f32(),
                                )
                            })
                            .collect::<Vec<_>>();
                        let inputs = detector_rows
                            .iter()
                            .map(|(id, class, presence, masks)| {
                                onnx_transformers_importer::Sam3VideoPromptDetections {
                                    prompt_id: *id,
                                    class_logits: class,
                                    presence_logit: *presence,
                                    mask_logits: masks,
                                }
                            })
                            .collect::<Vec<_>>();
                        let detections = filter.select_prompts(&inputs, pixels)?;
                        assert_eq!(
                            detections
                                .iter()
                                .map(|row| (row.detection.prompt_id, row.query))
                                .collect::<Vec<_>>(),
                            [(7, 0), (2, 0)]
                        );
                        // This trajectory admits the second prompt on a later frame.
                        let detections = std::slice::from_ref(&detections[0].detection);
                        assert!(predictions.is_empty());
                        assert_eq!(prior.slots.object_history(0).len(), 0);
                        let Sam3VideoPreparedUpdate {
                            plan: first,
                            memory,
                            initialization,
                            visible,
                        } = policy.prepare_update(
                            &prior.policy,
                            Sam3VideoFrameObservation {
                                index: frame,
                                reverse: false,
                                streaming: true,
                                mask_shape: [8, 8],
                                detections,
                                predictions: &[],
                            },
                        )?;
                        assert_eq!(first.update.new_objects.len(), 1);
                        assert_eq!(first.update.new_objects[0].object_id, 0);
                        assert!(memory.object_ids.is_empty());
                        let mut slots = prior.slots.clone();
                        let external_masks = initialization
                            .into_iter()
                            .map(|(object, mask)| {
                                let slot = slots.place(
                                    object.object_id,
                                    frame,
                                    FrameHistoryKind::Conditioning,
                                )?;
                                assert_eq!(slot as i64, stored.slot);
                                Ok(prepared_frame
                                    .external_update(slot, Tensor::from_f32(&[1, 1, 8, 8], &mask)?))
                            })
                            .collect::<anyhow::Result<Vec<_>>>()?;
                        let visible = complete_output(&first, visible, original_size)?;
                        Ok((
                            FrameUpdatePlan {
                                propagated: vec![],
                                external_masks,
                                metadata: History {
                                    policy: first.next,
                                    slots,
                                },
                            },
                            visible,
                        ))
                    },
                )
                .unwrap()
        } else {
            let history = driver_prior.get().metadata();
            let selections = history
                .policy
                .select_histories(&selector, frame, false, None, |object| {
                    history.placements(object)
                })
                .unwrap();
            let new_prompts = [second.as_prompt()];
            let request = || TrackingFrameRequest {
                expected_version: driver_prior.version(),
                pixels: &pixels,
                prompts: if frame == 4 { &new_prompts } else { &[] },
                histories: selections
                    .iter()
                    .map(|(_, selection)| FrameHistory {
                        slots: &selection.read_slots,
                        relative_offsets: &selection.relative_offsets,
                        pointer_slots: &selection.read_pointer_slots,
                        normalized_pointer_offsets: selection
                            .normalized_temporal_offsets
                            .as_deref(),
                    })
                    .collect(),
            };
            let mut attempt = |force_bad_slot, bank: &mut FrameBankRuntime<History>| {
                driver.run(bank, request(), |metadata, prepared, predictions| {
                    assert_prepared(prepared);
                    let raw = &predictions[0];
                    let raw_mask = &raw.selected_mask_logits;
                    let [1, 1, height, width] = raw_mask.shape.as_slice() else {
                        panic!("expected a single selected tracker mask");
                    };
                    assert!(metadata.policy.active_objects().eq([(0, 7)]));
                    let mask_logits = raw_mask.to_vec_f32();
                    let tracks = [Sam3VideoTrackPrediction {
                        object_id: selections[0].0,
                        mask_logits: &mask_logits,
                        score_logit: raw.object_score_logits.to_vec_f32()[0],
                    }];
                    let detector_masks;
                    let selected_detections;
                    let detections = if frame == 4 {
                        let [(prompt_id, output)] = prepared.detections.as_slice() else {
                            panic!("expected a detector result for the second prompt");
                        };
                        assert_eq!(*prompt_id, 2);
                        assert_eq!(output.mask_logits.shape, [1, 2, 8, 8]);
                        detector_masks = output.mask_logits.to_vec_f32();
                        selected_detections = filter.select_for_prompt(
                            *prompt_id,
                            &output.class_logits.to_vec_f32(),
                            output.presence_logits.to_vec_f32()[0],
                            &detector_masks,
                            policy.association_pixels([*height, *width])?,
                        )?;
                        assert_eq!(selected_detections.len(), 1);
                        std::slice::from_ref(&selected_detections[0].detection)
                    } else {
                        assert!(prepared.detections.is_empty());
                        &[]
                    };
                    let Sam3VideoPreparedUpdate {
                        plan: policy_frame,
                        memory,
                        initialization,
                        visible,
                    } = policy.prepare_update(
                        &metadata.policy,
                        Sam3VideoFrameObservation {
                            index: frame,
                            reverse: false,
                            streaming: true,
                            mask_shape: [*height, *width],
                            detections,
                            predictions: &tracks,
                        },
                    )?;
                    assert_eq!(
                        policy_frame.update.new_objects.len(),
                        usize::from(frame == 4)
                    );
                    assert!(policy_frame.removed.is_empty());
                    let visible = complete_output(&policy_frame, visible, original_size)?;
                    assert_eq!(memory.object_ids, [0]);
                    assert!(memory.reconditioned.is_empty());
                    let mut next = metadata.clone();
                    let cutoff = selector.forward_stream_eviction_cutoff(frame);
                    next.slots
                        .evict_tracked_before(memory.object_ids[0], cutoff);
                    let slot =
                        next.slots
                            .place(memory.object_ids[0], frame, FrameHistoryKind::Tracked)?;
                    assert_eq!(slot, expected_slot);
                    let external_masks = initialization
                        .into_iter()
                        .map(|(object, mask)| {
                            assert_eq!((object.object_id, object.prompt_id), (1, 2));
                            let slot = next.slots.place(
                                object.object_id,
                                frame,
                                FrameHistoryKind::Conditioning,
                            )?;
                            assert_eq!(slot, 2);
                            Ok(prepared.external_update(
                                slot,
                                Tensor::from_f32(&[1, 1, *height, *width], &mask)?,
                            ))
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    next.policy = policy_frame.next;
                    Ok((
                        FrameUpdatePlan {
                            propagated: vec![PropagatedFrameUpdate {
                                prediction_index: 0,
                                slot: if force_bad_slot && frame == 1 {
                                    BANK_CAPACITY
                                } else {
                                    slot
                                },
                                mask_logits: Tensor::from_f32(
                                    &raw_mask.shape,
                                    &memory.mask_logits,
                                )?,
                                object_score_logits: Tensor::from_f32(
                                    &[1, 1],
                                    &memory.object_score_logits,
                                )?,
                            }],
                            external_masks: external_masks
                                .into_iter()
                                .map(|mut update| {
                                    if force_bad_slot {
                                        update.slot = BANK_CAPACITY;
                                    }
                                    update
                                })
                                .collect(),
                            metadata: next,
                        },
                        visible,
                    ))
                })
            };
            if frame == 1 || frame == 4 {
                let error = attempt(true, &mut bank)
                    .err()
                    .expect("an out-of-range write must fail");
                assert!(format!("{error:#}").contains(&format!("slot {BANK_CAPACITY}")));
                let unchanged = bank.pin().unwrap();
                assert_eq!(unchanged.version(), driver_prior.version());
                assert_eq!(
                    unchanged
                        .get()
                        .metadata()
                        .slots
                        .object_history(0)
                        .collect::<Vec<_>>(),
                    driver_prior
                        .get()
                        .metadata()
                        .slots
                        .object_history(0)
                        .collect::<Vec<_>>()
                );
                assert_eq!(unchanged.get().metadata().slots.slot(0, frame), None);
                if frame == 4 {
                    assert_eq!(unchanged.get().metadata().slots.slot(0, 1), Some(1));
                    assert_eq!(unchanged.get().metadata().slots.slot(1, frame), None);
                }
            }
            attempt(false, &mut bank).unwrap()
        };
        let version = result.initialized.version;
        assert_eq!(
            version.version().epoch(),
            driver_prior.version().epoch() + 1
        );
        assert_eq!(
            version.get().metadata().slots.slot(0, frame),
            Some(expected_slot)
        );
        assert_eq!(
            version.get().metadata().slots.object_history(0).len(),
            1 + expected_slot
        );
        assert_eq!(
            version
                .get()
                .metadata()
                .slots
                .object_history(0)
                .next()
                .unwrap()
                .kind,
            FrameHistoryKind::Conditioning
        );
        assert_eq!(version.get().metadata().slots.slot(0, 0), Some(0));
        if let Some(before) = before_reuse {
            assert_eq!(version.get().metadata().slots.slot(0, 1), None);
            let after = bank.read(&driver_prior, &[1], &[0], &[1]).unwrap();
            assert_eq!(before.features.as_bytes(), after.features.as_bytes());
            assert_eq!(before.positions.as_bytes(), after.positions.as_bytes());
            assert_eq!(before.pointers.as_bytes(), after.pointers.as_bytes());
        }
        let expected_objects = if frame == 4 { 2 } else { 1 };
        assert_eq!(visible.len(), expected_objects);
        let expected_visible = if frame == 0 {
            vec![4.; 64]
        } else {
            selected[0].to_vec_f32()
        };
        assert_eq!(visible[&0], expected_visible);
        assert_eq!(binary.len(), 35 * expected_objects);
        assert_eq!(regions.len(), expected_objects);
        assert_eq!(
            (
                regions[0].object_id,
                regions[0].prompt_id,
                regions[0].mask_row
            ),
            (0, 7, 0)
        );
        let admitted = (1. / (1. + (-8f32.sqrt()).exp())) * (1. / (1. + (-2f32).exp()));
        assert!((regions[0].score - admitted).abs() < 1e-6);
        if frame == 0 {
            assert_eq!(binary, [1; 35]);
            assert_eq!(regions[0].box_xyxy, [0, 0, 6, 4]);
        }
        if frame == 4 {
            assert_eq!(version.get().metadata().slots.slot(1, frame), Some(2));
            let history = version.get().metadata();
            let selected = history
                .policy
                .select_histories(&selector, frame + 1, false, None, |object| {
                    history.placements(object)
                })
                .unwrap();
            assert_eq!(
                selected
                    .iter()
                    .map(|(object, _)| *object)
                    .collect::<Vec<_>>(),
                [0, 1]
            );
            assert_eq!(selected[0].1.read_slots, [0, 1]);
            assert_eq!(selected[1].1.read_slots, [2]);
            assert_eq!(selected[1].1.read_pointer_slots, [2]);
            let aliased =
                history
                    .policy
                    .select_histories(&selector, frame + 1, false, None, |_| history.placements(0));
            assert!(
                aliased
                    .unwrap_err()
                    .to_string()
                    .contains("objects 0 and 1 share frame-bank slot")
            );
            let mut new_history = version.get().metadata().slots.object_history(1);
            let seed = new_history.next().unwrap();
            assert_eq!(
                (seed.frame, seed.slot, seed.kind),
                (4, 2, FrameHistoryKind::Conditioning)
            );
            assert_eq!(new_history.len(), 0);
            assert_eq!((regions[1].object_id, regions[1].prompt_id), (1, 2));
            assert_eq!(regions[1].box_xyxy, [0, 0, 6, 4]);
            assert!((regions[1].score - admitted).abs() < 1e-6);
            let seeded = &result.initialized.predictions[0];
            assert_eq!(seeded.slot, 2);
            assert_eq!(seeded.high_res_mask_logits.to_vec_f32(), [10.; 16]);
            let slot = bank.read(&version, &[2], &[0], &[2]).unwrap();
            assert_eq!(slot.pointers.as_bytes(), seeded.object_pointer.as_bytes());
        }
        let (mask, object_pointer) = if frame == 0 {
            let prediction = &result.initialized.predictions[0];
            (&prediction.high_res_mask_logits, &prediction.object_pointer)
        } else {
            let prediction = &result.propagated[0];
            (&prediction.high_res_mask_logits, &prediction.object_pointer)
        };
        assert_eq!(mask.as_bytes(), selected[1].as_bytes());
        assert_eq!(object_pointer.as_bytes(), selected[2].as_bytes());
        let actual_memory = bank
            .read(
                &version,
                &[expected_slot as i64],
                &[0],
                &[expected_slot as i64],
            )
            .unwrap();
        assert_eq!(actual_memory.features.as_bytes(), encoded[0].as_bytes());
        // The reader applies the learned temporal position when gathering.
        for (actual, expected) in actual_memory
            .positions
            .to_vec_f32()
            .iter()
            .zip(encoded[1].to_vec_f32())
        {
            assert_eq!(*actual, expected + 0.125);
        }
        assert_eq!(actual_memory.pointers.as_bytes(), selected[2].as_bytes());
        if frame == 4 {
            let next_frame = 7;
            let history = version.get().metadata();
            let histories = history
                .policy
                .select_histories(&selector, next_frame, false, None, |object| {
                    history.placements(object)
                })
                .unwrap();
            assert_eq!(histories[0].1.read_slots, [0]);
            assert_eq!(histories[1].1.read_slots, [2]);
            let request = TrackingFrameRequest {
                expected_version: version.version(),
                pixels: &pixels,
                prompts: &[],
                histories: histories
                    .iter()
                    .map(|(_, selection)| FrameHistory {
                        slots: &selection.read_slots,
                        relative_offsets: &selection.relative_offsets,
                        pointer_slots: &selection.read_pointer_slots,
                        normalized_pointer_offsets: selection
                            .normalized_temporal_offsets
                            .as_deref(),
                    })
                    .collect(),
            };
            let (continuation, slots) = driver
                .run(&mut bank, request, |prior, _, predictions| {
                    assert_eq!(predictions.len(), histories.len());
                    let masks = predictions
                        .iter()
                        .map(|prediction| prediction.selected_mask_logits.to_vec_f32())
                        .collect::<Vec<_>>();
                    let observations = histories
                        .iter()
                        .zip(predictions)
                        .zip(&masks)
                        .map(|(((id, _), prediction), mask)| Sam3VideoTrackPrediction {
                            object_id: *id,
                            mask_logits: mask,
                            score_logit: prediction.object_score_logits.to_vec_f32()[0],
                        })
                        .collect::<Vec<_>>();
                    let prepared = policy.prepare_update(
                        &prior.policy,
                        Sam3VideoFrameObservation {
                            index: next_frame,
                            reverse: false,
                            streaming: true,
                            mask_shape: [8, 8],
                            detections: &[],
                            predictions: &observations,
                        },
                    )?;
                    assert_eq!(prepared.memory.object_ids, [0, 1]);
                    assert!(prepared.initialization.is_empty());
                    let mut next = prior.clone();
                    let cutoff = selector.forward_stream_eviction_cutoff(next_frame);
                    let mut slots = Vec::new();
                    let mut propagated = Vec::new();
                    for (index, &id) in prepared.memory.object_ids.iter().enumerate() {
                        assert_eq!(id, histories[index].0);
                        next.slots.evict_tracked_before(id, cutoff);
                        let slot = next
                            .slots
                            .place(id, next_frame, FrameHistoryKind::Tracked)?;
                        let mask = &prepared.memory.mask_logits[index * 64..(index + 1) * 64];
                        propagated.push(PropagatedFrameUpdate {
                            prediction_index: index,
                            slot,
                            mask_logits: Tensor::from_f32(&[1, 1, 8, 8], mask)?,
                            object_score_logits: Tensor::from_f32(
                                &[1, 1],
                                &prepared.memory.object_score_logits[index..index + 1],
                            )?,
                        });
                        slots.push(slot);
                    }
                    next.policy = prepared.plan.next;
                    Ok((
                        FrameUpdatePlan {
                            propagated,
                            external_masks: vec![],
                            metadata: next,
                        },
                        slots,
                    ))
                })
                .unwrap();
            assert_eq!(slots, [1, 3]);
            let current = continuation.initialized.version;
            assert_eq!(current.version().epoch(), version.version().epoch() + 1);
            assert_eq!(current.get().metadata().slots.slot(0, frame), None);
            assert_eq!(current.get().metadata().slots.slot(1, frame), Some(2));
            let stale = driver
                .run(
                    &mut bank,
                    TrackingFrameRequest {
                        expected_version: version.version(),
                        pixels: &pixels,
                        prompts: &[],
                        histories: vec![],
                    },
                    |_, _, _| -> anyhow::Result<(_, ())> {
                        panic!("stale history must not reach frame policy")
                    },
                )
                .err()
                .expect("an older pinned history cannot start a new frame transaction");
            assert!(stale.to_string().contains("select histories again"));
            assert_eq!(bank.pin().unwrap().version(), current.version());
            for (object, (slot, prediction)) in
                slots.into_iter().zip(continuation.propagated).enumerate()
            {
                assert_eq!(
                    current.get().metadata().slots.slot(object, next_frame),
                    Some(slot)
                );
                let slot = i64::try_from(slot).unwrap();
                let stored = bank.read(&current, &[slot], &[0], &[slot]).unwrap();
                assert_eq!(
                    stored.pointers.as_bytes(),
                    prediction.object_pointer.as_bytes()
                );
            }
        }
        let write = |writer: &mut InvocationSession, slot, bank: &StateValue| {
            writer
                .invoke(
                    &[
                        ("write_slot", &Tensor::from_i64(&[1], &[slot]).unwrap()),
                        ("frame_features", &encoded[0]),
                        ("frame_positions", &encoded[1]),
                        ("frame_pointer", &selected[2]),
                    ],
                    &[("prior_frames", bank)],
                )
                .map_err(Box::new)
        };
        let ticket = state.reserve(prior.version()).unwrap();
        let update = write(&mut writer, stored.slot, &committed.bank).unwrap();
        let mut next = Committed {
            bank: update.state("next_frames").unwrap().clone(),
            conditioning: committed.conditioning.clone(),
            tracked: committed.tracked.clone(),
        };
        if frame == 0 {
            first_memory = Some(encoded[0].clone());
            next.conditioning.push(stored);
        } else {
            next.tracked.push(stored);
        }
        if frame == 1 {
            assert!(write(&mut writer, BANK_CAPACITY as i64, &next.bank).is_err());
            drop(ticket);
            let unchanged = state.pin().unwrap();
            assert_eq!(unchanged.version(), prior.version());
            assert!(unchanged.get().tracked.is_empty());
            assert!(std::ptr::eq(unchanged.get(), committed));
            state
                .reserve(prior.version())
                .unwrap()
                .publish(next)
                .unwrap();
        } else {
            ticket.publish(next).unwrap();
        }
        assert!(state.reserve(prior.version()).is_err());
    }
    assert_eq!(state.pin().unwrap().get().tracked.len(), 2);

    fn vision_fixture() -> (serde_json::Value, Vec<SourceTensor>) {
        let (mut config, mut tensors) = pyramid_fixture(
            "sam3_tracker_video",
            "Sam3TrackerVideoModel",
            "vision_encoder.backbone.",
            "vision_encoder.neck.",
        );
        let backbone = &mut config["vision_config"]["backbone_config"];
        backbone["image_size"] = json!(4);
        backbone["patch_size"] = json!(2);
        backbone["pretrain_image_size"] = json!(6);
        backbone["num_channels"] = json!(3);
        for tensor in &mut tensors {
            if tensor.name.ends_with("patch_embeddings.projection.weight") {
                tensor.shape = vec![4, 3, 2, 2];
                let mut coefficients = [0f32; 48];
                coefficients[0] = 1.;
                coefficients[12] = -1.;
                tensor.bytes = coefficients
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
            } else if tensor.name.ends_with(".proj1.weight") {
                let input = tensor.shape[1];
                let mut weights = vec![0_f32; 8 * input];
                weights[0] = 1.;
                if input > 1 {
                    weights[input + 1] = 1.;
                }
                tensor.shape[0] = 8;
                tensor.bytes = weights.into_iter().flat_map(f32::to_le_bytes).collect();
            } else if tensor.name.ends_with(".proj2.weight") {
                let mut weights = [0_f32; 8 * 8 * 9];
                weights[4] = 1.;
                weights[81 + 4] = 1.;
                tensor.shape = vec![8, 8, 3, 3];
                tensor.bytes = weights.into_iter().flat_map(f32::to_le_bytes).collect();
            } else if tensor.name.ends_with(".proj1.bias") || tensor.name.ends_with(".proj2.bias") {
                let mut bias = [0_f32; 8];
                if tensor.name.ends_with("fpn_layers.0.proj2.bias") {
                    bias[0] = 0.25;
                }
                tensor.shape = vec![8];
                tensor.bytes = bias.into_iter().flat_map(f32::to_le_bytes).collect();
            }
        }
        (backbone.take(), tensors)
    }

    fn decoder_feeds<'a>(
        image: &'a Tensor,
        fine: &'a Tensor,
        middle: &'a Tensor,
    ) -> [(&'static str, &'a Tensor); 3] {
        [
            ("image_embeddings", image),
            ("high_res_features.0", fine),
            ("high_res_features.1", middle),
        ]
    }
}
