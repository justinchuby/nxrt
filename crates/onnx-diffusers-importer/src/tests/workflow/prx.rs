use super::*;
fn weights(dir: &Path, bottleneck: bool, resolution: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            let mut layer = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            if bottleneck {
                layer("img_in.0", &[6, 8], true);
                layer("img_in.1", &[16, 6], true);
            } else {
                layer("img_in", &[16, 8], true);
            }
            layer("time_in.in_layer", &[16, 256], true);
            layer("time_in.out_layer", &[16, 16], true);
            layer("txt_in", &[16, 10], true);
            if resolution {
                layer("resolution_embedder.mlp.in_layer", &[16, 256], true);
                layer("resolution_embedder.mlp.out_layer", &[16, 16], true);
            }
            for i in 0..2 {
                let n = format!("blocks.{i}");
                for (key, out) in [("img_qkv_proj", 48), ("txt_kv_proj", 32), ("to_out.0", 16)] {
                    layer(&format!("{n}.attention.{key}"), &[out, 16], false);
                }
                for key in ["q", "k", "added_k"] {
                    layer(&format!("{n}.attention.norm_{key}"), &[8], false);
                }
                for key in ["gate", "up"] {
                    layer(&format!("{n}.{key}_proj"), &[40, 16], false);
                }
                layer(&format!("{n}.down_proj"), &[16, 40], false);
                layer(&format!("{n}.modulation.lin"), &[96, 16], true);
            }
            layer("final_layer.adaLN_modulation.1", &[32, 16], true);
            layer("final_layer.linear", &[8, 16], true);
        },
    );
}

// Diffusers 0fe91f03 CPU. The input projection and resolution conditioning
// vary independently. A rectangular two-channel raster exposes patch order.
#[test]
fn prx_prefix_visibility_and_resolution() -> Result<()> {
    let mut comparisons = References::default();
    let references: [[f32; 48]; 4] = [
        [
            0.227525, -0.123946, 0.452062, 0.078876, 0.705043, 0.354383, -1.172277, -1.534498,
            -1.150883, -1.659404, -1.011748, -1.673816, 0.776514, -0.213927, 0.135638, -1.080761,
            0.243988, -1.06837, -0.692275, -1.602577, -0.667297, -1.175652, -0.676046, -1.235536,
            -1.040998, 1.037299, -1.390811, 0.8891, -1.761549, 0.60654, 1.418123, -0.24316,
            1.574746, 0.057617, 1.594707, 0.414317, -1.835561, 0.739952, -0.530635, 0.991256,
            -0.755821, 0.914156, 1.448094, 0.1007, 1.000187, -0.939226, 1.13271, -0.82381,
        ],
        [
            -0.398192, -0.407305, -0.426078, -0.502624, -0.435724, -0.590533, 1.006849, 0.615214,
            0.983606, 0.679393, 0.944246, 0.709858, -0.483576, -0.844214, -0.278428, -0.346023,
            -0.318238, -0.421495, 0.95535, 0.865079, 1.039098, 0.490752, 1.046631, 0.576427,
            0.172365, -0.470419, 0.250572, -0.341365, 0.322844, -0.198745, -1.272492, -0.490975,
            -1.243056, -0.584478, -1.202492, -0.672603, 0.48857, -0.306123, -0.066277, -0.603184,
            -0.00045, -0.525734, -1.23695, -0.939382, -1.161712, -0.385865, -1.143008, -0.459031,
        ],
        [
            0.219608, -0.21215, 0.331828, -0.09242, 0.436769, 0.066699, -1.092384, -1.997746,
            -0.984668, -2.111773, -0.798842, -2.107894, 0.337193, -0.497271, 0.212439, -0.887959,
            0.232403, -0.907655, -0.751161, -1.814957, -0.761792, -1.402896, -0.757298, -1.426584,
            -0.562805, 0.794477, -0.71727, 0.620034, -0.924113, 0.404942, 2.019279, -0.239819,
            1.973393, 0.005961, 1.819564, 0.263711, 0.1014, 0.735735, 0.50118, 0.685146, 0.552362,
            0.629902, 1.241071, 0.013026, 1.345344, -0.554513, 1.273405, -0.465858,
        ],
        [
            0.003445, 0.585195, -0.08226, 0.444698, -0.164173, 0.292385, 0.970904, 0.294983,
            0.95436, 0.472942, 0.90669, 0.621349, -0.247836, 0.019269, 0.114839, 0.642841,
            0.046587, 0.54234, 1.025276, 0.934284, 1.062382, 0.199475, 1.065867, 0.354809,
            -0.651067, -0.723832, -0.461267, -0.616305, -0.269412, -0.484088, -1.06595, 0.211911,
            -1.135871, 0.073869, -1.184928, -0.076549, -0.268382, -0.543106, -0.856063, -0.972666,
            -0.716589, -0.883595, -1.20205, -0.339897, -0.901799, 0.323544, -0.956542, 0.228893,
        ],
    ];
    for (index, expected) in references.into_iter().enumerate() {
        let bottleneck = index % 2 == 1;
        let resolution = index >= 2;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"PRXTransformer2DModel","in_channels":2,"hidden_size":16,"num_heads":2,"depth":2,"mlp_ratio":2.5,"patch_size":2,"context_in_dim":10,"axes_dim":[4,4],"theta":256,"time_factor":1000.0,"time_max_period":10000,"bottleneck_size":bottleneck.then_some(6),"resolution_embeds":resolution});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, bottleneck, resolution);
        let build = |rows| {
            import_prx(
                &dir,
                FlowGeometry {
                    batch: 1,
                    rows,
                    columns: 3,
                    text_tokens: 3,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(0).is_err());
        let mut engine = package(root.path(), build(2)?.into_transformer()?)?;
        let mut caption = values(30);
        let mask = if bottleneck { [1., 0., 1.] } else { [1.; 3] };
        for replay in 0..=usize::from(bottleneck) {
            if replay > 0 {
                caption[10..20].fill(4.5);
            }
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "hidden_states",
                Tensor::from_slice_f32(&values(48), &[1, 2, 4, 6])?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&caption, &[1, 3, 10])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[0.25], &[1])?)
            .with_input("attention_mask", Tensor::from_slice_f32(&mask, &[1, 3])?);
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), &[1, 2, 4, 6]);
            comparisons.compare(
                &y.to_vec_f32()?,
                &expected,
                5e-5,
                format_args!("{index} {replay}"),
            );
        }
        cfg["resolution_embeds"] = json!(!resolution);
        write(root.path(), "transformer/config.json", cfg.clone());
        assert!(build(2).is_err());
        cfg["resolution_embeds"] = json!(resolution);
        cfg["bottleneck_size"] = json!(7);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(2).is_err());
    }
    comparisons.finish()
}
