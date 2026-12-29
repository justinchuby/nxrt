use super::*;

pub(super) fn snapshot(dtype: &str, out: usize) -> TempDir {
    snapshot_width(dtype, out, 10)
}
pub(super) fn snapshot_width(dtype: &str, out: usize, width: usize) -> TempDir {
    let root = tempdir().unwrap();
    write(
        root.path(),
        "transformer/config.json",
        json!({
        "_class_name":"AuraFlowTransformer2DModel","sample_size":8,"patch_size":2,"in_channels":2,"num_mmdit_layers":1,"num_single_dit_layers":1,
        "attention_head_dim":8,"num_attention_heads":2,"joint_attention_dim":width,"caption_projection_dim":16,"out_channels":out,"pos_embed_max_size":16
        }),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        dtype,
        distinct_weights,
        |tensor| {
            tensor("register_tokens", &[1, 8, 16]);
            tensor("pos_embed.pos_embed", &[1, 16, 16]);
            let mut linear = |n: &str, i, o, bias| {
                tensor(&format!("{n}.weight"), &[o, i]);
                if bias {
                    tensor(&format!("{n}.bias"), &[o]);
                }
            };
            linear("pos_embed.proj", 8, 16, true);
            linear("context_embedder", width, 16, false);
            linear("time_step_proj.linear_1", 256, 16, true);
            linear("time_step_proj.linear_2", 16, 16, true);
            for key in ["joint", "single"] {
                let n = format!("{key}_transformer_blocks.0");
                for layer in ["to_q", "to_k", "to_v", "to_out.0"] {
                    linear(&format!("{n}.attn.{layer}"), 16, 16, false);
                }
                if key == "joint" {
                    for layer in ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"] {
                        linear(&format!("{n}.attn.{layer}"), 16, 16, false);
                    }
                }
                for suffix in ["", "_context"] {
                    if key == "single" && !suffix.is_empty() {
                        continue;
                    }
                    linear(&format!("{n}.norm1{suffix}.linear"), 16, 96, false);
                    for layer in ["linear_1", "linear_2"] {
                        linear(&format!("{n}.ff{suffix}.{layer}"), 16, 256, false);
                    }
                    linear(&format!("{n}.ff{suffix}.out_projection"), 256, 16, false);
                }
            }
            linear("norm_out.linear", 16, 32, false);
            linear("proj_out", 16, 4 * out, false);
        },
    );
    root
}

// Diffusers 0fe91f0 CPU. The even position bank and odd patch count
// distinguish side/2 - count/2 from the SD3 crop (side - count)/2.
#[test]
fn native_auraflow_registers_and_patch_orientation() -> Result<()> {
    let mut comparisons = References::default();
    for (h, reference) in [
        (
            4,
            [
                1.127765, -1.500316, -1.335906, 1.764706, 0.307174, 4.798078, -2.068375, -1.737909,
                0.801558, -3.113143, 2.760397, -3.456701, -3.359673, -0.716303, -1.646785,
                -1.262845, -1.929128, -2.614206, -0.586025, 3.465191, 0.669173, 0.263348,
                -0.399433, 1.039806, 0.427656, -0.222295, 0.943443, 1.7814, 1.161998, 1.093311,
                -0.501644, -0.912638, 0.543115, -3.32272, 0.140727, -1.698388, -0.210893,
                -0.315201, -0.096005, -0.433111, -0.147107, 0.189301, 0.017787, 0.553341,
                -0.196632, 0.000784, 0.32769, -0.084199,
            ],
        ),
        (
            6,
            [
                1.233475, -1.331084, -1.138323, 2.022225, -1.947972, -1.77915, 0.82948, -3.492033,
                -1.312404, 0.058737, -1.674333, -2.291311, -0.348294, 1.377808, 0.127153, 1.353615,
                -3.836693, 2.038663, -1.922752, 1.194985, 0.79662, -1.465482, 3.969194, -0.546503,
                0.446706, -0.162433, 0.796789, 1.45468, -0.420977, -0.914253, 0.17853, -2.965507,
                -0.427504, -0.464147, -0.150105, -0.237504, -0.225622, 0.485021, 0.30934,
                -0.136627, 0.639861, 0.844671, 0.215897, 0.381705, -0.636047, -2.106404, 1.52034,
                -0.532211,
            ],
        ),
    ] {
        let w = 24 / h;
        for (batch, dtype) in [(1, "F32"), (2, "BF16")] {
            let root = snapshot(dtype, 1);
            let dir = root.path().join("transformer");
            let build = |rows| {
                import_auraflow(
                    &dir,
                    FlowGeometry {
                        batch,
                        text_tokens: 3,
                        rows,
                        columns: w / 2,
                    },
                    Limits::default(),
                    WeightLimits::default(),
                    dance::limits(),
                    Arc::new(Admission),
                )
            };
            let model = build(h / 2)?;
            let count = |op: &str| {
                model
                    .graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == op)
                    .count()
            };
            assert_eq!(count("Conv"), 1);
            assert_eq!(count("Attention"), 2);
            let mut engine = package(root.path(), model.into_transformer()?)?;
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(
                    &values(48 * batch),
                    &[batch as i64, 2, h as i64, w as i64],
                )?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30 * batch), &[batch as i64, 3, 10])?,
            )
            .with_input(
                "timestep",
                Tensor::from_slice_f32(&[0.43, 0.72][..batch], &[batch as i64])?,
            );
            let y = engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(y.len(), 24 * batch);
            comparisons.compare(
                &y,
                &reference[..y.len()],
                2e-5,
                format_args!("{dtype} height {h}"),
            );
            assert!(build(5).is_err());
            let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
            for (k, v) in [
                ("pos_embed_max_size", 15),
                ("caption_projection_dim", 10),
                ("num_mmdit_layers", 0),
                ("num_single_dit_layers", 2),
                ("in_channels", 3),
            ] {
                let mut changed = cfg.clone();
                changed[k] = json!(v);
                write(&dir, "config.json", changed);
                assert!(build(h / 2).is_err(), "{k}");
            }
        }
    }
    comparisons.finish()
}
