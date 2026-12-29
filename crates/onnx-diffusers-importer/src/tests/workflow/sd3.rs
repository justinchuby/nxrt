use super::*;
pub(super) fn snapshot(dual: bool, dtype: &str, out: usize) -> TempDir {
    snapshot_dims(dual, dtype, out, 10, 6)
}
pub(super) fn snapshot_dims(
    dual: bool,
    dtype: &str,
    out: usize,
    joint: usize,
    pooled: usize,
) -> TempDir {
    let root = tempdir().unwrap();
    let mut cfg = json!({"_class_name":"SD3Transformer2DModel","sample_size":8,"patch_size":2,"in_channels":2,"out_channels":out,
 "num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"joint_attention_dim":joint,"caption_projection_dim":16,
 "pooled_projection_dim":pooled,"pos_embed_max_size":5});
    if dual {
        cfg["dual_attention_layers"] = json!([0]);
        cfg["qk_norm"] = json!("rms_norm");
    }
    write(root.path(), "transformer/config.json", cfg);
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        dtype,
        distinct_weights,
        |tensor| {
            tensor("pos_embed.pos_embed", &[1, 25, 16]);
            if dual {
                for n in ["0.attn", "0.attn2", "1.attn"] {
                    for key in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
                        if n.ends_with("attn2") && key.contains("added") {
                            continue;
                        }
                        tensor(&format!("transformer_blocks.{n}.{key}.weight"), &[8]);
                    }
                }
            }
            tensor("pos_embed.proj.weight", &[16, 2, 2, 2]);
            tensor("pos_embed.proj.bias", &[16]);
            let mut linear = |n: &str, i, o| {
                tensor(&format!("{n}.weight"), &[o, i]);
                tensor(&format!("{n}.bias"), &[o]);
            };
            for (key, width) in [("timestep", 256), ("text", pooled)] {
                linear(
                    &format!("time_text_embed.{key}_embedder.linear_1"),
                    width,
                    16,
                );
                linear(&format!("time_text_embed.{key}_embedder.linear_2"), 16, 16);
            }
            linear("context_embedder", joint, 16);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                let extra = dual && i == 0;
                linear(
                    &format!("{n}.norm1.linear"),
                    16,
                    if extra { 144 } else { 96 },
                );
                linear(
                    &format!("{n}.norm1_context.linear"),
                    16,
                    if i == 0 { 96 } else { 32 },
                );
                for a in ["attn", "attn2"] {
                    if !extra && a == "attn2" {
                        continue;
                    }
                    for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                        linear(&format!("{n}.{a}.{key}"), 16, 16);
                    }
                }
                for key in ["add_q_proj", "add_k_proj", "add_v_proj"] {
                    linear(&format!("{n}.attn.{key}"), 16, 16);
                }
                if i == 0 {
                    linear(&format!("{n}.attn.to_add_out"), 16, 16);
                }
                for key in ["ff", "ff_context"] {
                    if i == 1 && key == "ff_context" {
                        continue;
                    }
                    linear(&format!("{n}.{key}.net.0.proj"), 16, 64);
                    linear(&format!("{n}.{key}.net.2"), 64, 16);
                }
            }
            linear("norm_out.linear", 16, 32);
            linear("proj_out", 16, 4 * out);
        },
    );
    root
}

// Diffusers 0fe91f0 CPU. A 5x5 stored grid exercises asymmetric center
// crops in both orientations. SD3.5 adds RMS Q/K and a parallel image path.
#[test]
fn native_sd3_rectangular_positions_and_dual_attention() -> Result<()> {
    let mut comparisons = References::default();
    for (dual, h, reference) in [
        (
            false,
            4,
            [
                -0.557323, 0.58674, -1.370711, 0.567027, -1.617381, 0.719103, 0.310462, -0.853112,
                1.443288, -0.02549, 1.106327, 0.659868, 0.232455, -0.013569, -0.304829, 0.548667,
                -1.165514, 0.922534, -0.882778, -1.184805, -0.026298, -0.888906, 0.832639,
                -0.261282,
            ],
        ),
        (
            false,
            6,
            [
                -0.491617, 0.563051, -1.350839, 0.535325, 0.23303, -0.875138, 1.431146, -0.019675,
                0.296332, -0.160087, -0.135497, 0.273405, -1.074727, -0.848265, -0.103948,
                -1.132169, 0.112395, -0.09847, 0.178481, -0.152944, -0.859655, -0.461662,
                -0.701226, -0.606828,
            ],
        ),
        (
            true,
            4,
            [
                -0.283361, 0.650048, -1.105625, 0.688834, -1.3457, 0.821605, -0.154128, -1.278016,
                1.038357, -0.51941, 0.765509, 0.06193, 0.200571, 0.071728, -0.056186, 0.558898,
                -0.938622, 0.972831, -1.169671, -1.470957, -0.441967, -1.369482, 0.482144,
                -0.698071,
            ],
        ),
        (
            true,
            6,
            [
                -0.310043, 0.634996, -1.147712, 0.668649, -0.125281, -1.209329, 1.118651,
                -0.472522, 0.217943, -0.1058, -0.074325, 0.423048, -1.206344, -1.16772, -0.43477,
                -1.411765, 0.170586, -0.02985, 0.236774, -0.040931, -1.121054, -1.003776,
                -1.020892, -1.167479,
            ],
        ),
    ] {
        let w = 24 / h;
        for dtype in ["F32", "BF16"] {
            let root = snapshot(dual, dtype, 1);
            let dir = root.path().join("transformer");
            let build = |rows| {
                import_sd3(
                    &dir,
                    FlowGeometry {
                        batch: 1,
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
            assert_eq!(
                model
                    .graph
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == "Attention")
                    .count(),
                if dual { 3 } else { 2 }
            );
            assert!(
                !model
                    .graph
                    .nodes()
                    .values()
                    .any(|n| n.op_type == "RotaryEmbedding")
            );
            if dtype == "BF16" {
                assert!(model.graph.initializers().values().any(|w| matches!(
                    w,
                    nxrt_ir::WeightRef::Unresolved {
                        dtype: nxrt_ir::DataType::BFloat16,
                        ..
                    }
                )));
            }
            let mut engine = package(root.path(), model.into_transformer()?)?;
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&values(48), &[1, 2, h as i64, w as i64])?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
            )
            .with_input(
                "pooled_projections",
                Tensor::from_slice_f32(&values(6), &[1, 6])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[73.5], &[1])?);
            let y = engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(y.len(), reference.len());
            comparisons.compare(
                &y,
                &reference,
                2e-5,
                format_args!("{dtype} dual {dual} height {h}"),
            );
            assert!(build(6).is_err());
            let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
            for (k, v) in [
                ("dual_attention_layers", json!([0, 0])),
                ("dual_attention_layers", json!([2])),
                ("qk_norm", json!("unknown")),
                ("caption_projection_dim", json!(12)),
                ("pos_embed_max_size", json!(4)),
            ] {
                let mut changed = cfg.clone();
                changed[k] = v;
                write(&dir, "config.json", changed);
                assert!(build(h / 2).is_err(), "{k}");
            }
        }
    }
    comparisons.finish()
}
