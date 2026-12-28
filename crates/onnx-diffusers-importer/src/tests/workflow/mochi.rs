use super::*;
use refiners::{TensorWriter, linear};

fn weights(t: &mut TensorWriter<'_>) {
    t("pos_frequencies", &[3, 2, 4]);
    t("patch_embed.proj.weight", &[16, 2, 2, 2]);
    t("patch_embed.proj.bias", &[16]);
    linear(t, "time_embed.timestep_embedder.linear_1", 8, 16);
    linear(t, "time_embed.timestep_embedder.linear_2", 16, 16);
    linear(t, "time_embed.pooler.to_q", 16, 16);
    linear(t, "time_embed.pooler.to_kv", 16, 32);
    linear(t, "time_embed.pooler.to_out", 16, 16);
    linear(t, "time_embed.caption_proj", 16, 12);
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        linear(t, &format!("{n}.norm1.linear"), 16, 64);
        if i == 0 {
            linear(t, &format!("{n}.norm1_context.linear"), 16, 48);
            linear(t, &format!("{n}.attn1.to_add_out"), 16, 12);
            t(&format!("{n}.ff_context.net.0.proj.weight"), &[64, 12]);
            t(&format!("{n}.ff_context.net.2.weight"), &[12, 32]);
        } else {
            linear(t, &format!("{n}.norm1_context.linear_1"), 16, 12);
        }
        for k in ["q", "k", "v"] {
            t(&format!("{n}.attn1.to_{k}.weight"), &[16, 16]);
            t(&format!("{n}.attn1.add_{k}_proj.weight"), &[16, 12]);
        }
        for k in ["q", "k", "added_q", "added_k"] {
            t(&format!("{n}.attn1.norm_{k}.weight"), &[8]);
        }
        linear(t, &format!("{n}.attn1.to_out.0"), 16, 16);
        t(&format!("{n}.ff.net.0.proj.weight"), &[84, 16]);
        t(&format!("{n}.ff.net.2.weight"), &[16, 42]);
    }
    linear(t, "norm_out.linear", 16, 32);
    linear(t, "proj_out", 16, 8);
}

// Diffusers 0fe91f03 CPU. Two videos with different prompt lengths,
// including left padding, interior gaps and a completely empty caption.
#[test]
fn learned_per_head_phases_and_masked_caption_packing() -> Result<()> {
    let references: [[f32; 192]; 2] = [
        [
            -0.127522, -0.853645, -0.141469, -0.843537, -0.001506, -0.978532, 0.26034, 0.314362,
            0.370676, 0.130617, 0.423755, 0.130063, 0.138313, -1.007993, 0.087462, -0.776369,
            0.085754, -0.819329, 0.462561, 0.315258, 0.36239, 0.386725, 0.400602, 0.361964,
            -0.010407, -1.005, -0.029327, -1.067544, 0.246056, -0.992994, 0.443043, 0.121843,
            0.470133, 0.107374, 0.38904, 0.201873, 0.085127, -0.840724, -0.131462, -0.857807,
            -0.141759, -0.842626, 0.417262, 0.35417, 0.256648, 0.312087, 0.370773, 0.129251,
            -0.770976, -0.110284, -0.663133, -0.065997, -0.749552, -0.088343, -0.063215, -0.926812,
            -0.176019, -0.745924, -0.107571, -0.797146, -0.921021, -0.179377, -1.008334, -0.208087,
            -1.088771, -0.166547, 0.11267, -0.881204, 0.070086, -1.005389, 0.087012, -1.005813,
            -0.790897, -0.059815, -0.879946, 0.011846, -0.807827, -0.203309, -0.099078, -0.799394,
            -0.076907, -0.799658, -0.015794, -0.776618, -1.12517, -0.145229, -0.769993, -0.102756,
            -0.663817, -0.065186, 0.095628, -1.001837, -0.065027, -0.925961, -0.176968, -0.745765,
            -0.117445, -0.934631, 0.024699, -1.022015, -0.000261, -1.068664, 0.195798, 0.393473,
            0.314568, 0.205453, 0.353807, 0.175193, 0.11652, -0.871694, 0.098925, -0.911026,
            0.089108, -0.953295, 0.283355, 0.508764, 0.320077, 0.467834, 0.358035, 0.438967,
            -0.014253, -1.090559, 0.095646, -1.248538, 0.268745, -1.165953, 0.373909, 0.162955,
            0.400524, 0.113698, 0.357575, 0.255352, 0.034688, -0.916766, -0.121036, -0.940586,
            0.024527, -1.024068, 0.262073, 0.483302, 0.192739, 0.39329, 0.314145, 0.204632,
            -0.583358, -0.2641, -0.457353, -0.253208, -0.526197, -0.208118, -0.047839, -0.792639,
            -0.11224, -0.640632, -0.094454, -0.640508, -0.783563, -0.355754, -0.844126, -0.314892,
            -0.916694, -0.277989, 0.095804, -0.908665, 0.103117, -0.904014, 0.128288, -0.899376,
            -0.568766, -0.181692, -0.596981, -0.162565, -0.581649, -0.315537, -0.07993, -0.644969,
            -0.025582, -0.654481, 0.018552, -0.627527, -0.678478, -0.315622, -0.580979, -0.260227,
            -0.456283, -0.252759, -0.043975, -0.790073, -0.048342, -0.791324, -0.112382, -0.63947,
        ],
        [
            -0.114299, -0.686634, -0.140631, -0.68819, -0.00069, -0.817387, 0.239469, 0.269531,
            0.340277, 0.089678, 0.393815, 0.090359, 0.158407, -0.851012, 0.114399, -0.669342,
            0.109686, -0.699208, 0.434088, 0.259556, 0.335244, 0.342598, 0.369274, 0.319692,
            -0.011191, -0.841551, -0.028299, -0.890538, 0.245077, -0.835165, 0.410032, 0.081512,
            0.434743, 0.069981, 0.366198, 0.14606, 0.107431, -0.717091, -0.114036, -0.685827,
            -0.140218, -0.687271, 0.384985, 0.312851, 0.238732, 0.269387, 0.341139, 0.089007,
            -0.753449, -0.10829, -0.642968, -0.049217, -0.72398, -0.087583, -0.157794, -0.89748,
            -0.270124, -0.713896, -0.193643, -0.769832, -0.902598, -0.180928, -0.974491, -0.220996,
            -1.040992, -0.181553, 0.025784, -0.888981, 0.009552, -0.98695, 0.017563, -0.980854,
            -0.759398, -0.057157, -0.839968, 0.007463, -0.789438, -0.207207, -0.189625, -0.768809,
            -0.172157, -0.767622, -0.084716, -0.780915, -1.077203, -0.159706, -0.753656, -0.108156,
            -0.643001, -0.04978, 0.025388, -0.979065, -0.157882, -0.897016, -0.270311, -0.71323,
            -0.090633, -0.971756, 0.040139, -1.092336, 0.023427, -1.132826, 0.248806, 0.37932,
            0.34623, 0.178304, 0.384715, 0.156716, 0.145886, -0.957249, 0.133283, -0.994358,
            0.13117, -1.036668, 0.335959, 0.482535, 0.37418, 0.447448, 0.415094, 0.426762,
            0.011541, -1.157425, 0.117089, -1.339392, 0.29448, -1.230859, 0.410363, 0.147271,
            0.434135, 0.098006, 0.404549, 0.227662, 0.063793, -0.967606, -0.093078, -0.973643,
            0.039373, -1.09335, 0.324667, 0.453981, 0.244032, 0.378272, 0.342916, 0.177463,
            -0.631524, -0.284586, -0.466845, -0.264041, -0.548963, -0.223641, -0.009504, -0.841183,
            -0.075752, -0.653062, -0.048428, -0.665388, -0.788286, -0.386167, -0.862849, -0.343761,
            -0.947347, -0.310275, 0.138543, -0.914825, 0.153614, -0.92405, 0.188743, -0.93014,
            -0.596446, -0.198718, -0.611906, -0.176614, -0.600437, -0.333807, -0.028188, -0.675117,
            0.032343, -0.671942, 0.065221, -0.648909, -0.710018, -0.337058, -0.633984, -0.278512,
            -0.468857, -0.261696, -0.010743, -0.824377, -0.010694, -0.843775, -0.075215, -0.654116,
        ],
    ];
    let root = tempdir()?;
    let dir = root.path().join("transformer");
    let cfg = json!({"_class_name":"MochiTransformer3DModel","patch_size":2,"num_attention_heads":2,"attention_head_dim":8,"num_layers":2,"in_channels":2,"out_channels":2,"pooled_projection_dim":12,"qk_norm":"rms_norm","text_embed_dim":16,"time_embed_dim":8,"activation_fn":"swiglu","max_sequence_length":4});
    write(&dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F16",
        distinct_weights,
        |t| weights(t),
    );
    let build = || {
        import_mochi(
            &dir,
            VideoGeometry {
                batch: 2,
                extent: [2, 4, 6],
                text_tokens: 4,
            },
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let graph = build()?;
    let nodes = graph.graph.nodes();
    assert_eq!(
        nodes.values().filter(|n| n.op_type == "Attention").count(),
        3
    );
    assert_eq!(
        nodes
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .count(),
        4
    );
    // One packed destination per caption row, independent of hidden width.
    let scatter = nodes.values().find(|n| n.op_type == "ScatterND").unwrap();
    let shape = graph.graph.value(scatter.inputs()[1].unwrap()).shape();
    assert_eq!(shape, &[nxrt_ir::Dim::Static(8), nxrt_ir::Dim::Static(1)]);
    let mut engine = package(root.path(), graph.into_transformer()?)?;
    for (case, expected) in references.into_iter().enumerate() {
        let mask = if case == 0 {
            vec![1, 1, 0, 0, 0, 1, 0, 1]
        } else {
            vec![0, 0, 0, 0, 1, 1, 1, 1]
        };
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(192), &[2, 2, 2, 4, 6])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(128), &[2, 4, 16])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_raw_bytes(mask, &[2, 4], nxrt_ir::DataType::Bool)?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[25., 250.], &[2])?);
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[2, 2, 2, 4, 6]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
    }
    for (key, v) in [
        ("max_sequence_length", json!(3)),
        ("patch_size", json!(3)),
        ("pooled_projection_dim", json!(10)),
        ("qk_norm", json!("layer_norm")),
    ] {
        let mut bad = cfg.clone();
        bad[key] = v;
        write(&dir, "config.json", bad);
        assert!(build().is_err(), "{key}");
    }
    Ok(())
}
