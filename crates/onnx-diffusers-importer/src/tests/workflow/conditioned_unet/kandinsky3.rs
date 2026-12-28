//! Diffusers 0fe91f03 eval. Use distinct_weights for every state_dict entry.
use super::*;

fn attention(t: &mut TensorWriter<'_>, name: &str, q: usize, kv: usize, d: usize) {
    for (key, input) in [("q", q), ("k", kv), ("v", kv), ("out.0", d)] {
        t(&format!("{name}.attention.to_{key}.weight"), &[d, input]);
    }
}
fn block(t: &mut TensorWriter<'_>, name: &str, d: usize, kv: usize) {
    for key in ["in_norm", "out_norm"] {
        linear(t, &format!("{name}.{key}.context_mlp.1"), 12, 2 * d);
    }
    attention(t, name, d, kv, d);
    t(&format!("{name}.feed_forward.0.weight"), &[4 * d, d, 1, 1]);
    t(&format!("{name}.feed_forward.2.weight"), &[d, 4 * d, 1, 1]);
}
fn residual(t: &mut TensorWriter<'_>, n: &str, i: usize, o: usize) {
    let h = i.max(o) / 2;
    for (j, (d, c, k)) in [(i, h, 1), (h, h, 3), (h, h, 3), (h, o, 1)]
        .into_iter()
        .enumerate()
    {
        let p = format!("{n}.resnet_blocks.{j}");
        linear(t, &format!("{p}.group_norm.context_mlp.1"), 12, 2 * d);
        pair(t, &format!("{p}.projection"), &[c, d, k, k]);
    }
    if i != o {
        pair(t, &format!("{n}.shortcut_projection"), &[o, i, 1, 1]);
    }
}
fn weights(t: &mut TensorWriter<'_>) {
    linear(t, "time_embedding.linear_1", 4, 12);
    linear(t, "time_embedding.linear_2", 12, 12);
    attention(t, "add_time_condition", 8, 8, 12);
    t("encoder_hid_proj.projection_linear.weight", &[8, 6]);
    pair(t, "encoder_hid_proj.projection_norm", &[8]);
    pair(t, "conv_in", &[4, 2, 3, 3]);
    pair(t, "conv_norm_out", &[4]);
    pair(t, "conv_out", &[2, 4, 3, 3]);
    // Explicit widths at entry, first attention, second attention and exit.
    for (n, [a, b, c, d], self_width) in [
        ("down_blocks.0", [4, 8, 8, 8], 0),
        ("down_blocks.1", [8, 8, 8, 8], 8),
        ("down_blocks.2", [8, 16, 16, 16], 8),
        ("down_blocks.3", [16, 16, 16, 16], 16),
        ("up_blocks.0", [16, 16, 16, 16], 16),
        ("up_blocks.1", [32, 32, 16, 8], 8),
        ("up_blocks.2", [16, 16, 8, 8], 8),
        ("up_blocks.3", [16, 16, 8, 4], 0),
    ] {
        residual(t, &format!("{n}.resnets_in.0"), a, b);
        residual(t, &format!("{n}.resnets_out.0"), b, c);
        residual(t, &format!("{n}.resnets_in.1"), c, c);
        residual(t, &format!("{n}.resnets_out.1"), c, d);
        if self_width != 0 {
            block(t, &format!("{n}.attentions.0"), self_width, self_width);
            block(t, &format!("{n}.attentions.1"), b, 8);
            block(t, &format!("{n}.attentions.2"), c, 8);
        }
    }
    for (j, c) in [8, 8, 16].into_iter().enumerate() {
        let n = format!("down_blocks.{j}.resnets_out.1");
        pair(t, &format!("{n}.shortcut_down_sample"), &[c, c, 2, 2]);
        pair(
            t,
            &format!("{n}.resnet_blocks.2.down_sample"),
            &[c / 2, c / 2, 2, 2],
        );
        let n = format!("up_blocks.{}.resnets_in.0", 3 - j);
        pair(t, &format!("{n}.shortcut_up_sample"), &[2 * c, 2 * c, 2, 2]);
        pair(t, &format!("{n}.resnet_blocks.1.up_sample"), &[c, c, 2, 2]);
    }
}

#[test]
fn pooled_condition_and_paired_sampling() -> Result<()> {
    let references: [[f32; 128]; 2] = [
        [
            -0.130308, -0.003865, -0.008959, -0.000339, -0.024489, -0.040401, -0.069069, -0.122933,
            -0.231416, -0.220498, -0.275692, -0.295579, -0.297064, -0.315438, -0.301512, -0.318041,
            -0.135721, -0.109645, -0.143367, -0.214387, -0.250037, -0.279887, -0.288439, -0.312669,
            -0.264579, -0.250983, -0.274094, -0.207111, -0.182972, -0.174051, -0.205818, -0.268664,
            -0.177968, -0.146571, -0.102053, -0.085819, -0.0824, -0.10744, -0.074676, -0.146495,
            -0.229132, -0.15125, -0.124827, -0.167552, -0.28449, -0.222684, -0.200199, -0.207761,
            -0.206781, -0.198189, -0.215376, -0.194679, -0.165261, -0.141785, -0.185952, -0.27545,
            -0.279344, -0.28939, -0.276883, -0.236014, -0.231551, -0.266677, -0.262025, -0.331213,
            -0.073955, -0.111604, -0.114767, -0.102151, -0.121257, -0.135229, -0.162418, -0.242642,
            -0.201986, -0.233149, -0.237871, -0.296374, -0.339695, -0.38502, -0.371869, -0.354414,
            -0.215926, -0.339471, -0.335388, -0.370849, -0.360075, -0.34228, -0.313002, -0.297743,
            -0.234548, -0.257809, -0.255049, -0.158308, -0.124544, -0.138537, -0.149581, -0.137856,
            -0.176381, -0.215562, -0.102957, -0.086684, -0.203002, -0.272307, -0.153379, -0.182899,
            -0.175577, -0.188801, -0.219074, -0.253376, -0.305916, -0.220007, -0.206795, -0.273453,
            -0.208487, -0.279989, -0.299, -0.239552, -0.186219, -0.186144, -0.254085, -0.291952,
            -0.277902, -0.331522, -0.319022, -0.300633, -0.309887, -0.347859, -0.304083, -0.288894,
        ],
        [
            -0.130126, -0.004954, -0.009686, -0.000372, -0.021127, -0.037408, -0.065576, -0.120976,
            -0.227372, -0.219587, -0.279354, -0.300017, -0.296734, -0.310124, -0.294291, -0.313217,
            -0.130293, -0.098214, -0.131006, -0.201031, -0.237001, -0.266838, -0.273329, -0.301667,
            -0.268225, -0.254093, -0.277641, -0.208848, -0.185, -0.179496, -0.210118, -0.270255,
            -0.173875, -0.145874, -0.104577, -0.091116, -0.085682, -0.114715, -0.083919, -0.154753,
            -0.243383, -0.159008, -0.120231, -0.161998, -0.279657, -0.226627, -0.20391, -0.213136,
            -0.209173, -0.202412, -0.221983, -0.206511, -0.177984, -0.158837, -0.201457, -0.284759,
            -0.272346, -0.284653, -0.2748, -0.237863, -0.237073, -0.275228, -0.266498, -0.329242,
            -0.074375, -0.115269, -0.12041, -0.106886, -0.121297, -0.133939, -0.159203, -0.242614,
            -0.200946, -0.232339, -0.23358, -0.289857, -0.330027, -0.371739, -0.360495, -0.346784,
            -0.220397, -0.344508, -0.33596, -0.365643, -0.358358, -0.346768, -0.320859, -0.302758,
            -0.235288, -0.257115, -0.257032, -0.163254, -0.129388, -0.146904, -0.163476, -0.152161,
            -0.182142, -0.228193, -0.103009, -0.077821, -0.198484, -0.275892, -0.156886, -0.186565,
            -0.187814, -0.198278, -0.217401, -0.256522, -0.309724, -0.233514, -0.222447, -0.280492,
            -0.205578, -0.275191, -0.300343, -0.245029, -0.193571, -0.199311, -0.267199, -0.291427,
            -0.273506, -0.329127, -0.317211, -0.293874, -0.309795, -0.345938, -0.293729, -0.277209,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let config = json!({"_class_name":"Kandinsky3UNet","in_channels":2,"groups":2,"layers_per_block":2,"attention_head_dim":4,"time_embedding_dim":12,"encoder_hid_dim":6,"cross_attention_dim":8,"block_out_channels":[8,8,16,16]});
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            weights,
        );
        let build = |width| {
            Kandinsky3 {
                batch: 1,
                height: 8,
                width,
                tokens: 3,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                nxrt_mobius::builder::Limits {
                    max_nodes: 8192,
                    ..dance::limits()
                },
                Arc::new(Admission),
            )
        };
        let graph = build(8)?;
        let count = |op: &str| {
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), 19);
        assert_eq!(count("ConvTranspose"), 6);
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(128), &[1, 2, 8, 8])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[12. + case as f32], &[1])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(18), &[1, 3, 6])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., case as f32, 1.], &[1, 3])?,
        );
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 2, 8, 8]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        assert!(build(7).is_err());
        for (key, value) in [
            ("groups", 3),
            ("attention_head_dim", 8),
            ("encoder_hid_dim", 7),
            ("layers_per_block", 1),
        ] {
            let mut bad = config.clone();
            bad[key] = json!(value);
            write(&dir, "config.json", bad);
            assert!(build(8).is_err(), "{key}");
        }
    }
    Ok(())
}
