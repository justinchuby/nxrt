use super::*;
use onnx_transformers_importer::{import_uvdoc_backbone_checkpoint, import_uvdoc_checkpoint};

#[test]
fn uvdoc_combines_parallel_bridges_and_reflects_the_grid_head() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"uvdoc", "kernel_size":3, "bridge_connector":[1,1],
        "out_point_positions2D":[[1,1],[1,2]], "hidden_act":"prelu","padding_mode":"reflect",
        "backbone_config":{"model_type":"uvdoc_backbone","resnet_head":[[1,1]],
            "resnet_configs":[],"stage_configs":[[[1,1]],[[1,2]]],"out_indices":[1,2]}
    });
    let mut tensors = Vec::new();
    let mut add = |key: String, shape, values: &[f32]| {
        tensors.push(SourceTensor {
            name: key,
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let mut normalized = |name: &str, k: usize, input: usize, coefficients: &[(usize, f32)]| {
        let mut kernel = vec![0.; input * k * k];
        for &(i, value) in coefficients {
            kernel[i] = value;
        }
        add(
            format!("{name}.convolution.weight"),
            vec![1, input, k, k],
            &kernel,
        );
        for (role, value) in [
            ("weight", 1.),
            ("bias", 0.),
            ("running_mean", 0.),
            ("running_var", 1. - 1e-5),
        ] {
            add(format!("{name}.normalization.{role}"), vec![1], &[value]);
        }
    };
    normalized("backbone.resnet.resnet_head.0", 5, 1, &[(12, 1.)]);
    normalized("backbone.bridge.bridge.0.blocks.0", 3, 1, &[(4, 1.)]);
    normalized("backbone.bridge.bridge.1.blocks.0", 3, 1, &[(4, 2.)]);
    normalized("head.bridge_connector", 1, 2, &[(0, 1.), (1, 3.)]);
    normalized("head.out_point_positions2D.conv_down", 3, 1, &[(3, -1.)]);
    add(
        "head.out_point_positions2D.conv_down.activation.weight".into(),
        vec![1],
        &[0.25],
    );
    let mut head = [0.; 18];
    head[4] = 1.;
    head[13] = -1.;
    add(
        "head.out_point_positions2D.conv_up.weight".into(),
        vec![2, 1, 3, 3],
        &head,
    );
    add(
        "head.out_point_positions2D.conv_up.bias".into(),
        vec![2],
        &[0., 1.],
    );
    let windows = write_checkpoint(root.path(), &cfg, &tensors, false);
    let admission = Arc::new(Admission::default());
    let m = import_uvdoc_checkpoint(root.path(), admission.clone(), ImportOptions::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.grid_stride, 2);
    assert_eq!(m.minimum_image_side, 3);
    let key = "head.out_point_positions2D.conv_up.weight";
    let initializer = m.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = initializer.weight()
    else {
        panic!("expected external grid head");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_eq!(dims, &[2, 1, 3, 3]);
    let x = Tensor::from_f32(
        &[1, 1, 5, 7],
        &(1..=35).map(|i| i as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let y = session(m.graph, m.weights, "none")
        .run(&[("pixel_values", &x)])
        .unwrap();
    let channel: Vec<_> = [3., 1., 3., 5., 17., 15., 17., 19., 31., 29., 31., 33.]
        .into_iter()
        .map(|x| x * -1.75)
        .collect();
    let expected = channel
        .iter()
        .copied()
        .chain(channel.iter().map(|&x| 1. - x))
        .collect::<Vec<_>>();
    assert_eq!(y[0].shape, [1, 2, 3, 4]);
    near(
        &y[0].to_vec_f32(),
        &expected,
        "UVDoc reflected coordinate grid",
    );
    cfg["backbone_config"]["out_indices"] = json!([2]);
    write_config(root.path(), &cfg);
    let bad = Arc::new(Admission::default());
    let Err(e) = import_uvdoc_checkpoint(root.path(), bad.clone(), ImportOptions::default()) else {
        panic!("incomplete bridge route admitted");
    };
    assert!(e.to_string().contains("all 2 bridge branches"));
    assert_eq!(bad.calls.load(Ordering::SeqCst), 0);
    let standalone = tempfile::tempdir().unwrap();
    let mut backbone = cfg["backbone_config"].clone();
    backbone["out_indices"] = json!([0, -1]);
    backbone["out_features"] = json!(["stem", "stage2"]);
    let tensors = tensors
        .into_iter()
        .filter_map(|mut t| {
            t.name = t.name.strip_prefix("backbone.")?.to_owned();
            Some(t)
        })
        .collect::<Vec<_>>();
    write_checkpoint(standalone.path(), &backbone, &tensors, false);
    let m =
        import_uvdoc_backbone_checkpoint(standalone.path(), admission, ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.stages, [0, 2]);
    assert_eq!(m.grid_stride, 2);
    assert!(
        m.weights
            .named_initializer("bridge.bridge.0.blocks.0.convolution.weight")
            .is_none()
    );
    let mut native = session(m.graph, m.weights, "none");
    assert_eq!(
        native
            .outputs()
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["feature_map_0", "feature_map_2"]
    );
    let maps = native.run(&[("pixel_values", &x)]).unwrap();
    let want = [1., 3., 5., 7., 15., 17., 19., 21., 29., 31., 33., 35.];
    assert_eq!(maps[0].shape, [1, 1, 3, 4]);
    assert_eq!(maps[1].shape, maps[0].shape);
    near(&maps[0].to_vec_f32(), &want, "UVDoc common trunk tap");
    near(
        &maps[1].to_vec_f32(),
        &want.map(|x| 2. * x),
        "UVDoc independent bridge tap",
    );
}
