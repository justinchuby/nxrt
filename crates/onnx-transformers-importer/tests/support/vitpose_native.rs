use super::*;
use onnx_transformers_importer::import_vitpose_patch_stem_checkpoint;

#[test]
fn vitpose_patch_stem_matches_padded_raster_reference_in_both_namespaces() {
    const IMAGE: [usize; 3] = [2, 10, 18];
    let pixels = (0..2 * 2 * 10 * 18)
        .map(|i| (i * 7 % 23) as f32 / 8. - 1.)
        .collect::<Vec<_>>();
    let weights = (0..2 * 2 * 5 * 6)
        .map(|i| (i * 3 % 11) as f32 / 16. - 0.25)
        .collect::<Vec<_>>();
    let bias = [1., -0.5];
    let positions = [3., -2., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5., 6.];
    let mut expected = Vec::new();
    for batch in 0..2 {
        for row in 0..2 {
            for column in 0..3 {
                for filter in 0..2 {
                    let mut result = bias[filter];
                    for channel in 0..2 {
                        for dy in 0..5 {
                            for dx in 0..6 {
                                let y = (row * 5 + dy) as isize - 2;
                                let x = (column * 6 + dx) as isize - 2;
                                if (0..10).contains(&y) && (0..18).contains(&x) {
                                    let value = pixels[((batch * 2 + channel) * 10 + y as usize)
                                        * 18
                                        + x as usize];
                                    let weight =
                                        weights[((filter * 2 + channel) * 5 + dy) * 6 + dx];
                                    result += value * weight;
                                }
                            }
                        }
                    }
                    expected.push(
                        result + positions[(row * 3 + column + 1) * 2 + filter] + positions[filter],
                    );
                }
            }
        }
    }
    let input = Tensor::from_f32(&[2, 2, 10, 18], &pixels).unwrap();
    for parent in [false, true] {
        let mut cfg = json!({
            "model_type":"vitpose_backbone","image_size":[10,18],"patch_size":[5,6],
            "num_channels":2,"hidden_size":2,
        });
        let prefix = if parent {
            cfg = json!({"model_type":"vitpose","architectures":["VitPoseForPoseEstimation"],"backbone_config":cfg});
            "backbone."
        } else {
            cfg["architectures"] = json!(["VitPoseBackbone"]);
            ""
        };
        let tensors = [
            (
                "embeddings.patch_embeddings.projection.weight",
                vec![2, 2, 5, 6],
                weights.as_slice(),
            ),
            (
                "embeddings.patch_embeddings.projection.bias",
                vec![2],
                &bias,
            ),
            ("embeddings.position_embeddings", vec![1, 7, 2], &positions),
            ("encoder.layer.0.unused", vec![1], &[0.]),
        ]
        .map(|(role, shape, values)| SourceTensor {
            name: format!("{prefix}{role}"),
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
        let root = tempfile::tempdir().unwrap();
        let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
        let imported = import_vitpose_patch_stem_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.image_shape, IMAGE);
        assert_eq!(imported.patch_grid, [2, 3]);
        assert!(
            imported
                .weights
                .named_initializer(&format!("{prefix}encoder.layer.0.unused"))
                .is_none()
        );
        let key = format!("{prefix}embeddings.position_embeddings");
        let init = imported.weights.named_initializer(&key).unwrap();
        let WeightRef::External {
            path, offset, dims, ..
        } = init.weight()
        else {
            panic!("expected original positions");
        };
        assert_eq!((path, *offset), (&windows[&key].0, windows[&key].1));
        assert_eq!(dims, &[1, 7, 2]);
        let out = session(imported.graph, imported.weights, "none")
            .run(&[("pixel_values", &input)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 6, 2]);
        near(
            &out[0].to_vec_f32(),
            &expected,
            "ViTPose padded patches and position offset",
        );
        let backbone = if parent {
            &mut cfg["backbone_config"]
        } else {
            &mut cfg
        };
        backbone["image_size"] = json!([11, 18]);
        write_config(root.path(), &cfg);
        let err = import_vitpose_patch_stem_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .err()
        .expect("incompatible convolution/position geometry must fail");
        assert!(format!("{err:#}").contains("two-pixel padding"));
    }
}
