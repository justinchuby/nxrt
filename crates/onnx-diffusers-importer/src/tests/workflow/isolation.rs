use super::*;

use nxrt_loader::KeyedWeightFile;
use nxrt_model_io::program::{self, Inspection};

fn inspect(path: &Path) -> Result<Inspection> {
    Inspection::discover(path, Default::default(), &Default::default())?
        .context("expected a program directory")
}

fn stage_weights(root: &Path, path: &Path, xl: bool) -> Result<()> {
    let variant = path.join("portable");
    for (key, source) in [
        ("vae", "vae/diffusion_pytorch_model.safetensors"),
        ("unet", "unet/diffusion_pytorch_model.safetensors"),
        ("clip", "text_encoder/model.safetensors"),
        ("clip2", "text_encoder_2/model.safetensors"),
    ]
    .into_iter()
    .take(if xl { 4 } else { 3 })
    {
        fs::copy(
            root.join(source),
            variant.join(format!("{key}.safetensors")),
        )?;
    }
    Ok(())
}

fn bound(path: &Path) -> Result<Inspection> {
    let mut inspection = inspect(path)?;
    for key in ["clip", "clip2", "unet", "vae", "encoder"] {
        if inspection
            .declaration()
            .document()
            .components
            .contains_key(key)
        {
            let owner = if key == "encoder" { "vae" } else { key };
            inspection.bind_weights(
                key,
                vec![KeyedWeightFile::safetensors(
                    path.join("portable").join(format!("{owner}.safetensors")),
                )],
            )?;
        }
    }
    Ok(inspection)
}

#[test]
fn keyed_program_binds_shared_weights_by_component() -> Result<()> {
    use nxrt_engine::application::{ApplicationModel, Tensor, TensorEntry};
    use nxrt_engine::pipeline::program::Budget;
    use nxrt_memory_api::source_mapping::ExternalMappingLease;
    use std::sync::Mutex;

    #[derive(Default, Debug)]
    struct Grants(Mutex<Vec<std::path::PathBuf>>);
    impl nxrt_loader::ExternalMappingAdmission for Grants {
        fn reserve(
            &self,
            path: &Path,
            _: u64,
        ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>>
        {
            self.0.lock().unwrap().push(path.to_owned());
            Ok(Box::new(()))
        }
    }

    let root = snapshot(true);
    let model = tokens(
        root.path(),
        media_options(NoiseInput::ImageEdit { strength: 0.5 }, 1, 4),
    )?;
    check_components(&model);
    let entry = TensorEntry::Program("supplied".into());
    let run = |mut app: ApplicationModel| -> Result<_> {
        let inputs = [
            ("input_ids".into(), Tensor::from_i64(&[1, 3], &[1, 7, 2])?),
            ("input_ids_2".into(), Tensor::from_i64(&[1, 3], &[1, 8, 2])?),
            ("noise".into(), Tensor::from_f32(&[1, 4, 3, 5], &data(60))?),
            (
                "source_image".into(),
                Tensor::from_f32(&[1, 3, 6, 10], &[0.5; 180])?,
            ),
        ]
        .into_iter()
        .collect();
        let result = app.call(
            &entry,
            inputs,
            Budget {
                instructions: 4096,
                events: 0,
                bytes: 64 << 20,
            },
            &|| false,
        )?;
        Ok(result.values["image"].to_vec_f32())
    };
    let reference = run(ApplicationModel::from_product(
        &model,
        EngineConfig::default(),
        Some(entry.clone()),
    )?)?;
    assert_eq!(reference.len(), 180);
    let exported = tempdir()?;
    let formats = [
        ModelFormat::Binary,
        ModelFormat::TextProto,
        ModelFormat::ProtoJson,
    ];
    for format in formats {
        let path = exported.path().join(format.extension());
        program::write(&model, &path, format, WeightExport::ByName)?;
        let mut pending = bound(&path)?;
        let wrong = || vec![KeyedWeightFile::safetensors(path.join("missing"))];
        assert!(pending.bind_weights("graph-0.onnx", wrong()).is_err());
        assert!(pending.bind_weights("clip", wrong()).is_err());
        assert!(pending.prepare(None, &[], 0, None).is_err());
        stage_weights(root.path(), &path, true)?;
        let mut outside = inspect(&path)?;
        outside.bind_weights(
            "clip",
            vec![KeyedWeightFile::safetensors(
                root.path().join("text_encoder/model.safetensors"),
            )],
        )?;
        let error = outside
            .prepare(None, &[], 0, None)
            .err()
            .context("accepted a weight outside the selected directory")?;
        let message = format!("{error:#}");
        assert!(
            message.contains("components.clip") && message.contains("escapes package root"),
            "{message}"
        );
    }
    drop(model);
    drop(root);
    for format in formats {
        let path = exported.path().join(format.extension());
        let mut partial = inspect(&path)?;
        assert!(partial.bind_weights("clip", vec![]).is_err());
        assert!(partial.prepare(None, &[], 0, None).is_err());
        let grants = Arc::new(Grants::default());
        let product = bound(&path)?.prepare(None, &[], 0, Some(grants.clone()))?;
        let mapped = grants.0.lock().unwrap().clone();
        assert_eq!(mapped.len(), 4, "{mapped:?}");
        assert_eq!(
            mapped
                .iter()
                .filter(|p| p.ends_with("vae.safetensors"))
                .count(),
            1
        );
        assert_eq!(
            run(ApplicationModel::from_product(
                &product,
                EngineConfig::default(),
                Some(entry.clone())
            )?)?,
            reference
        );
        assert_eq!(
            run(ApplicationModel::prepare_program(
                bound(&path)?,
                EngineConfig::default(),
                Some(entry.clone())
            )?)?,
            reference
        );
    }
    Ok(())
}

// Model a deployment that provides the original named weights after export.
pub(super) fn bind_weights(
    root: &Path,
    bundle: &Path,
    pipeline: Pipeline,
    format: ModelFormat,
) -> Result<()> {
    let variant = bundle.join("portable");
    let path = variant.join("inference_metadata.json");
    let mut metadata: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let mut bind = |graph: &str, source: &str| -> Result<()> {
        let file = format!("{graph}.safetensors");
        fs::copy(root.join(source), variant.join(&file))?;
        metadata["graph_weights"][format!("{graph}.{}", format.extension())] =
            json!([{"path":file, "format":"safetensors"}]);
        Ok(())
    };
    bind("clip", "text_encoder/model.safetensors")?;
    bind("vae", "vae/diffusion_pytorch_model.safetensors")?;
    if pipeline == Pipeline::FluxPipeline {
        bind(
            "transformer",
            "transformer/diffusion_pytorch_model.safetensors",
        )?;
        bind("t5", "text_encoder_2/model.safetensors")?;
    } else {
        bind("unet", "unet/diffusion_pytorch_model.safetensors")?;
        if pipeline == Pipeline::StableDiffusionXLPipeline {
            bind("clip2", "text_encoder_2/model.safetensors")?;
        }
    }
    if variant
        .join(format!("checker.{}", format.extension()))
        .exists()
    {
        bind("checker", "safety_checker/model.safetensors")?;
    }
    let adapter = root.join("adapter/diffusion_pytorch_model.safetensors");
    if adapter.is_file() {
        fs::hard_link(adapter, variant.join("adapter.safetensors"))?;
        metadata["graph_weights"][format!("unet.{}", format.extension())]
            .as_array_mut()
            .unwrap()
            .push(json!({"path":"adapter.safetensors","format":"safetensors"}));
    }
    for (graph, owner) in [("encoder", "vae"), ("checker_decision", "checker")] {
        let name = format!("{graph}.{}", format.extension());
        if variant.join(&name).is_file() {
            metadata["graph_weights"][name] =
                metadata["graph_weights"][format!("{owner}.{}", format.extension())].clone();
        }
    }
    fs::write(path, serde_json::to_vec(&metadata)?)?;
    Ok(())
}

#[test]
fn concurrent_image_sd() -> Result<()> {
    check_isolation(Pipeline::StableDiffusionPipeline, NoiseInput::Supplied)
}

#[test]
fn concurrent_edit_sd() -> Result<()> {
    check_isolation(
        Pipeline::StableDiffusionPipeline,
        NoiseInput::ImageEdit { strength: 0.5 },
    )
}

#[test]
fn concurrent_image_sdxl() -> Result<()> {
    check_isolation(Pipeline::StableDiffusionXLPipeline, NoiseInput::Supplied)
}

#[test]
fn concurrent_edit_sdxl() -> Result<()> {
    check_isolation(
        Pipeline::StableDiffusionXLPipeline,
        NoiseInput::ImageEdit { strength: 0.5 },
    )
}

#[test]
fn concurrent_image_flux() -> Result<()> {
    check_isolation(Pipeline::FluxPipeline, NoiseInput::Supplied)
}

#[test]
fn concurrent_edit_flux() -> Result<()> {
    check_isolation(
        Pipeline::FluxPipeline,
        // Of two steps FLUX skips one, even though 2 * 0.25 is below one.
        NoiseInput::ImageEdit { strength: 0.25 },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Case {
    Default,
    OtherPrompt,
    Resized,
    OtherSource,
    FullStrength,
}

fn check_isolation(pipeline: Pipeline, noise: NoiseInput) -> Result<()> {
    use Case::*;
    let edit = matches!(noise, NoiseInput::ImageEdit { .. });
    let flow = pipeline == Pipeline::FluxPipeline;
    let exported = tempdir()?;
    let formats = [
        ModelFormat::Binary,
        ModelFormat::TextProto,
        ModelFormat::ProtoJson,
    ];
    let keyed = |format: ModelFormat| {
        exported
            .path()
            .join(format!("keyed-{}", format.extension()))
    };
    let standalone = exported.path().join("text-only");
    {
        let (root, mut options) = if flow {
            let mut options = flow_options();
            options.guidance_scale = None;
            (flow_text_snapshot()?, options)
        } else {
            let root = snapshot(pipeline == Pipeline::StableDiffusionXLPipeline);
            write_clip_tokenizers(root.path())?;
            (root, media_options(NoiseInput::Supplied, 1, 2))
        };
        options.max_output_pixels = 192;
        if edit {
            let text = import_diffusers(
                root.path(),
                Arc::new(Admission),
                TokenPipelineOptions {
                    noise: NoiseInput::Supplied,
                    ..options
                },
            )?;
            checked_package(&text)?.write(
                &standalone,
                ModelFormat::Binary,
                WeightExport::External,
            )?;
        }
        options.noise = noise;
        let model = import_diffusers(root.path(), Arc::new(Admission), options)?;
        for format in formats {
            let mut observed = checked_package(&model)?;
            expose_noise(&mut observed);
            observed.write(
                &exported.path().join(format.extension()),
                format,
                WeightExport::External,
            )?;
            checked_package(&model)?.write(&keyed(format), format, WeightExport::ByName)?;
            bind_weights(root.path(), &keyed(format), pipeline, format)?;
        }
    }
    // The checkpoint directory is gone before any package is opened.
    let dimensions = |case| {
        if matches!(case, Resized) {
            [2, 3, 8, 4]
        } else if flow {
            [1, 3, 4, 8]
        } else {
            [1, 3, 6, 10]
        }
    };
    let request_for = |case: Case, edit: bool| -> Result<_> {
        let alternate = matches!(case, Resized);
        let seed = if alternate { 17u64 } else { 42u64 };
        let prompt = if matches!(case, OtherPrompt | Resized) {
            "b"
        } else {
            "ab"
        };
        let mut req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(prompt.into())))
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        seed.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                );
        if edit {
            let shape = dimensions(case);
            let mut pixels = data(shape.iter().product::<i64>() as usize);
            if matches!(case, OtherSource) {
                pixels.reverse();
            }
            for value in &mut pixels {
                *value += 0.5;
            }
            req = req.with_input("source_image", Tensor::from_slice_f32(&pixels, &shape)?);
            if matches!(case, Resized | FullStrength) {
                req = req.with_input("strength", Tensor::from_slice_f32(&[1.0], &[])?);
            }
        }
        if !alternate {
            return Ok(req);
        }
        req = req.with_input("guidance_scale", Tensor::from_slice_f32(&[2.5], &[])?);
        req = req.with_input("steps", Tensor::from_slice_i64(&[3], &[])?);
        if !edit {
            let [batch, _, height, width] = dimensions(case);
            for (key, n) in [("batch", batch), ("height", height), ("width", width)] {
                req = req.with_input(key, Tensor::from_slice_i64(&[n], &[])?);
            }
        }
        Ok(if flow {
            req.with_input("t5_tokens", Tensor::from_slice_i64(&[2], &[])?)
        } else {
            req.with_negative_prompt("b")
        })
    };
    let request = |case| request_for(case, edit);
    let render = |engine: &mut Engine, case| -> Result<_> {
        let outputs = engine.run_pipeline_outputs(request(case)?)?;
        let image = outputs.aggregate("image").unwrap();
        assert_eq!(image.shape(), dimensions(case));
        Ok(image.to_vec_f32()?)
    };
    let mut baseline = None;
    for format in formats {
        let bundle = exported.path().join(format.extension());
        let mut primary = open_engine(&bundle)?;
        if edit {
            let mut reference = open_engine(&standalone)?;
            let mut bound = open_engine(&keyed(format))?;
            for text in [&mut primary, &mut bound] {
                let edited = render(text, Default)?;
                let latent = || -> Result<_> {
                    let mut req = request(Default)?;
                    req.inputs.remove("source_image");
                    let [b, _, h, w] = dimensions(Default);
                    Ok(req.with_input(
                        "source_latent",
                        Tensor::from_slice_f32(
                            &vec![0.; (b * h * w) as usize],
                            &[b, 4, h / 2, w / 2],
                        )?,
                    ))
                };
                let a = text.run_named_pipeline_outputs(Some("latent2image"), latent()?)?;
                assert_eq!(a.aggregate("image").unwrap().shape(), dimensions(Default));
                assert_eq!(render(text, Default)?, edited);
                let b = text.run_named_pipeline_outputs(Some("latent2image"), latent()?)?;
                assert_eq!(
                    a.aggregate("image").unwrap().to_vec_f32()?,
                    b.aggregate("image").unwrap().to_vec_f32()?
                );
                for case in [Default, Resized, Default] {
                    let actual = text.run_named_pipeline_outputs(
                        Some("text2image"),
                        request_for(case, false)?,
                    )?;
                    if matches!(case, Resized) {
                        assert_eq!(render(text, Default)?, edited);
                    }
                    let expected = reference.run_pipeline_outputs(request_for(case, false)?)?;
                    let image = actual.aggregate("image").unwrap();
                    assert_eq!(image.shape(), dimensions(case));
                    assert_eq!(
                        image.to_vec_f32()?,
                        expected.aggregate("image").unwrap().to_vec_f32()?
                    );
                }
            }
        }
        if baseline.is_none() {
            let mut cases = std::collections::BTreeMap::new();
            for case in [Default, OtherPrompt, Resized, OtherSource, FullStrength] {
                if !edit && matches!(case, OtherSource | FullStrength) {
                    continue;
                }
                let image = render(&mut primary, case)?;
                if !matches!(case, Default | Resized) {
                    assert_ne!(image, cases[&Default], "fixture insensitive to {case:?}");
                }
                cases.insert(case, image);
            }
            baseline = Some(cases);
        }
        let expected = baseline.as_ref().unwrap();
        {
            // Replay the seeded package's pre-scheduler noise through the unmodified
            // keyed workflow. Exercise both inferred source sizes on the same engine.
            let mut bound = open_engine(&keyed(format))?;
            for case in [Resized, Default] {
                let outputs = primary.run_pipeline_outputs(request(case)?)?;
                let noise = outputs.into_tensors().remove("selected").unwrap();
                let mut replay = request(case)?;
                replay.inputs.remove("seed");
                let result = bound.run_pipeline_outputs(replay.with_input("noise", noise))?;
                assert_eq!(
                    result.aggregate("image").unwrap().to_vec_f32()?,
                    expected[&case]
                );
                assert_eq!(render(&mut bound, case)?, expected[&case]);
            }
        }
        let alternate = if edit { OtherSource } else { OtherPrompt };
        let override_case = if edit { FullStrength } else { Default };
        let factory = primary.invocation_worker_factory()?;
        // Rendezvous before each pair. Disconnect on error instead of stranding a peer.
        std::thread::scope(|scope| -> Result<()> {
            let (ready, start) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn(move || -> Result<()> {
                let mut sibling = factory.build_worker()?;
                for case in [OtherPrompt, Default, Resized, alternate, Default] {
                    ready.send(())?;
                    if matches!(case, Resized) {
                        let invalid = request(Default)?
                            .with_input("batch", Tensor::from_slice_i64(&[i64::MAX], &[])?);
                        assert!(sibling.run_pipeline_outputs(invalid).is_err());
                        if edit {
                            // Only discrete schedules drop the fractional final step.
                            let strength = if flow { 0. } else { 0.25 };
                            let empty = request(Default)?
                                .with_input("strength", Tensor::from_slice_f32(&[strength], &[])?);
                            assert!(sibling.run_pipeline_outputs(empty).is_err());
                        }
                    }
                    assert_eq!(render(&mut sibling, case)?, expected[&case]);
                }
                Ok(())
            });
            for case in [Default, OtherPrompt, Default, override_case, Resized] {
                start.recv()?;
                assert_eq!(render(&mut primary, case)?, expected[&case]);
            }
            worker.join().unwrap()
        })?;
    }
    Ok(())
}
