use super::*;

// Model a deployment that provides the original named weights after export.
fn bind_weights(root: &Path, bundle: &Path, pipeline: Pipeline, format: ModelFormat) -> Result<()> {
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
    fs::write(path, serde_json::to_vec(&metadata)?)?;
    Ok(())
}

#[test]
fn concurrent_image_sd() -> Result<()> {
    check_isolation(Pipeline::StableDiffusionPipeline)
}

#[test]
fn concurrent_image_sdxl() -> Result<()> {
    check_isolation(Pipeline::StableDiffusionXLPipeline)
}

#[test]
fn concurrent_image_flux() -> Result<()> {
    check_isolation(Pipeline::FluxPipeline)
}

#[derive(Clone, Copy)]
enum Case {
    Default,
    OtherPrompt,
    Resized,
}

fn check_isolation(pipeline: Pipeline) -> Result<()> {
    use Case::*;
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
    {
        let (root, mut options) = if flow {
            (flow_text_snapshot()?, flow_options())
        } else {
            let root = snapshot(pipeline == Pipeline::StableDiffusionXLPipeline);
            write_clip_tokenizers(root.path())?;
            (root, media_options(NoiseInput::Supplied, 1, 2))
        };
        options.max_output_pixels = 192;
        let model = import_diffusers(root.path(), Arc::new(Admission), options)?;
        for format in formats {
            WorkflowPackage::from_assembly(&model)?.write(
                &exported.path().join(format.extension()),
                format,
                WeightExport::External,
            )?;
            WorkflowPackage::from_assembly(&model)?.write(
                &keyed(format),
                format,
                WeightExport::ByName,
            )?;
            bind_weights(root.path(), &keyed(format), pipeline, format)?;
        }
    }
    // The checkpoint directory is gone before any package is opened.
    let request = |case: Case| -> Result<_> {
        let alternate = matches!(case, Resized);
        let seed = if alternate { 17u64 } else { 42u64 };
        let prompt = if matches!(case, Default) { "ab" } else { "b" };
        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(prompt.into())))
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        seed.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                );
        if !alternate {
            return Ok(req);
        }
        let mut req = req.with_input("guidance_scale", Tensor::from_slice_f32(&[2.5], &[])?);
        for (key, n) in [("batch", 2), ("height", 8), ("width", 4), ("steps", 3)] {
            req = req.with_input(key, Tensor::from_slice_i64(&[n], &[])?);
        }
        Ok(if flow {
            req.with_input("t5_tokens", Tensor::from_slice_i64(&[2], &[])?)
        } else {
            req.with_negative_prompt("b")
        })
    };
    let render = |engine: &mut Engine, case| -> Result<_> {
        let outputs = engine.run_pipeline_outputs(request(case)?)?;
        let image = outputs.aggregate("image").unwrap();
        let dims = if matches!(case, Resized) {
            [2, 3, 8, 4]
        } else if flow {
            [1, 3, 4, 8]
        } else {
            [1, 3, 6, 10]
        };
        assert_eq!(image.shape(), dims);
        Ok(image.to_vec_f32()?)
    };
    let mut baseline = None;
    for format in formats {
        let mut primary = open_engine(&exported.path().join(format.extension()))?;
        if baseline.is_none() {
            let default = render(&mut primary, Default)?;
            let other = render(&mut primary, OtherPrompt)?;
            assert_ne!(default, other, "fixture must be sensitive to the prompt");
            baseline = Some([default, other, render(&mut primary, Resized)?]);
        }
        let expected = baseline.as_ref().unwrap();
        {
            let mut bound = open_engine(&keyed(format))?;
            assert_eq!(render(&mut bound, Resized)?, expected[Resized as usize]);
            assert_eq!(render(&mut bound, Default)?, expected[Default as usize]);
        }
        let factory = primary.invocation_worker_factory()?;
        // Rendezvous before each pair. Disconnect on error instead of stranding a peer.
        std::thread::scope(|scope| -> Result<()> {
            let (ready, start) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn(move || -> Result<()> {
                let mut sibling = factory.build_worker()?;
                for case in [OtherPrompt, Default, Resized, Default] {
                    ready.send(())?;
                    if matches!(case, Resized) {
                        let invalid = request(Default)?
                            .with_input("batch", Tensor::from_slice_i64(&[i64::MAX], &[])?);
                        assert!(sibling.run_pipeline_outputs(invalid).is_err());
                    }
                    assert_eq!(render(&mut sibling, case)?, expected[case as usize]);
                }
                Ok(())
            });
            for case in [Default, OtherPrompt, Default, Resized] {
                start.recv()?;
                assert_eq!(render(&mut primary, case)?, expected[case as usize]);
            }
            worker.join().unwrap()
        })?;
    }
    Ok(())
}
