use super::*;
use nxrt_session::{InferenceSession, Tensor as CpuTensor};

use nxrt_engine::application::{ApplicationModel, Argument, TensorEntry};
use nxrt_metadata::program::Names;
use nxrt_model_io::program::Product;

fn import_program(
    root: &Path,
    admission: Arc<dyn nxrt_loader::ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<Product> {
    let DiffusersExport::Program(model) = crate::import_diffusers(root, admission, options)? else {
        panic!("expected V3 sampling programs")
    };
    Ok(*model)
}
fn check_defaults(product: &Product, strength: f64, guidance: f64) {
    let programs = &product
        .metadata()
        .unwrap()
        .declaration()
        .document()
        .programs;
    for source in ["seeded", "supplied"] {
        assert!(programs[source].inputs.contains_key("source_image"));
        assert!(
            !programs[&format!("text2image_{source}")]
                .inputs
                .contains_key("strength")
        );
        for key in [source.to_owned(), format!("latent2image_{source}")] {
            for (name, expected) in [("strength", strength), ("guidance_scale", guidance)] {
                let Some(nxrt_metadata::program::Scalar::Number(n)) =
                    &programs[&key].inputs[name].default
                else {
                    panic!("missing {name}")
                };
                assert_eq!(n.as_f64(), Some(expected));
            }
        }
    }
}
#[derive(Default)]
struct Request {
    text: Option<String>,
    negative: Option<String>,
    inputs: Names<Tensor>,
}
impl Request {
    fn text(text: String) -> Self {
        Self {
            text: Some(text),
            ..Default::default()
        }
    }
    fn with_input(mut self, key: &str, value: Tensor) -> Self {
        self.inputs.insert(key.into(), value);
        self
    }
    fn with_negative_prompt(mut self, text: &str) -> Self {
        self.negative = Some(text.into());
        self
    }
}
struct Sampler {
    path: std::path::PathBuf,
    apps: Names<ApplicationModel>,
    prompts: Names<Vec<String>>,
    calls: Names<u64>,
}
fn sampler(dir: &Path, model: Product) -> Result<Sampler> {
    check_components(&model);
    let path = dir.join("bundle");
    nxrt_model_io::program::write(&model, &path, ModelFormat::Binary, WeightExport::External)?;
    let meta = model.metadata().unwrap();
    let mut prompts: Names<Vec<String>> = Names::new();
    for (name, view) in &meta.declaration().document().interfaces {
        if view.contract.as_deref() == Some(nxrt_metadata::program::prompts::CONTRACT) {
            prompts
                .entry(view.program.clone().unwrap())
                .or_default()
                .push(name.clone());
        }
    }
    Ok(Sampler {
        path,
        apps: Names::new(),
        prompts,
        calls: meta
            .components()
            .iter()
            .map(|(k, _)| (k.clone(), 0))
            .collect(),
    })
}
impl Sampler {
    fn component_invocations(&self) -> &Names<u64> {
        &self.calls
    }
    fn run(&mut self, r: Request) -> Result<Tensor> {
        self.named(None, r)
    }
    fn named(&mut self, prefix: Option<&str>, r: Request) -> Result<Tensor> {
        let source = if r.inputs.contains_key("seed") {
            "seeded"
        } else {
            "supplied"
        };
        let key = prefix.map_or_else(|| source.into(), |name| format!("{name}_{source}"));
        let target = TensorEntry::Program(key.clone());
        if !self.apps.contains_key(&key) {
            let app = ApplicationModel::open_tensors(
                &self.path,
                Default::default(),
                TensorEntry::Program(key.clone()),
            )?;
            self.apps.insert(key.clone(), app);
        }
        let app = self.apps.get_mut(&key).unwrap();
        let mut args = Names::new();
        if let Some(text) = r.text {
            for adapter in &self.prompts[&key] {
                for (name, arg) in app.prompts(adapter)?.encode(&text, r.negative.as_deref())? {
                    let Argument::Tensor(value) = arg else {
                        panic!("expected token inputs")
                    };
                    args.insert(name, value);
                }
            }
        }
        for (name, t) in r.inputs {
            args.insert(
                name,
                CpuTensor::from_raw(
                    t.dtype(),
                    t.shape().iter().map(|&n| n as usize).collect(),
                    t.as_raw_bytes()?,
                )?,
            );
        }
        let result = app.call(
            &target,
            args,
            nxrt_engine::pipeline::program::Budget {
                instructions: 4096,
                events: 0,
                bytes: 64 << 20,
            },
            &|| false,
        )?;
        assert_eq!(self.calls.len(), result.invocations.len());
        for (dst, count) in self.calls.values_mut().zip(result.invocations) {
            *dst = count as u64;
        }
        let image = &result.values["image"];
        Ok(Tensor::from_slice_f32(
            &image.to_vec_f32(),
            &image.shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
        )?)
    }
}

#[test]
fn conditioned_flow_decodes_reference_steps() -> Result<()> {
    for (class, pipeline, sd3, dual) in [
        (
            "StableDiffusion3Pipeline",
            "SD3Transformer2DModel",
            true,
            false,
        ),
        (
            "StableDiffusion3Pipeline",
            "SD3Transformer2DModel",
            true,
            true,
        ),
        (
            "AuraFlowPipeline",
            "AuraFlowTransformer2DModel",
            false,
            false,
        ),
    ] {
        let dir = if sd3 {
            sd3::snapshot(dual, "F32", 2)
        } else {
            aura::snapshot("F32", 2)
        };
        let root = dir.path();
        let decoder = super::super::vae::decoder_fixture(Pipeline::StableDiffusionPipeline, 2);
        let mut inventory = inspect_diffusers(decoder.path(), Limits::default())?;
        let vae = inventory.components.get_mut(&Role::Autoencoder).unwrap();
        vae.config["scaling_factor"] = json!(0.75);
        let shift = if sd3 { 0.125 } else { 0. };
        vae.config["shift_factor"] = json!(shift);
        write(root, "vae/config.json", vae.config.clone());
        let weights = "vae/diffusion_pytorch_model.safetensors";
        fs::copy(decoder.path().join(weights), root.join(weights))?;
        write(
            root,
            "model_index.json",
            json!({"_class_name":class, "transformer":["diffusers",pipeline],
            "scheduler":["diffusers","FlowMatchEulerDiscreteScheduler"],"vae":["diffusers","AutoencoderKL"]}),
        );
        let scheduler = json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":3.,
            "use_dynamic_shifting":false,"use_karras_sigmas":false,"time_shift_type":"exponential","stochastic_sampling":false});
        write(root, "scheduler/scheduler_config.json", scheduler.clone());
        let build = |budget, scale| {
            let mut o = media_options(NoiseInput::Supplied, 1, 2);
            o.max_output_pixels = budget;
            o.latent_height = Some(4);
            o.latent_width = Some(6);
            o.guidance_scale = scale;
            import_conditioned_image_flow(root, 3, Arc::new(Admission), o)
        };
        assert!(build(95, None).is_err());
        let package_dir = tempdir()?;
        let mut engine = sampler(package_dir.path(), build(96, None)?)?;
        // The crop and predictor must reference one unchanged checkpoint.
        let source = fs::read(root.join("transformer/diffusion_pytorch_model.safetensors"))?;
        let mut copies = 0;
        for entry in fs::read_dir(package_dir.path().join("bundle/portable"))? {
            let path = entry?.path();
            if path.is_file() && fs::read(path)? == source {
                copies += 1;
            }
        }
        assert_eq!(copies, 1);
        let geometry = FlowGeometry {
            batch: 1,
            text_tokens: 3,
            rows: 2,
            columns: 3,
        };
        let import = if sd3 { import_sd3 } else { import_auraflow };
        let model = import(
            &root.join("transformer"),
            geometry,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )?;
        let session = |m: ComponentGraph| -> Result<_> {
            Ok(InferenceSession::builder()
                .model_graph_with_keyed_weights(m.graph, m.weights.keyed_files())
                .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
                .build()?)
        };
        let mut dit = session(model)?;
        let mut decoder = session(
            inventory
                .import_decoder(
                    None,
                    WeightLimits::default(),
                    dance::limits(),
                    Arc::new(Admission),
                )?
                .component,
        )?;
        let context = CpuTensor::from_f32(&[1, 3, 10], &data(30))?;
        let pool = CpuTensor::from_f32(&[1, 6], &data(6))?;
        let request = |batch: usize| -> Result<_> {
            let rows = |n| {
                let mut values = vec![0.; n * (batch - 1)];
                values.extend(data(n));
                values
            };
            let mut req = Request::default()
                .with_input("noise", Tensor::from_slice_f32(&data(48), &[1, 2, 4, 6])?)
                .with_input(
                    "encoder_hidden_states",
                    Tensor::from_slice_f32(&rows(30), &[batch as i64, 3, 10])?,
                );
            if sd3 {
                req = req.with_input(
                    "pooled_projections",
                    Tensor::from_slice_f32(&rows(6), &[batch as i64, 6])?,
                );
            }
            Ok(req)
        };
        for steps in [2, 1] {
            let req = if steps == 2 {
                request(1)?
            } else {
                request(1)?.with_input("steps", Tensor::from_slice_i64(&[steps], &[])?)
            };
            let actual = engine.run(req)?;
            let pixels = actual;
            assert_eq!(pixels.shape(), [1, 3, 8, 12]);
            assert_eq!(engine.component_invocations()["transformer"], steps as u64);
            // Diffusers 0.35.2, shift=3. Use standalone components and a host
            // Euler step so the test catches wrong time units and latent gains.
            let mut z = data(48);
            let times = if steps == 2 {
                vec![1000., 8.928572, 0.]
            } else {
                vec![1000., 0.]
            };
            for pair in times.windows(2) {
                let time =
                    CpuTensor::from_f32(&[1], &[if sd3 { pair[0] } else { pair[0] / 1000. }])?;
                let sample = CpuTensor::from_f32(&[1, 2, 4, 6], &z)?;
                let mut inputs = vec![
                    ("sample", &sample),
                    ("encoder_hidden_states", &context),
                    ("timestep", &time),
                ];
                if sd3 {
                    inputs.push(("pooled_projections", &pool));
                }
                let y = dit.run(&inputs)?[0].to_vec_f32();
                for (x, v) in z.iter_mut().zip(y) {
                    *x += (pair[1] - pair[0]) / 1000. * v;
                }
            }
            for x in &mut z {
                *x = *x / 0.75 + shift;
            }
            let latent = CpuTensor::from_f32(&[1, 2, 4, 6], &z)?;
            let expected = decoder.run(&[("latent", &latent)])?[0].to_vec_f32();
            for (a, b) in pixels.to_vec_f32()?.iter().zip(expected) {
                assert!(
                    (a - (b * 0.5 + 0.5).clamp(0., 1.)).abs() < 2e-5,
                    "{class} {steps}: {a} vs {b}"
                );
            }
            if steps == 2 {
                let guided_dir = tempdir()?;
                let mut guided = sampler(guided_dir.path(), build(96, Some(4.))?)?;
                let out = guided.run(
                    request(2)?.with_input("guidance_scale", Tensor::from_slice_f32(&[1.], &[])?),
                )?;
                assert_prompt_batch_parity(&pixels.to_vec_f32()?, &out.to_vec_f32()?);
            }
        }
        let seeded = || -> Result<_> {
            let mut req = request(1)?;
            req.inputs.remove("noise");
            Ok(req.with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let first = engine.run(seeded()?)?;
        let resize = |h, w| -> Result<_> {
            Ok(seeded()?
                .with_input("height", Tensor::from_slice_i64(&[h], &[])?)
                .with_input("width", Tensor::from_slice_i64(&[w], &[])?))
        };
        let tall = engine.run(resize(12, 8)?)?;
        assert_eq!(tall.shape(), [1, 3, 12, 8]);
        assert_eq!(engine.component_invocations()["patch_positions"], 1);
        let mut explicit = request(1)?;
        explicit.inputs.insert(
            "noise".into(),
            Tensor::from_slice_f32(&data(32), &[1, 2, 4, 4])?,
        );
        let square = engine.run(explicit)?;
        assert_eq!(square.shape(), [1, 3, 8, 8]);
        // The thin 4 x 24 request fits the pixel budget but exceeds both
        // learned position banks. Reject it on either noise path.
        for (h, w) in [(4, 24), (8, 10), (12, 12), (0, 8)] {
            assert!(engine.run(resize(h, w)?).is_err());
        }
        let mut thin = request(1)?;
        thin.inputs.insert(
            "noise".into(),
            Tensor::from_slice_f32(&data(48), &[1, 2, 2, 12])?,
        );
        assert!(engine.run(thin).is_err());
        assert!(
            engine
                .run(request(1)?.with_input("width", Tensor::from_slice_i64(&[8], &[])?))
                .is_err()
        );
        assert!(
            engine
                .run(request(1)?.with_input("steps", Tensor::from_slice_i64(&[0], &[])?))
                .is_err()
        );
        let replay = engine.run(seeded()?)?;
        assert_eq!(first.to_vec_f32()?, replay.to_vec_f32()?);
        for key in [
            "stochastic_sampling",
            "invert_sigmas",
            "use_dynamic_shifting",
        ] {
            let mut cfg = scheduler.clone();
            cfg[key] = json!(true);
            write(root, "scheduler/scheduler_config.json", cfg);
            assert!(build(96, None).is_err());
        }
    }
    Ok(())
}

#[test]
fn flow_text_towers_are_shared_across_steps_and_images() -> Result<()> {
    for (sd3, with_t5) in [(true, false), (true, true), (false, true)] {
        let root = if sd3 {
            sd3::snapshot_dims(with_t5, "F32", 2, 32, 24)
        } else {
            aura::snapshot_width("F32", 2, 32)
        };
        let p = root.path();
        let decoder = super::super::vae::decoder_fixture(Pipeline::StableDiffusionPipeline, 2);
        let mut cfg: Value = read_json(&decoder.path().join("vae/config.json"), Limits::default())?;
        cfg["scaling_factor"] = json!(0.75);
        cfg["shift_factor"] = json!(if sd3 { 0.125 } else { 0. });
        write(p, "vae/config.json", cfg);
        let weights = "vae/diffusion_pytorch_model.safetensors";
        fs::copy(decoder.path().join(weights), p.join(weights))?;
        write(
            p,
            "scheduler/scheduler_config.json",
            json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":3.,"use_dynamic_shifting":false}),
        );
        let mut index = if sd3 {
            let idx = json!({"_class_name":"StableDiffusion3Pipeline",
            "transformer":["diffusers","SD3Transformer2DModel"],"scheduler":["diffusers","FlowMatchEulerDiscreteScheduler"],"vae":["diffusers","AutoencoderKL"],
            "tokenizer":["transformers","CLIPTokenizer"],"tokenizer_2":["transformers","CLIPTokenizer"],
            "text_encoder":["transformers","CLIPTextModelWithProjection"],"text_encoder_2":["transformers","CLIPTextModelWithProjection"],
            "tokenizer_3":[null,null],"text_encoder_3":[null,null]});
            write_clip_tokenizers(p)?;
            for (folder, width) in [("text_encoder", 8), ("text_encoder_2", 16)] {
                write_clip_tower(p, folder, width, 2, true, "F32");
            }
            idx
        } else {
            json!({"_class_name":"AuraFlowPipeline","transformer":["diffusers","AuraFlowTransformer2DModel"],"scheduler":["diffusers","FlowMatchEulerDiscreteScheduler"],"vae":["diffusers","AutoencoderKL"]})
        };
        if with_t5 {
            let flow = flow_text_snapshot()?;
            for (folder, class) in [
                ("tokenizer", "T5TokenizerFast"),
                (
                    "text_encoder",
                    if sd3 {
                        "T5EncoderModel"
                    } else {
                        "UMT5EncoderModel"
                    },
                ),
            ] {
                let key = if sd3 {
                    format!("{folder}_3")
                } else {
                    folder.to_string()
                };
                fs::rename(flow.path().join(format!("{folder}_2")), p.join(&key))?;
                index[key] = json!(["transformers", class]);
            }
            if !sd3 {
                let file = "text_encoder/config.json";
                let mut cfg: Value = read_json(&p.join(file), Limits::default())?;
                cfg["model_type"] = json!("umt5");
                cfg["architectures"] = json!(["UMT5EncoderModel"]);
                cfg["feed_forward_proj"] = json!("relu");
                write(p, file, cfg);
            }
            let file = if sd3 {
                "tokenizer_3/tokenizer_config.json"
            } else {
                "tokenizer/tokenizer_config.json"
            };
            let path = p.join(file);
            let mut config: Value = read_json(&path, Limits::default())?;
            config["backend"] = json!("tokenizers");
            write(p, file, config);
        }
        write(p, "model_index.json", index.clone());
        let build_mode = |scale, mode| {
            let mut o = media_options(mode, 2, 2);
            o.max_output_pixels = 192;
            o.latent_height = Some(4);
            o.latent_width = Some(6);
            o.guidance_scale = scale;
            // The small source limits the default length below the pipeline default.
            o.t5_tokens = None;
            import_program(p, Arc::new(Admission), o)
        };
        let build = |scale| build_mode(scale, NoiseInput::Supplied);
        let dir = tempdir()?;
        let mut engine = sampler(dir.path(), build(Some(4.))?)?;
        let req = |batch: usize| -> Result<_> {
            Ok(Request::text("ab".into()).with_input(
                "noise",
                Tensor::from_slice_f32(&data(48).repeat(batch), &[batch as i64, 2, 4, 6])?,
            ))
        };
        let rgb = |engine: &mut Sampler, r| -> Result<_> {
            let outputs = engine.run(r)?;
            let pixels = outputs;
            assert_eq!(pixels.shape(), [2, 3, 8, 12]);
            let v = pixels.to_vec_f32()?;
            if sd3 {
                assert_eq!(v[..288], v[288..]);
            } else {
                for (a, b) in v[..288].iter().zip(&v[288..]) {
                    assert!((a - b).abs() < 1e-6, "batch mismatch {a} != {b}");
                }
            }
            Ok(v)
        };
        let guided = rgb(&mut engine, req(2)?.with_negative_prompt("b"))?;
        let calls = engine.component_invocations();
        for name in ["join_text", "vae", if sd3 { "clip" } else { "padding" }] {
            assert_eq!(calls[name], 1);
        }
        assert_eq!(calls.get("clip2").copied().unwrap_or(0), u64::from(sd3));
        assert_eq!(calls["transformer"], 2);
        assert_eq!(calls.get("t5").copied().unwrap_or(0), u64::from(with_t5));
        let dir2 = tempdir()?;
        let mut single = sampler(dir2.path(), build(None)?)?;
        let positive = rgb(&mut single, req(2)?)?;
        assert_ne!(positive, guided);
        assert_eq!(single.component_invocations()["prepare_positive"], 2);
        let override_cfg = req(2)?
            .with_negative_prompt("b")
            .with_input("guidance_scale", Tensor::from_slice_f32(&[4.], &[])?);
        assert_eq!(rgb(&mut single, override_cfg)?, guided);
        assert_eq!(single.component_invocations()["guidance"], 2);
        assert_eq!(rgb(&mut single, req(2)?)?, positive);
        for scale in [0., 1.] {
            let request = req(2)?
                .with_negative_prompt("b")
                .with_input("guidance_scale", Tensor::from_slice_f32(&[scale], &[])?);
            let actual = rgb(&mut engine, request)?;
            let calls = engine.component_invocations();
            assert_eq!(calls["prepare_positive"], 2);
            assert_eq!(calls.get("guidance").copied().unwrap_or(0), 0);
            for (a, b) in actual.iter().zip(&positive) {
                assert!((a - b).abs() < 2e-5);
            }
        }
        let one = || -> Result<_> { Ok(req(1)?.with_negative_prompt("b")) };
        let output = engine.run(one()?)?;
        let pixels = output;
        assert_eq!(pixels.shape(), [1, 3, 8, 12]);
        for (a, b) in pixels.to_vec_f32()?.iter().zip(&guided[..288]) {
            assert!((a - b).abs() < 3e-5);
        }
        assert!(
            engine
                .run(one()?.with_input("batch", Tensor::from_slice_i64(&[2], &[])?))
                .is_err()
        );
        if with_t5 {
            let short = req(2)?
                .with_negative_prompt("b")
                .with_input("t5_tokens", Tensor::from_slice_i64(&[2], &[])?);
            let actual = rgb(&mut engine, short)?;
            assert_ne!(actual, guided);
        }
        let replay = rgb(&mut engine, req(2)?.with_negative_prompt("b"))?;
        assert_eq!(replay, guided);
        assert_eq!(engine.component_invocations()["guidance"], 2);
        if with_t5 {
            let doc: Value = read_json(
                &dir.path().join(if sd3 {
                    "bundle/portable/tokenizer_3.json"
                } else {
                    "bundle/portable/tokenizer.json"
                }),
                Limits::default(),
            )?;
            assert_eq!(
                doc["pre_tokenizer"]["pretokenizers"][1]["type"],
                "Metaspace"
            );
        }
        let mode = NoiseInput::ImageEdit { strength: 0.25 };
        {
            let dst = tempdir()?;
            let artifact = build_mode(None, mode)?;
            let pipeline = artifact.metadata().unwrap().declaration().document();
            let text = &pipeline.programs["text2image_supplied"];
            assert_eq!(pipeline.programs.len(), 6);
            assert!(!text.inputs.contains_key("source_image"));
            assert!(!text.inputs.contains_key("strength"));
            let resolved = artifact.metadata().unwrap();
            let uses_encoder = |entry| {
                resolved
                    .program(entry)
                    .unwrap()
                    .components
                    .iter()
                    .any(|id| resolved.components()[id.0].0 == "encoder")
            };
            assert!(uses_encoder("supplied"));
            assert!(!uses_encoder("text2image_supplied"));
            assert!(!uses_encoder("latent2image_seeded"));
            let mut edit = sampler(dst.path(), artifact)?;
            let source = || -> Result<_> {
                Ok(req(2)?.with_input(
                    "source_image",
                    Tensor::from_slice_f32(&vec![0.5; 576], &[2, 3, 8, 12])?,
                ))
            };
            let edited = rgb(&mut edit, source()?)?;
            assert_eq!(edit.component_invocations()["encoder"], 1);
            assert_eq!(edit.component_invocations()["transformer"], 1);
            let full = source()?.with_input("strength", Tensor::from_slice_f32(&[1.], &[])?);
            assert_eq!(rgb(&mut edit, full)?, positive);
            let longer = source()?
                .with_input("steps", Tensor::from_slice_i64(&[5], &[])?)
                .with_input("strength", Tensor::from_slice_f32(&[0.5], &[])?);
            rgb(&mut edit, longer)?;
            assert_eq!(edit.component_invocations()["transformer"], 3);
            let text = edit.named(Some("text2image"), req(2)?)?;
            assert_eq!(text.to_vec_f32()?, positive);
            assert!(
                edit.run(source()?.with_input("strength", Tensor::from_slice_f32(&[0.], &[])?))
                    .is_err()
            );
            assert_eq!(rgb(&mut edit, source()?)?, edited);
            let latent_dir = tempdir()?;
            let mut latent = sampler(
                latent_dir.path(),
                build_mode(None, NoiseInput::Edit { strength: 0.25 })?,
            )?;
            let latent_req = || -> Result<_> {
                Ok(req(2)?.with_input(
                    "source_latent",
                    Tensor::from_slice_f32(&[0.; 96], &[2, 2, 4, 6])?,
                ))
            };
            let expected = rgb(&mut latent, latent_req()?)?;
            let actual = edit.named(Some("latent2image"), latent_req()?)?;
            assert_eq!(actual.to_vec_f32()?, expected);
            assert!(edit.named(Some("latent2image"), source()?).is_err());
            assert_eq!(rgb(&mut edit, source()?)?, edited);
            assert_eq!(latent.component_invocations()["transformer"], 1);
        }
        if sd3 {
            let mut saved = index.clone();
            saved["_class_name"] = json!("StableDiffusion3Img2ImgPipeline");
            write(p, "model_index.json", saved);
            check_defaults(&build(None)?, 0.6, 7.);
            check_defaults(
                &build_mode(Some(2.), NoiseInput::ImageEdit { strength: 0.5 })?,
                0.5,
                2.,
            );
        }
        index[if sd3 { "tokenizer_3" } else { "tokenizer" }] =
            json!(["transformers", "CLIPTokenizer"]);
        write(p, "model_index.json", index);
        assert!(build(None).is_err());
    }
    Ok(())
}

fn patch_pipeline(root: &Path, name: &str, class: &str) -> Result<(TempDir, Inventory)> {
    let decoder = super::super::vae::decoder_fixture(Pipeline::StableDiffusionPipeline, 2);
    let mut inventory = inspect_diffusers(decoder.path(), Limits::default())?;
    let vae = inventory.components.get_mut(&Role::Autoencoder).unwrap();
    vae.config["scaling_factor"] = json!(0.75);
    vae.config["shift_factor"] = json!(0.);
    write(root, "vae/config.json", vae.config.clone());
    let weights = "vae/diffusion_pytorch_model.safetensors";
    fs::copy(decoder.path().join(weights), root.join(weights))?;
    write(
        root,
        "model_index.json",
        json!({"_class_name":name,"transformer":["diffusers",class],"scheduler":["diffusers","DDIMScheduler"],"vae":["diffusers","AutoencoderKL"]}),
    );
    write(
        root,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"DDIMScheduler","num_train_timesteps":20,"beta_start":0.01,"beta_end":0.02,"beta_schedule":"linear","clip_sample":false,"set_alpha_to_one":true}),
    );
    Ok((decoder, inventory))
}

fn check_patch_edit(
    root: &Path,
    generation: &str,
    request: impl Fn() -> Result<Request>,
    expected: &[f32],
) -> Result<()> {
    let mut o = media_options(NoiseInput::ImageEdit { strength: 0.5 }, 1, 2);
    o.latent_height = Some(4);
    o.latent_width = Some(6);
    o.max_output_pixels = 192;
    if generation == "text2image" {
        o.t5_tokens = std::num::NonZeroUsize::new(7);
    }
    let dir = tempdir()?;
    let mut engine = sampler(dir.path(), import_program(root, Arc::new(Admission), o)?)?;
    let text = engine.named(Some(generation), request()?)?;
    assert_eq!(text.to_vec_f32()?, expected);
    let source = || -> Result<_> {
        Ok(request()?.with_input(
            "source_image",
            Tensor::from_slice_f32(&[0.5; 288], &[1, 3, 8, 12])?,
        ))
    };
    let image = engine.run(source()?)?;
    assert_eq!(image.shape(), [1, 3, 8, 12]);
    assert_eq!(engine.component_invocations()["encoder"], 1);
    assert_eq!(engine.component_invocations()["transformer"], 1);
    let longer = source()?.with_input("steps", Tensor::from_slice_i64(&[5], &[])?);
    engine.run(longer)?;
    assert_eq!(engine.component_invocations()["transformer"], 2);
    let latent = request()?.with_input(
        "source_latent",
        Tensor::from_slice_f32(&[0.; 48], &[1, 2, 4, 6])?,
    );
    let result = engine.named(Some("latent2image"), latent)?;
    assert_eq!(result.shape(), [1, 3, 8, 12]);
    assert!(
        engine
            .run(source()?.with_input("strength", Tensor::from_slice_f32(&[0.1], &[])?))
            .is_err()
    );
    Ok(())
}

#[test]
fn dit_labels_control_batch_and_guidance() -> Result<()> {
    let dir = patch::snapshot(PatchImageModel::DiT);
    let root = dir.path();
    patch_pipeline(root, "DiTPipeline", "DiTTransformer2DModel")?;
    let mut o = media_options(NoiseInput::Supplied, 1, 2);
    o.latent_height = None;
    o.latent_width = None;
    o.max_output_pixels = 192;
    let dst = tempdir()?;
    let mut engine = sampler(dst.path(), import_program(root, Arc::new(Admission), o)?)?;
    let request = |labels: &[i64]| -> Result<_> {
        Ok(Request::default()
            .with_input(
                "class_labels",
                Tensor::from_slice_i64(labels, &[labels.len() as i64])?,
            )
            .with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
    };
    let wide =
        engine.run(request(&[2])?.with_input("width", Tensor::from_slice_i64(&[12], &[])?))?;
    check_patch_edit(root, "class2image", || request(&[2]), &wide.to_vec_f32()?)?;
    let first = engine.run(request(&[0, 9])?)?;
    let rgb = first;
    assert_eq!(rgb.shape(), [2, 3, 8, 8]);
    assert_eq!(engine.component_invocations()["guidance"], 2);
    assert_eq!(engine.component_invocations()["label_groups"], 1);
    let positive = engine.run(
        request(&[0])?
            .with_input("batch", Tensor::from_slice_i64(&[2], &[])?)
            .with_input("width", Tensor::from_slice_i64(&[12], &[])?)
            .with_input("guidance_scale", Tensor::from_slice_f32(&[1.], &[])?),
    )?;
    assert_eq!(positive.shape(), [2, 3, 8, 12]);
    assert_eq!(engine.component_invocations()["prepare_positive"], 2);
    let replay = engine.run(request(&[0, 9])?)?;
    assert_eq!(rgb.to_vec_f32()?, replay.to_vec_f32()?);
    for labels in [&[-1][..], &[10], &[], &[0, 1]] {
        let req = request(labels)?.with_input("batch", Tensor::from_slice_i64(&[1], &[])?);
        assert!(engine.run(req).is_err(), "{labels:?}");
    }
    Ok(())
}

#[test]
fn fixed_variance_patch_workflows_match_framewise_reference() -> Result<()> {
    for (name, class, kind, frames) in [
        (
            "LattePipeline",
            "LatteTransformer3DModel",
            PatchImageModel::Latte { text_tokens: 3 },
            3usize,
        ),
        (
            "PixArtAlphaPipeline",
            "PixArtTransformer2DModel",
            PatchImageModel::PixArt { text_tokens: 3 },
            1,
        ),
        (
            "PixArtAlphaPipeline",
            "Transformer2DModel",
            PatchImageModel::PixArt { text_tokens: 3 },
            1,
        ),
        (
            "PixArtSigmaPipeline",
            "PixArtTransformer2DModel",
            PatchImageModel::PixArt { text_tokens: 3 },
            1,
        ),
    ] {
        let dir = patch::snapshot_width(kind, 32);
        let root = dir.path();
        if class == "Transformer2DModel" {
            patch::original_pixart(root)?;
        }
        let (_decoder, inventory) = patch_pipeline(root, name, class)?;
        let build = |budget| {
            let mut o = media_options(NoiseInput::Supplied, 1, 2);
            o.max_output_pixels = budget;
            o.guidance_scale = Some(3.);
            o.latent_height = None;
            o.latent_width = None;
            import_conditioned_patch(root, 3, Arc::new(Admission), o)
        };
        assert!(build(frames * 64 - 1).is_err());
        let dst = tempdir()?;
        let mut engine = sampler(dst.path(), build(frames * 64)?)?;
        let shape = if frames > 1 {
            vec![1, 2, frames, 4, 4]
        } else {
            vec![1, 2, 4, 4]
        };
        let noise = data(32 * frames);
        let captions = data(192);
        let req = || -> Result<_> {
            Ok(Request::default()
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(
                        &noise,
                        &shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
                    )?,
                )
                .with_input(
                    "encoder_hidden_states",
                    Tensor::from_slice_f32(&captions, &[2, 3, 32])?,
                ))
        };
        let outputs = engine.run(req()?.with_input("steps", Tensor::from_slice_i64(&[1], &[])?))?;
        let image = outputs;
        assert_eq!(image.shape(), [frames as i64, 3, 8, 8]);
        let session = |m: ComponentGraph| -> Result<_> {
            Ok(InferenceSession::builder()
                .model_graph_with_keyed_weights(m.graph, m.weights.keyed_files())
                .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
                .build()?)
        };
        let mut dit = session(kind.import(
            &root.join("transformer"),
            1,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )?)?;
        let mut vae = session(
            inventory
                .import_decoder(
                    None,
                    WeightLimits::default(),
                    dance::limits(),
                    Arc::new(Admission),
                )?
                .component,
        )?;
        let predict = |dit: &mut InferenceSession, ctx: &[f32]| -> Result<_> {
            Ok(dit.run(&[
                ("sample", &CpuTensor::from_f32(&shape, &noise)?),
                ("timestep", &CpuTensor::from_f32(&[1], &[0.])?),
                (
                    "encoder_hidden_states",
                    &CpuTensor::from_f32(&[1, 3, 32], ctx)?,
                ),
            ])?[0]
                .to_vec_f32())
        };
        let neg = predict(&mut dit, &captions[..96])?;
        let pos = predict(&mut dit, &captions[96..])?;
        assert_eq!(neg.len(), 2 * noise.len());
        let actual = image.to_vec_f32()?;
        for frame in 0..frames {
            let latent = (0..32)
                .map(|idx| {
                    let i = (idx / 16 * frames + frame) * 16 + idx % 16;
                    let eps = neg[i] + 3. * (pos[i] - neg[i]);
                    (noise[i] - 0.1 * eps) / 0.99f32.sqrt() / 0.75
                })
                .collect::<Vec<_>>();
            let expected = vae.run(&[("latent", &CpuTensor::from_f32(&[1, 2, 4, 4], &latent)?)])?
                [0]
            .to_vec_f32();
            for (x, y) in actual[frame * 192..].iter().zip(expected) {
                assert!(
                    (x - (0.5 * y + 0.5).clamp(0., 1.)).abs() < 3e-5,
                    "{name} frame {frame}: {x} vs {y}"
                );
            }
        }
        assert_eq!(engine.component_invocations()["transformer"], 1);
        engine.run(req()?)?;
        assert_eq!(engine.component_invocations()["transformer"], 2);
        let flow = flow_text_snapshot()?;
        for folder in ["tokenizer", "text_encoder"] {
            fs::rename(flow.path().join(format!("{folder}_2")), root.join(folder))?;
        }
        let mut index: Value = read_json(&root.join("model_index.json"), Limits::default())?;
        index["text_encoder"] = json!(["transformers", "T5EncoderModel"]);
        index["tokenizer"] = json!(["transformers", "T5Tokenizer"]);
        if class == "Transformer2DModel" {
            index["scheduler"][1] = json!("DPMSolverMultistepScheduler");
            fs::write(root.join("scheduler/scheduler_config.json"), MIDPOINT)?;
        }
        write(root, "model_index.json", index);
        let cfg = "tokenizer/tokenizer_config.json";
        let mut tokenizer: Value = read_json(&root.join(cfg), Limits::default())?;
        tokenizer["model_max_length"] = json!(96);
        write(root, cfg, tokenizer);
        let raw = |tokens| -> Result<Sampler> {
            let mut o = media_options(NoiseInput::Supplied, 1, 2);
            o.max_output_pixels = frames * 64;
            o.guidance_scale = Some(3.);
            o.latent_width = None;
            o.latent_height = None;
            o.t5_tokens = std::num::NonZeroUsize::new(tokens);
            // Keep the package alive for lazy component loads.
            let path = dst.path().join(format!("text-{tokens}"));
            fs::create_dir(&path)?;
            sampler(&path, import_program(root, Arc::new(Admission), o)?)
        };
        let generate = |engine: &mut Sampler,
                        text: &str,
                        positive: bool,
                        length: Option<i64>|
         -> Result<Vec<f32>> {
            let r = Request::text(text.into())
                .with_negative_prompt("b")
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(
                        &noise,
                        &shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
                    )?,
                );
            let r = if let Some(n) = length {
                r.with_input("t5_tokens", Tensor::from_slice_i64(&[n], &[])?)
            } else {
                r
            };
            let r = if positive {
                r.with_input("guidance_scale", Tensor::from_slice_f32(&[1.], &[])?)
            } else {
                r
            };
            let out = engine.run(r)?;
            let calls = engine.component_invocations();
            assert_eq!(
                calls[if positive {
                    "prepare_positive"
                } else {
                    "guidance"
                }],
                2
            );
            assert_eq!(
                calls
                    .get(if positive {
                        "guidance"
                    } else {
                        "prepare_positive"
                    })
                    .copied()
                    .unwrap_or(0),
                0
            );
            for stage in ["t5", "join_text", "vae"] {
                assert_eq!(calls[stage], 1);
            }
            assert_eq!(calls["transformer"], 2);
            Ok(out.to_vec_f32()?)
        };
        let mut padded = raw(96)?;
        let a = generate(&mut padded, " AB ", false, None)?;
        // Cross the first 32-token boundary and then reuse the short shape.
        let long = "ab".repeat(20);
        let full = generate(&mut padded, &long, false, None)?;
        assert_eq!(full, generate(&mut padded, &long, false, Some(64))?);
        assert_eq!(a, generate(&mut padded, "ab", false, Some(32))?);
        let b = generate(&mut raw(3)?, "ab", false, None)?;
        assert_eq!(b, generate(&mut padded, "ab", false, Some(3))?);
        for n in [1, 513] {
            assert!(generate(&mut padded, "ab", false, Some(n)).is_err());
        }
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 3e-5, "{name}: {x} vs {y}");
        }
        generate(&mut padded, "ab", true, None)?;
        assert_eq!(a, generate(&mut padded, " AB ", false, None)?);
        assert_ne!(a, generate(&mut padded, "ba", false, None)?);

        // A checkpoint trained on a 2x2 patch grid can render a 2x3 grid.
        // Keep the original height and account for every decoded frame.
        let wide = |width, pixels| {
            let mut o = media_options(NoiseInput::Supplied, 1, 2);
            o.latent_height = None;
            o.latent_width = Some(width);
            o.max_output_pixels = pixels;
            o.t5_tokens = std::num::NonZeroUsize::new(7);
            import_program(root, Arc::new(Admission), o)
        };
        assert!(wide(5, frames * 96).is_err());
        assert!(wide(6, frames * 96 - 1).is_err());
        let path = dst.path().join("wide");
        fs::create_dir(&path)?;
        let mut engine = sampler(&path, wide(6, frames * 96)?)?;
        let request = || -> Result<_> {
            Ok(Request::text("ab".into()).with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let out = engine.run(request()?)?;
        assert_eq!(out.shape(), [frames as i64, 3, 8, 12]);

        let first = out.to_vec_f32()?;
        if frames == 1 {
            check_patch_edit(root, "text2image", request, &first)?;
        } else {
            let mut o = media_options(NoiseInput::ImageEdit { strength: 0.5 }, 1, 2);
            o.latent_height = None;
            o.latent_width = Some(6);
            o.max_output_pixels = frames * 96;
            o.t5_tokens = std::num::NonZeroUsize::new(7);
            check_video_edit(
                import_program(root, Arc::new(Admission), o)?,
                request,
                &first,
                [2, 4, 6],
            )?;
        }
        assert_eq!(engine.component_invocations()["prepare_positive"], 2);
        let guided = request()?
            .with_negative_prompt("b")
            .with_input("guidance_scale", Tensor::from_slice_f32(&[3.], &[])?);
        let result = engine.run(guided)?;
        assert_eq!(engine.component_invocations()["guidance"], 2);
        assert_ne!(result.to_vec_f32()?, first);
        assert_eq!(engine.run(request()?)?.to_vec_f32()?, first);
        let size = |h, w| -> Result<_> {
            Ok(request()?
                .with_input("height", Tensor::from_slice_i64(&[h], &[])?)
                .with_input("width", Tensor::from_slice_i64(&[w], &[])?))
        };
        if frames == 1 {
            let pair = |w| -> Result<_> {
                Ok(size(8, w)?.with_input("batch", Tensor::from_slice_i64(&[2], &[])?))
            };
            assert!(engine.run(pair(8)?).is_err());
            let two = engine.run(pair(4)?)?;
            let images = two;
            assert_eq!(images.shape(), [2, 3, 8, 4]);
            let rgb = images.to_vec_f32()?;
            assert_ne!(rgb[..96], rgb[96..]);
            assert_eq!(engine.component_invocations()["t5"], 1);
        }
        let tall = engine.run(size(12, 8)?)?;
        assert_eq!(tall.shape(), [frames as i64, 3, 12, 8]);
        for (h, w) in [(8, 10), (12, 12), (0, 8), (i64::MAX, 8)] {
            assert!(engine.run(size(h, w)?).is_err());
        }
        let supplied = || -> Result<_> {
            let mut req = request()?;
            req.inputs.remove("seed");
            Ok(req.with_input(
                "noise",
                Tensor::from_slice_f32(
                    &noise,
                    &shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
                )?,
            ))
        };
        assert!(
            engine
                .run(supplied()?.with_input("width", Tensor::from_slice_i64(&[12], &[])?))
                .is_err()
        );
        if frames > 1 {
            let selected = |n| -> Result<_> {
                Ok(request()?.with_input("output_frames", Tensor::from_slice_i64(&[n], &[])?))
            };
            let all = engine.run(selected(3)?)?;
            assert_eq!(all.to_vec_f32()?, first);
            assert_eq!(
                engine
                    .component_invocations()
                    .get("latent_frames")
                    .copied()
                    .unwrap_or(0),
                0
            );
            let preview = engine.run(selected(2)?)?;
            let rgb = preview;
            assert_eq!(rgb.shape(), [2, 3, 8, 12]);
            let row = first.len() / frames;
            for (a, b) in rgb
                .to_vec_f32()?
                .iter()
                .zip(first[..row].iter().chain(&first[2 * row..]))
            {
                assert!((a - b).abs() < 3e-5);
            }
            assert_eq!(engine.component_invocations()["latent_frames"], 1);
            assert_eq!(engine.component_invocations()["vae"], 1);
            for n in [0, 1, 4, i64::MAX] {
                assert!(engine.run(selected(n)?).is_err());
            }
            let clip = |t| -> Result<_> {
                Ok(size(12, 12)?.with_input("batch", Tensor::from_slice_i64(&[t], &[])?))
            };
            // Two larger frames fit the same budget as three default frames.
            for t in [2, 1, 2] {
                let out = engine.run(clip(t)?)?;
                assert_eq!(out.shape(), [t, 3, 12, 12]);
            }
            for t in [0, 3, i64::MAX] {
                assert!(engine.run(clip(t)?).is_err());
            }
            let mut short = supplied()?;
            short.inputs.insert(
                "noise".into(),
                Tensor::from_slice_f32(&data(64), &[1, 2, 2, 4, 4])?,
            );
            let out = engine.run(short)?;
            assert_eq!(out.shape(), [2, 3, 8, 8]);
            let wrong = supplied()?.with_input("batch", Tensor::from_slice_i64(&[2], &[])?);
            assert!(engine.run(wrong).is_err());
            // All frames count toward the pixel budget even with explicit noise.
            for (t, side) in [(frames, 6usize), (frames + 1, 4)] {
                let mut req = supplied()?;
                req.inputs.insert(
                    "noise".into(),
                    Tensor::from_slice_f32(
                        &data(2 * t * side * side),
                        &[1, 2, t as i64, side as i64, side as i64],
                    )?,
                );
                assert!(engine.run(req).is_err());
            }
        }
        let square = engine.run(supplied()?)?;
        assert_eq!(square.shape(), [frames as i64, 3, 8, 8]);
        let replay = engine.run(request()?)?;
        assert_eq!(replay.to_vec_f32()?, first);
        assert_eq!(engine.component_invocations()["patch_positions"], 1);
    }
    Ok(())
}

const MIDPOINT: &str = r#"{
        "_class_name":"DPMSolverMultistepScheduler", "num_train_timesteps":1000,
        "beta_start":0.0001,"beta_end":0.02,"beta_schedule":"linear",
        "algorithm_type":"dpmsolver++","solver_order":2,"solver_type":"midpoint",
        "lambda_min_clipped": -Infinity,"prediction_type":"epsilon",
        "timestep_spacing":"linspace","variance_type":null,
        "use_lu_lambdas":false,"lower_order_final":true,"euler_at_final":false
    }"#;

#[test]
fn pixart_midpoint_replays_runtime_steps_without_shared_history() -> Result<()> {
    let dir = patch::snapshot_width(PatchImageModel::PixArt { text_tokens: 3 }, 32);
    let root = dir.path();
    patch::original_pixart(root)?;
    let _decoder = patch_pipeline(root, "PixArtAlphaPipeline", "Transformer2DModel")?;
    let mut index: Value = read_json(&root.join("model_index.json"), Limits::default())?;
    index["scheduler"][1] = json!("DPMSolverMultistepScheduler");
    write(root, "model_index.json", index);
    let cfg = MIDPOINT;
    let path = root.join("scheduler/scheduler_config.json");
    let build = || {
        let mut o = media_options(NoiseInput::Supplied, 1, 4);
        o.max_output_pixels = 64;
        o.guidance_scale = Some(3.);
        o.latent_height = None;
        o.latent_width = None;
        import_conditioned_patch(root, 3, Arc::new(Admission), o)
    };
    for (key, bad) in [
        ("midpoint", "heun"),
        ("epsilon", "sample"),
        ("-Infinity", "0.5"),
        ("0.0001", "-Infinity"),
        ("dpmsolver++", "sde-dpmsolver++"),
    ] {
        fs::write(&path, cfg.replace(key, bad))?;
        assert!(build().is_err(), "{bad}");
    }
    fs::write(&path, cfg)?;
    let dst = tempdir()?;
    let mut engine = sampler(dst.path(), build()?)?;
    assert_eq!(fs::read_to_string(&path)?, cfg);
    let mut run = |steps: i64| -> Result<Vec<f32>> {
        let req = Request::default()
            .with_input("noise", Tensor::from_slice_f32(&data(32), &[1, 2, 4, 4])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&data(192), &[2, 3, 32])?,
            )
            .with_input("steps", Tensor::from_slice_i64(&[steps], &[])?);
        let out = engine.run(req)?;
        let image = out;
        assert_eq!(image.shape(), [1, 3, 8, 8]);
        Ok(image.to_vec_f32()?)
    };
    let a = run(4)?;
    assert!(a.iter().all(|x| x.is_finite()));
    assert_ne!(a, run(2)?);
    assert_eq!(a, run(4)?);
    assert!(run(1000).is_err());
    Ok(())
}
fn check_video_edit(
    model: Product,
    request: impl Fn() -> Result<Request>,
    expected: &[f32],
    [channels, h, w]: [i64; 3],
) -> Result<()> {
    let dir = tempdir()?;
    let mut engine = sampler(dir.path(), model)?;
    let generated = engine.named(Some("text2video"), request()?)?;
    assert_eq!(generated.to_vec_f32()?, expected);
    let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
    let source = || -> Result<_> {
        Ok(request()?.with_input(
            "source_image",
            Tensor::from_slice_f32(
                &vec![0.5; (2 * 3 * h * w * 4) as usize],
                &[2, 3, 2 * h, 2 * w],
            )?,
        ))
    };
    let rgb = engine.run(source()?)?;
    assert_eq!(rgb.shape(), [2, 3, 2 * h, 2 * w]);
    assert_eq!(engine.component_invocations()["encoder"], 1);
    assert!(
        engine
            .run(source()?.with_input("batch", scalar(3)?))
            .is_err()
    );
    let changed = source()?
        .with_input("steps", scalar(5)?)
        .with_input("strength", Tensor::from_slice_f32(&[0.8], &[])?);
    let edited = engine.run(changed)?;
    assert_ne!(edited.to_vec_f32()?, rgb.to_vec_f32()?);
    let values: Vec<_> = (0..3 * channels * h * w)
        .map(|i| (i % 17) as f32 / 17.)
        .collect();
    let latent = || -> Result<_> {
        Ok(request()?.with_input(
            "source_latent",
            Tensor::from_slice_f32(&values, &[3, channels, h, w])?,
        ))
    };
    let all = engine.named(Some("latent2video"), latent()?)?;
    let all = all.to_vec_f32()?;
    let result = engine.named(
        Some("latent2video"),
        latent()?.with_input("output_frames", scalar(2)?),
    )?;
    let selected = result;
    assert_eq!(selected.shape(), [2, 3, 2 * h, 2 * w]);
    let pixels = selected.to_vec_f32()?;
    let frame = all.len() / 3;
    assert_eq!(pixels[..frame], all[..frame]);
    assert_eq!(pixels[frame..], all[2 * frame..]);
    Ok(())
}
