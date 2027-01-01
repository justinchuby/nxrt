mod checker;
mod control;
mod inpaint;
mod isolation;
mod precision;
mod sampler;
mod traces;
mod volume;
use super::*;
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    PipelineGenerateRequest,
};
use nxrt_model_io::Value as Tensor;
use nxrt_model_io::{ModelFormat, WeightExport, WorkflowPackage};
use precision::References;
use sampler::{Request, Sampler, sampler, tokens};
use std::sync::Arc;

fn workflow_product(
    export: DiffusersExport,
) -> nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore> {
    let DiffusersExport::Workflow(product) = export else {
        panic!("expected a workflow")
    };
    *product
}

fn import_token_pipeline(
    root: &Path,
    admission: Arc<dyn nxrt_loader::ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>> {
    crate::import_token_pipeline(root, admission, options).map(workflow_product)
}

fn import_diffusers(
    root: &Path,
    admission: Arc<dyn nxrt_loader::ExternalMappingAdmission>,
    options: TokenPipelineOptions,
) -> Result<nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>> {
    crate::import_diffusers(root, admission, options).map(workflow_product)
}

fn data(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 17) as f32 - 8.) / 32.).collect()
}

// Compact and explicitly repeated prompts change the CLIP matrix dimensions.
// Allow FP32 accumulation differences only across these two executions.
fn assert_prompt_batch_parity(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 1e-6, "pixel {i}: {a} vs {b}");
    }
}

fn snapshot(xl: bool) -> TempDir {
    snapshot_with_storage(xl, "F32")
}
fn snapshot_with_storage(xl: bool, storage: &str) -> TempDir {
    image_snapshot(unet::checkpoint(xl, storage), xl, storage)
}
fn image_snapshot(root: TempDir, xl: bool, storage: &str) -> TempDir {
    let p = root.path();
    let decoder = vae::decoder_with_storage(
        if xl {
            Pipeline::StableDiffusionXLPipeline
        } else {
            Pipeline::StableDiffusionPipeline
        },
        4,
        storage,
    );
    for name in ["config.json", "diffusion_pytorch_model.safetensors"] {
        let relative = Path::new("vae").join(name);
        fs::rename(decoder.path().join(&relative), p.join(&relative)).unwrap();
    }
    let scheduler = if xl {
        "EulerDiscreteScheduler"
    } else {
        "DDIMScheduler"
    };
    let mut index: Value = read_json(&p.join("model_index.json"), Limits::default()).unwrap();
    index["scheduler"] = json!(["diffusers", scheduler]);
    write(p, "model_index.json", index);
    write(
        p,
        "scheduler/scheduler_config.json",
        json!({"_class_name":scheduler,"num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear","steps_offset":1,"set_alpha_to_one":false,"clip_sample":false,"timestep_spacing":"leading"}),
    );
    let layers = if xl { 2 } else { 1 };
    for (folder, width, projected) in [("text_encoder", 8, false), ("text_encoder_2", 16, true)]
        .into_iter()
        .take(if xl { 2 } else { 1 })
    {
        write_clip_tower(p, folder, width, layers, projected, storage);
    }
    root
}

fn write_clip_tower(
    p: &Path,
    folder: &str,
    width: usize,
    layers: usize,
    projected: bool,
    storage: &str,
) {
    let dtype = match storage {
        "F32" => "float32",
        "F16" => "float16",
        "BF16" => "bfloat16",
        _ => unreachable!(),
    };
    let class = if projected {
        "CLIPTextModelWithProjection"
    } else {
        "CLIPTextModel"
    };
    write(
        p,
        &format!("{folder}/config.json"),
        json!({"model_type":"clip_text_model","architectures":[class],"dtype":dtype,"vocab_size":16,"max_position_embeddings":3,"hidden_size":width,"num_attention_heads":2,"intermediate_size":width*2,"num_hidden_layers":layers,"projection_dim":width,"eos_token_id":2,"hidden_act":if projected{"gelu"}else{"quick_gelu"}}),
    );
    component_weights(
        &p.join(folder).join("model.safetensors"),
        storage,
        data,
        |pair| {
            pair("text_model.embeddings.token_embedding", &[16, width], false);
            pair(
                "text_model.embeddings.position_embedding",
                &[3, width],
                false,
            );
            pair("text_model.final_layer_norm", &[width], true);
            for j in 0..layers {
                let n = format!("text_model.encoder.layers.{j}");
                for key in ["layer_norm1", "layer_norm2"] {
                    pair(&format!("{n}.{key}"), &[width], true);
                }
                for key in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    pair(&format!("{n}.self_attn.{key}"), &[width, width], true);
                }
                pair(&format!("{n}.mlp.fc1"), &[width * 2, width], true);
                pair(&format!("{n}.mlp.fc2"), &[width, width * 2], true);
            }
            if projected {
                pair("text_projection", &[width, width], false);
            }
        },
    );
}

#[test]
fn checkpoint_precision_text_to_pixels() -> Result<()> {
    for xl in [false, true] {
        let run = |storage, legacy| -> Result<Vec<f32>> {
            let root = snapshot_with_storage(xl, storage);
            if legacy {
                for folder in ["text_encoder", "text_encoder_2"]
                    .into_iter()
                    .take(1 + usize::from(xl))
                {
                    let path = root.path().join(folder);
                    let mut config: Value =
                        read_json(&path.join("config.json"), Limits::default())?;
                    config.as_object_mut().unwrap().remove("dtype");
                    config["torch_dtype"] = json!("float32");
                    write(&path, "config.json", config);
                }
            }
            write_clip_tokenizers(root.path())?;
            let mut options = media_options(NoiseInput::Supplied, 1, 2);
            options.guidance_scale = Some(2.);
            let model = import_diffusers(root.path(), Arc::new(Admission), options)?;
            let mut engine = package(root.path(), model)?;
            let request = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
                "ab".into(),
            )))
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
            Ok(engine
                .run_pipeline_outputs(request)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()?)
        };
        let reference = run("F32", false)?;
        for (storage, tolerance) in [("F16", 0.001), ("BF16", 0.006)] {
            let pixels = run(storage, false)?;
            assert_eq!(pixels, run(storage, true)?, "xl={xl}, {storage}");
            assert_eq!(pixels.len(), reference.len());
            let mut max_error = 0.0f32;
            for (&x, &y) in pixels.iter().zip(&reference) {
                assert!((0.0..=1.).contains(&x));
                max_error = max_error.max((x - y).abs());
            }
            assert!(max_error < tolerance, "xl={xl}, {storage}: {max_error}");
        }
    }
    Ok(())
}

#[test]
fn native_token_pipeline() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0.35.2 DDIM eta=0 and Transformers 4.56.2 CLIPTextModel,
    // identical synthetic parameters and noise, two DDIM steps or five PNDM steps with six evaluations.
    let references: [[f32; 180]; 4] = [
        [
            0.38386, 0.401976, 0.378911, 0.376963, 0.388933, 0.389135, 0.387089, 0.392742,
            0.386293, 0.382908, 0.363457, 0.375241, 0.375651, 0.386602, 0.399986, 0.399231,
            0.390462, 0.386593, 0.367839, 0.337521, 0.272336, 0.255865, 0.332616, 0.387646,
            0.377243, 0.350823, 0.338882, 0.336283, 0.336966, 0.35888, 0.352385, 0.442314,
            0.451592, 0.409198, 0.382029, 0.389891, 0.412517, 0.413738, 0.399818, 0.395281,
            0.395649, 0.417334, 0.378224, 0.37862, 0.393803, 0.415756, 0.440946, 0.451339,
            0.445211, 0.404895, 0.39382, 0.378423, 0.305052, 0.288493, 0.333557, 0.36342, 0.362535,
            0.349578, 0.357559, 0.32985, 0.403828, 0.391333, 0.389965, 0.41238, 0.424055, 0.414312,
            0.411653, 0.397332, 0.38191, 0.384678, 0.247369, 0.307824, 0.356045, 0.365492,
            0.320651, 0.311812, 0.337369, 0.338743, 0.36876, 0.400822, 0.479317, 0.493114,
            0.406708, 0.340315, 0.338377, 0.38021, 0.399203, 0.391188, 0.385787, 0.383518,
            0.407177, 0.383086, 0.383661, 0.390025, 0.419958, 0.431094, 0.430414, 0.427234,
            0.412678, 0.397601, 0.34116, 0.262918, 0.229741, 0.266939, 0.287522, 0.261618,
            0.247183, 0.241203, 0.249012, 0.294263, 0.354768, 0.388974, 0.462495, 0.470793,
            0.424061, 0.398748, 0.404602, 0.422398, 0.415236, 0.387371, 0.352989, 0.386125,
            0.377021, 0.32705, 0.297137, 0.322751, 0.32319, 0.327363, 0.368062, 0.361505, 0.46785,
            0.454196, 0.402077, 0.382077, 0.404384, 0.416572, 0.40546, 0.401054, 0.397986,
            0.383742, 0.37365, 0.350274, 0.364921, 0.418513, 0.437399, 0.408238, 0.391122,
            0.387974, 0.364552, 0.356101, 0.340262, 0.302604, 0.347408, 0.40848, 0.38302, 0.340157,
            0.329371, 0.339518, 0.349899, 0.340158, 0.409077, 0.464111, 0.482537, 0.442808,
            0.40209, 0.406855, 0.421028, 0.43038, 0.428635, 0.381025, 0.426316, 0.455136, 0.436216,
            0.414054, 0.405898, 0.41745, 0.431243, 0.429915, 0.418537, 0.425162,
        ],
        [
            0.383812, 0.401925, 0.378875, 0.376933, 0.388902, 0.389104, 0.387062, 0.392722,
            0.386281, 0.382898, 0.363441, 0.375239, 0.375645, 0.386586, 0.399961, 0.399209,
            0.390446, 0.386582, 0.367827, 0.337516, 0.272429, 0.256005, 0.332725, 0.387714,
            0.377295, 0.350878, 0.338933, 0.336319, 0.336986, 0.358892, 0.352426, 0.442327,
            0.451575, 0.40918, 0.382021, 0.389884, 0.412503, 0.413726, 0.399806, 0.395262,
            0.395629, 0.417312, 0.37822, 0.378617, 0.393797, 0.415753, 0.440948, 0.451341, 0.4452,
            0.404889, 0.393798, 0.37837, 0.304997, 0.288451, 0.333551, 0.363435, 0.362536,
            0.349566, 0.357537, 0.329839, 0.403847, 0.391373, 0.390004, 0.412403, 0.424065,
            0.414324, 0.411672, 0.397346, 0.381918, 0.384684, 0.247486, 0.3079, 0.356105, 0.36553,
            0.320705, 0.311865, 0.337406, 0.338765, 0.368776, 0.400825, 0.47924, 0.492972, 0.40658,
            0.340227, 0.338311, 0.380147, 0.399147, 0.39114, 0.385747, 0.383492, 0.407157, 0.38309,
            0.383678, 0.390036, 0.419969, 0.431107, 0.430432, 0.427249, 0.412687, 0.397608,
            0.341137, 0.262898, 0.229731, 0.266948, 0.287544, 0.261636, 0.247192, 0.241209,
            0.24903, 0.294282, 0.354802, 0.389056, 0.462555, 0.470807, 0.424057, 0.398732,
            0.404601, 0.422404, 0.415246, 0.387372, 0.352988, 0.386081, 0.376981, 0.327039,
            0.297143, 0.322751, 0.323182, 0.327359, 0.36806, 0.361508, 0.46778, 0.454101, 0.40201,
            0.382036, 0.404342, 0.416527, 0.405423, 0.401028, 0.39797, 0.383737, 0.37366, 0.350328,
            0.364979, 0.418554, 0.437423, 0.408259, 0.391145, 0.387996, 0.364573, 0.356126,
            0.340272, 0.302642, 0.347456, 0.408514, 0.383032, 0.340162, 0.329376, 0.339525,
            0.349917, 0.340173, 0.409098, 0.464128, 0.482515, 0.442775, 0.402056, 0.406827,
            0.421009, 0.430365, 0.428617, 0.381008, 0.426313, 0.455125, 0.436202, 0.414036,
            0.405889, 0.417449, 0.431245, 0.429916, 0.418535, 0.42516,
        ],
        [
            0.39844, 0.425101, 0.398235, 0.377027, 0.374094, 0.366188, 0.360619, 0.363241,
            0.365113, 0.369716, 0.364736, 0.341475, 0.332714, 0.335054, 0.358796, 0.363605,
            0.366655, 0.380172, 0.37522, 0.358568, 0.244391, 0.213264, 0.263194, 0.323836,
            0.372253, 0.381441, 0.394977, 0.404438, 0.38669, 0.381841, 0.315643, 0.363541,
            0.407795, 0.429923, 0.434268, 0.439265, 0.445845, 0.450464, 0.408512, 0.395673,
            0.434547, 0.50981, 0.518678, 0.519631, 0.525394, 0.531314, 0.513759, 0.510928,
            0.455128, 0.38869, 0.428768, 0.455979, 0.411213, 0.399158, 0.395819, 0.383894,
            0.352339, 0.34292, 0.353844, 0.323842, 0.358873, 0.321032, 0.30122, 0.337619, 0.372535,
            0.381551, 0.401831, 0.395808, 0.397153, 0.392176, 0.280559, 0.310817, 0.37155,
            0.421883, 0.394907, 0.396447, 0.416173, 0.404033, 0.39762, 0.39203, 0.461667, 0.536986,
            0.536841, 0.473602, 0.434372, 0.424197, 0.425214, 0.400075, 0.398042, 0.405171,
            0.467785, 0.460453, 0.429917, 0.403518, 0.392856, 0.382012, 0.37821, 0.368319,
            0.366126, 0.366791, 0.363435, 0.290425, 0.240051, 0.234333, 0.229684, 0.202507,
            0.19707, 0.196581, 0.222719, 0.291459, 0.289607, 0.198637, 0.257682, 0.277615,
            0.262081, 0.264537, 0.319032, 0.357266, 0.357715, 0.409881, 0.374303, 0.419874,
            0.453569, 0.406554, 0.359194, 0.360697, 0.34593, 0.334139, 0.350619, 0.357288,
            0.460003, 0.509405, 0.458411, 0.406323, 0.386495, 0.383019, 0.361737, 0.345431,
            0.364206, 0.386761, 0.387119, 0.313715, 0.274274, 0.287558, 0.311944, 0.313777,
            0.319328, 0.329427, 0.33048, 0.348607, 0.32883, 0.268494, 0.273696, 0.310239, 0.320744,
            0.320309, 0.337733, 0.351463, 0.370305, 0.363561, 0.325697, 0.366679, 0.438911,
            0.437221, 0.43283, 0.45864, 0.508102, 0.491076, 0.522459, 0.45368, 0.435143, 0.491487,
            0.503507, 0.502677, 0.504675, 0.512426, 0.503739, 0.495213, 0.451811, 0.438751,
        ],
        [
            0.407193, 0.427313, 0.392436, 0.377349, 0.384538, 0.383274, 0.379948, 0.386421,
            0.383057, 0.380447, 0.360675, 0.347519, 0.344776, 0.357062, 0.379129, 0.382248,
            0.375313, 0.377533, 0.362438, 0.336858, 0.22586, 0.187252, 0.277058, 0.359425,
            0.384842, 0.375044, 0.375197, 0.373483, 0.356644, 0.368401, 0.333775, 0.416997,
            0.453401, 0.434417, 0.410813, 0.411441, 0.424963, 0.424821, 0.392466, 0.39849,
            0.431242, 0.4867, 0.460264, 0.459108, 0.463248, 0.475255, 0.483127, 0.494624, 0.467014,
            0.408075, 0.417288, 0.428918, 0.348841, 0.324356, 0.350652, 0.366169, 0.352157,
            0.334348, 0.341845, 0.312189, 0.374338, 0.346224, 0.337545, 0.377216, 0.404932,
            0.396981, 0.40308, 0.388682, 0.379056, 0.384341, 0.223352, 0.300246, 0.378395, 0.40805,
            0.360046, 0.354225, 0.378861, 0.370194, 0.381028, 0.397183, 0.500851, 0.554109,
            0.476817, 0.385587, 0.354071, 0.372575, 0.382954, 0.371418, 0.379149, 0.390567,
            0.438301, 0.417716, 0.404078, 0.392669, 0.404455, 0.41289, 0.420685, 0.41617, 0.405779,
            0.388631, 0.356512, 0.26305, 0.206177, 0.232754, 0.266669, 0.236688, 0.222564,
            0.210317, 0.219315, 0.280173, 0.294206, 0.262237, 0.379601, 0.426659, 0.366689,
            0.346778, 0.378072, 0.417988, 0.418567, 0.409682, 0.359918, 0.421809, 0.42963,
            0.361134, 0.313588, 0.331478, 0.325881, 0.323027, 0.360808, 0.360235, 0.491325,
            0.498922, 0.426668, 0.383596, 0.390414, 0.398627, 0.38498, 0.378592, 0.39043, 0.389191,
            0.381471, 0.325496, 0.31414, 0.362091, 0.392058, 0.380485, 0.37511, 0.376436, 0.356249,
            0.348324, 0.334107, 0.27375, 0.301566, 0.373515, 0.370314, 0.338811, 0.336022,
            0.345924, 0.358996, 0.344884, 0.351947, 0.421239, 0.505321, 0.457382, 0.405005,
            0.418773, 0.45123, 0.459866, 0.471327, 0.409598, 0.439819, 0.485217, 0.469237,
            0.446523, 0.435031, 0.448651, 0.458056, 0.453487, 0.427068, 0.425996,
        ],
    ];
    for (((xl, guided, steps, count), expected), trace) in [
        // Total component calls include one schedule, prompt selection and embedding gather per request.
        (false, true, 2, 16),
        (false, false, 2, 14),
        (false, true, 5, 38),
        (true, true, 2, 17),
    ]
    .into_iter()
    .zip(references)
    .zip(traces::STEPS)
    {
        let root = snapshot(xl);
        let path = root.path();
        if steps == 5 {
            set_pndm(path)?;
            let inventory = inspect_diffusers(path, Limits::default())?;
            let schedule = inventory.schedule(steps, None)?;
            assert_eq!(
                schedule.rows.iter().map(|r| r[0]).collect::<Vec<_>>(),
                [801., 601., 601., 401., 201., 1.]
            );
            assert_eq!(schedule.rows[0][2..], schedule.rows[1][2..]);
            // Diffusers 0.35.2 PNDM add_noise and step, constant prediction 0.2.
            for (strength, expected) in [
                (
                    0.8,
                    &[
                        -0.3583651, -0.7292095, -0.9765952, -1.4054929, -1.7256846, -1.728851,
                    ][..],
                ),
                (
                    0.6,
                    &[-0.3583651, -0.7292095, -0.7292095, -0.946558, -0.9493911][..],
                ),
                (0.2, &[-0.0321107, -0.1434502, -0.1434502][..]),
            ] {
                let mut edit = inventory.schedule(steps, None)?;
                let [a, b] = edit.start_from_source(strength, false)?;
                let initial = 0.25 * a - 0.5 * b;
                assert!((initial - expected[0]).abs() < 2e-5);
                assert_eq!(edit.rows.len() + 1, expected.len());
                let mut x = initial;
                for (index, row) in edit.rows.iter().enumerate() {
                    x = row[2] * (if index == 1 { initial } else { x }) + row[3] * 0.2;
                    assert!(
                        (x - expected[index + 1]).abs() < 2e-5,
                        "strength {strength} row {index}: {x}"
                    );
                }
            }
        }
        let model = tokens(
            path,
            TokenPipelineOptions {
                noise: NoiseInput::Supplied,
                t5_tokens: None,
                config_limits: Limits::default(),
                weight_limits: WeightLimits::default(),
                graph_limits: nxrt_mobius::builder::Limits {
                    max_nodes: 2048,
                    max_inline_bytes: 65536,
                },
                max_output_pixels: 60,
                batch: 1,
                latent_height: Some(3),
                latent_width: Some(5),
                steps: 3,
                guidance_scale: guided.then_some(2.),
            },
        )?;
        let mut engine = sampler(path, model)?;
        trace_steps(path)?;
        let request = Request::default()
            .with_input(
                "input_ids",
                if guided {
                    Tensor::from_slice_i64(&[1, 2, 2, 1, 7, 2], &[2, 3])?
                } else {
                    Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?
                },
            )
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
        let request = if xl {
            request.with_input(
                "input_ids_2",
                Tensor::from_slice_i64(&[1, 3, 2, 1, 8, 2], &[2, 3])?,
            )
        } else {
            request
        };
        // The exported default is deliberately different from every reference trajectory.
        let request = request.with_input("steps", Tensor::from_slice_i64(&[steps as i64], &[])?);
        let outputs = engine.call(None, request)?;
        let values = outputs.values["trajectory"].to_vec_f32();
        let actual = values.chunks(60).collect::<Vec<_>>();
        assert_eq!(actual.len(), trace.len());
        for (index, (row, target)) in actual.iter().zip(trace).enumerate() {
            assert_eq!(row.len(), target.len());
            comparisons.check(
                row,
                target,
                |v, reference| (v - reference).abs() <= 2e-5 + 2e-5 * reference.abs(),
                format_args!("steps={steps}, xl={xl}, guided={guided}, trace {index}"),
            );
        }
        let image = &outputs.values["image"];
        assert_eq!(image.shape, [1, 3, 6, 10]);
        let counts = engine.component_invocations();
        let evaluations = (trace.len() / 2) as u64;
        assert_eq!(counts["index"], evaluations);
        assert_eq!(counts["unet"], evaluations);
        assert_eq!(
            counts.values().sum::<u64>(),
            count + evaluations + u64::from(guided)
        );
        let pixels = image.to_vec_f32();
        assert!(pixels.iter().all(|v| (0.0..=1.).contains(v)));
        comparisons.compare(
            &pixels,
            &expected,
            2e-5,
            format_args!("steps={steps}, xl={xl}, guided={guided}, pixels"),
        );
    }
    comparisons.finish()
}

#[test]
fn step_defaults_change_only_metadata() -> Result<()> {
    let root = snapshot(true);
    let path = root.path();
    for mode in [NoiseInput::Supplied, NoiseInput::Edit { strength: 0.6 }] {
        check_step_default(|steps| tokens(path, media_options(mode, 1, steps)))?;
    }
    Ok(())
}

fn check_step_default(
    build: impl Fn(usize) -> Result<nxrt_model_io::program::Product>,
) -> Result<()> {
    let export = |steps| -> Result<_> {
        let model = build(steps)?;
        check_components(&model);
        let dir = tempdir()?;
        nxrt_model_io::program::write(
            &model,
            &dir.path().join("pkg"),
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        let portable = dir.path().join("pkg/portable");
        let mut metadata: nxrt_metadata::program::Document =
            serde_json::from_slice(&fs::read(portable.join("inference_metadata.json"))?)?;
        for entry in metadata.programs.values_mut() {
            let input = entry.inputs.get_mut("steps").unwrap();
            assert_eq!(input.dtype, nxrt_metadata::program::Dtype::Int64);
            assert!(input.shape.is_empty());
            assert_eq!(
                input.default.take(),
                Some(nxrt_metadata::program::Scalar::Number(
                    (steps as u64).into()
                ))
            );
        }
        let mut graphs = std::collections::BTreeMap::new();
        for (name, component) in &metadata.components {
            let nxrt_metadata::program::Component::Graph { graph, .. } = component else {
                panic!("expected graph")
            };
            graphs.insert(name.clone(), fs::read(portable.join(graph))?);
        }
        assert_eq!(graphs.len(), model.components().count());
        Ok((serde_json::to_value(metadata)?, graphs))
    };
    let (a, first) = export(2)?;
    let (b, second) = export(7)?;
    assert_eq!(a, b);
    assert!(
        first == second,
        "a default step count changed the exported graphs"
    );
    Ok(())
}

#[test]
fn over_budget_requests_fail_before_mapping() {
    let root = snapshot(false);
    fs::remove_file(root.path().join("text_encoder/model.safetensors")).unwrap();
    let err = import_token_pipeline(
        root.path(),
        Arc::new(Admission),
        TokenPipelineOptions {
            noise: NoiseInput::Supplied,
            t5_tokens: None,
            config_limits: Limits::default(),
            weight_limits: WeightLimits::default(),
            graph_limits: nxrt_mobius::builder::Limits {
                max_nodes: 2048,
                max_inline_bytes: 65536,
            },
            max_output_pixels: 59,
            batch: 1,
            latent_height: Some(3),
            latent_width: Some(5),
            steps: 2,
            guidance_scale: None,
        },
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("60 output pixels"), "{err:#}");
}

fn check_video_edit(
    model: nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>,
    request: impl Fn() -> Result<PipelineGenerateRequest>,
    expected: &[f32],
    [channels, h, w]: [i64; 3],
) -> Result<()> {
    let dir = tempdir()?;
    let mut engine = package(dir.path(), model)?;
    let generated = engine.run_named_pipeline_outputs(Some("text2video"), request()?)?;
    assert_eq!(
        generated.aggregate("image").unwrap().to_vec_f32()?,
        expected
    );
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
    let rgb = engine.run_pipeline_outputs(source()?)?;
    assert_eq!(
        rgb.aggregate("image").unwrap().shape(),
        [2, 3, 2 * h, 2 * w]
    );
    assert_eq!(engine.component_invocations()["encoder"], 1);
    assert!(
        engine
            .run_pipeline_outputs(source()?.with_input("batch", scalar(3)?))
            .is_err()
    );
    let changed = source()?
        .with_input("steps", scalar(5)?)
        .with_input("strength", Tensor::from_slice_f32(&[0.8], &[])?);
    let edited = engine.run_pipeline_outputs(changed)?;
    assert_ne!(
        edited.aggregate("image").unwrap().to_vec_f32()?,
        rgb.aggregate("image").unwrap().to_vec_f32()?
    );
    let values: Vec<_> = (0..3 * channels * h * w)
        .map(|i| (i % 17) as f32 / 17.)
        .collect();
    let latent = || -> Result<_> {
        Ok(request()?.with_input(
            "source_latent",
            Tensor::from_slice_f32(&values, &[3, channels, h, w])?,
        ))
    };
    let all = engine.run_named_pipeline_outputs(Some("latent2video"), latent()?)?;
    let all = all.aggregate("image").unwrap().to_vec_f32()?;
    let result = engine.run_named_pipeline_outputs(
        Some("latent2video"),
        latent()?.with_input("output_frames", scalar(2)?),
    )?;
    let selected = result.aggregate("image").unwrap();
    assert_eq!(selected.shape(), [2, 3, 2 * h, 2 * w]);
    let pixels = selected.to_vec_f32()?;
    let frame = all.len() / 3;
    assert_eq!(pixels[..frame], all[..frame]);
    assert_eq!(pixels[frame..], all[2 * frame..]);
    Ok(())
}

// Check every component before serialization, including test-only export paths.
#[track_caller]
fn checked_package(
    model: &nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>,
) -> Result<WorkflowPackage<'_>> {
    check_components(model);
    WorkflowPackage::from_assembly(model)
}
#[track_caller]
fn check_components<M>(model: &nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore, M>) {
    let mut issues = Vec::new();
    for (name, part) in model.components() {
        let first = issues.len();
        super::quality::inspect(part.component().graph(), &mut issues, false);
        for issue in &mut issues[first..] {
            *issue = format!("{name} -> {issue}");
        }
    }
    assert!(
        issues.is_empty(),
        "Mobius workflow quality violations\n{}",
        issues.join("\n")
    );
}

fn package(
    path: &Path,
    model: nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>,
) -> Result<Engine> {
    let package = checked_package(&model)?;
    package.write(
        &path.join("bundle"),
        ModelFormat::Binary,
        WeightExport::External,
    )?;
    open_engine(&path.join("bundle"))
}

fn open_engine(path: &Path) -> Result<Engine> {
    let mut config = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(NativeDecodeDevice::Cpu),
        ..Default::default()
    };
    // Tests share a union of trusted, exclusive routes. Select only the
    // components present in this fixture's portable workflow.
    let Some(file) = std::env::var_os("NXRT_DIFFUSERS_TEST_ROUTES") else {
        return Engine::from_dir(path, config);
    };
    let mut routes = nxrt_engine::native_decode::WorkflowPlugins::from_file(Path::new(&file))?;
    ensure!(routes.default.is_none(), "use named inventory test routes");
    let metadata: nxrt_metadata::InferenceMetadata = read_json(
        &path.join("portable/inference_metadata.json"),
        Limits::default(),
    )?;
    let components = metadata
        .pipeline
        .context("expected a pipeline fixture")?
        .workflow
        .components;
    routes
        .components
        .retain(|name, _| components.contains_key(name));
    ensure!(
        routes.components.contains_key("transformer")
            || routes.components.contains_key("unet")
            || (components.len() == 1 && routes.components.contains_key("vae")),
        "route the fixture denoiser or standalone decoder to a plugin, available components: {:?}",
        components.keys()
    );
    let selected = routes.components.keys().cloned().collect::<Vec<_>>();
    config.host_placement = Some(Arc::new(routes));
    let engine = Engine::from_dir(path, config)?;
    let status = engine.execution_provider_status();
    let assignments = status
        .split_once('[')
        .and_then(|(_, s)| s.strip_suffix(']'))
        .context("missing plugin assignments")?;
    let mut actual = assignments
        .split(", ")
        .filter_map(|s| s.split_once('=').map(|(id, _)| id))
        .collect::<Vec<_>>();
    actual.sort_unstable();
    ensure!(actual == selected, "expected {selected:?}, got {status}");
    println!("inventory placement: {status}");
    Ok(engine)
}

fn flow_snapshot() -> Result<TempDir> {
    flow_snapshot_with_guidance(true)
}

fn flow_snapshot_with_guidance(embedded: bool) -> Result<TempDir> {
    let root = flow::checkpoint(embedded);
    let path = root.path();
    let decoder = vae::decoder_fixture(Pipeline::FluxPipeline, 4);
    let text = snapshot(false);
    for (folder, src, file) in [
        ("vae", decoder.path(), "diffusion_pytorch_model.safetensors"),
        ("text_encoder", text.path(), "model.safetensors"),
    ] {
        for name in ["config.json", file] {
            let relative = Path::new(folder).join(name);
            fs::rename(src.join(&relative), path.join(&relative))?;
        }
    }
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":1.0,"use_dynamic_shifting":false}),
    );
    write(
        path,
        "text_encoder_2/config.json",
        json!({"architectures":["T5EncoderModel"],"model_type":"t5","d_model":32,"d_ff":48,"num_layers":1,"num_heads":4,"d_kv":8,"relative_attention_num_buckets":8,"layer_norm_epsilon":1e-6,"dtype":"float32","vocab_size":16}),
    );
    component_weights(
        &path.join("text_encoder_2/model.safetensors"),
        "F32",
        data,
        |pair| {
            pair("shared", &[16, 32], false);
            pair(
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias",
                &[8, 4],
                false,
            );
            for name in ["q", "k", "v", "o"] {
                pair(
                    &format!("encoder.block.0.layer.0.SelfAttention.{name}"),
                    &[32, 32],
                    false,
                );
            }
            for name in [
                "encoder.block.0.layer.0.layer_norm",
                "encoder.block.0.layer.1.layer_norm",
                "encoder.final_layer_norm",
            ] {
                pair(name, &[32], false);
            }
            pair(
                "encoder.block.0.layer.1.DenseReluDense.wi",
                &[48, 32],
                false,
            );
            pair(
                "encoder.block.0.layer.1.DenseReluDense.wo",
                &[32, 48],
                false,
            );
        },
    );
    Ok(root)
}

fn flow_options() -> TokenPipelineOptions {
    TokenPipelineOptions {
        noise: NoiseInput::Supplied,
        config_limits: Limits::default(),
        weight_limits: WeightLimits::default(),
        graph_limits: nxrt_mobius::builder::Limits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
        max_output_pixels: 32,
        batch: 1,
        latent_height: Some(2),
        latent_width: Some(4),
        steps: 2,
        guidance_scale: Some(3.5),
        t5_tokens: std::num::NonZeroUsize::new(4),
    }
}

#[test]
fn flow_distilled_guidance_follows_checkpoint_and_program() -> Result<()> {
    for embedded in [false, true] {
        let root = flow_snapshot_with_guidance(embedded)?;
        let build = |noise, scale| {
            let mut o = flow_options();
            o.noise = noise;
            o.guidance_scale = scale;
            import_token_pipeline(root.path(), Arc::new(Admission), o)
        };
        assert!(build(NoiseInput::Supplied, Some(f32::NAN)).is_err());
        if !embedded {
            assert!(build(NoiseInput::Supplied, Some(3.5)).is_err());
            let artifact = build(NoiseInput::Supplied, None)?;
            let pipeline = artifact.metadata().unwrap().pipeline.as_ref().unwrap();
            assert!(!pipeline.workflow.inputs.contains_key("guidance_scale"));
            continue;
        }
        for scale in [None, Some(1.25)] {
            let model = build(NoiseInput::Edit { strength: 0.5 }, scale)?;
            let pipeline = model.metadata().unwrap().pipeline.as_ref().unwrap();
            for (workflow, default) in [
                (&pipeline.workflow, 7.),
                (&pipeline.additional_workflows["text2image"], 3.5),
            ] {
                assert_eq!(
                    workflow.inputs["guidance_scale"].default,
                    Some(nxrt_metadata::LiteralValue::Scalar(
                        nxrt_metadata::ScalarValue::Float(scale.unwrap_or(default) as f64)
                    ))
                );
            }
        }
    }
    Ok(())
}

#[test]
fn native_flow_pipeline_matches_two_step_diffusers() -> Result<()> {
    let mut comparisons = References::default();
    let root = flow_snapshot()?;
    let path = root.path();
    let build = || {
        let mut options = flow_options();
        options.guidance_scale = None;
        import_token_pipeline(path, Arc::new(Admission), options)
    };
    let fixed = package(path, build()?)?;
    // Two packed tokens at this resolution give mu=0 and hence the
    // same sigmas as the independent shift=1 reference below.
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({
            "_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,
            "shift":3.0,"use_dynamic_shifting":true,"base_image_seq_len":2,
            "max_image_seq_len":16,"base_shift":0.0,"max_shift":1.15
        }),
    );
    let dynamic_dir = tempdir()?;
    let dynamic = package(dynamic_dir.path(), build()?)?;
    for mut engine in [fixed, dynamic] {
        let expected: [f32; 96] = [
            0.3878819, 0.4105275, 0.3994103, 0.4025663, 0.4046324, 0.4054267, 0.3888898, 0.3903219,
            0.3698282, 0.3845214, 0.3889931, 0.3907103, 0.3807544, 0.3643329, 0.355327, 0.3245616,
            0.2835999, 0.2663035, 0.3088635, 0.3317705, 0.3248267, 0.3175523, 0.3634885, 0.4042024,
            0.3702661, 0.4139265, 0.4104465, 0.3959767, 0.4058473, 0.4172641, 0.4078598, 0.3753893,
            0.3999073, 0.3918667, 0.3935023, 0.3942237, 0.3789355, 0.3595661, 0.3542612, 0.3562963,
            0.2521858, 0.3166139, 0.3298314, 0.3238994, 0.3343133, 0.3690377, 0.4130539, 0.4411105,
            0.437849, 0.4312598, 0.3697407, 0.3553972, 0.360528, 0.3606708, 0.3341542, 0.3309082,
            0.3959609, 0.3561458, 0.3723729, 0.3787416, 0.3737831, 0.3753543, 0.3726355, 0.3573958,
            0.3549862, 0.3752812, 0.3434728, 0.3279375, 0.3435471, 0.3639841, 0.3967913, 0.3531718,
            0.4568039, 0.4531923, 0.4236006, 0.422683, 0.4246241, 0.4148884, 0.3948246, 0.3687102,
            0.4050991, 0.3986859, 0.4142228, 0.4220225, 0.412488, 0.4004297, 0.3770786, 0.3494349,
            0.3900799, 0.4032789, 0.4034608, 0.4093326, 0.4073046, 0.407195, 0.4136515, 0.4277472,
        ];
        for invocation in 1..=3 {
            let request = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(Vec::new()),
                options: Default::default(),
            })
            .with_input("input_ids", Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?)
            .with_input(
                "input_ids_2",
                Tensor::from_slice_i64(&[1, 8, 2, 0], &[1, 4])?,
            )
            .with_input("noise", Tensor::from_slice_f32(&data(32), &[1, 4, 2, 4])?);
            let request = if invocation == 2 {
                request.with_input("guidance_scale", Tensor::from_slice_f32(&[1.25], &[])?)
            } else {
                request
            };
            let outputs = engine.run_pipeline_outputs(request)?;
            let image = outputs.aggregate("image").unwrap();
            assert_eq!(image.shape(), [1, 3, 4, 8]);
            assert_eq!(engine.native_component_run_count(), Some(15 * invocation));
            if invocation == 2 {
                let actual = image.to_vec_f32()?;
                assert!(actual.iter().all(|x| x.is_finite()));
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .any(|(a, b)| (a - b).abs() > 2e-5)
                );
                continue;
            }
            comparisons.compare(
                &image.to_vec_f32()?,
                &expected,
                2e-5,
                format_args!("flow pixel"),
            );
        }
    }
    comparisons.finish()
}

fn expose_noise(bundle: &mut WorkflowPackage<'_>) {
    use nxrt_metadata::{WorkflowEmitMode, WorkflowOutputRole, WorkflowStep};
    // Observe the selected value at the graph boundary before scheduler scaling.
    let wf = &mut bundle.metadata.pipeline.as_mut().unwrap().workflow;
    let mut port = wf.outputs["image"].clone();
    port.value_range = None;
    port.role = WorkflowOutputRole::Tensor;
    port.contract = wf.inputs.get("noise").map_or_else(
        || wf.state["state"].contract.clone(),
        |input| input.contract.clone(),
    );
    wf.outputs.insert("selected".into(), port);
    wf.steps.push(WorkflowStep::Emit {
        output: "selected".into(),
        value: if wf.inputs.contains_key("strength") {
            "edit_noise"
        } else {
            "initial_noise"
        }
        .into(),
        mode: WorkflowEmitMode::Replace,
        axis: None,
        when: None,
        valid_length: None,
        stream: None,
    });
}

#[test]
fn noise_choice_replays_seed_and_explicit_latents() -> Result<()> {
    let root = snapshot(false);
    write_clip_tokenizers(root.path())?;
    let build = |mode, dir: &str| -> Result<_> {
        let model = import_diffusers(root.path(), Arc::new(Admission), media_options(mode, 1, 2))?;
        let mut bundle = checked_package(&model)?;
        expose_noise(&mut bundle);
        let path = root.path().join(dir);
        bundle.write(&path, ModelFormat::Binary, WeightExport::External)?;
        open_engine(&path)
    };
    let mut engine = build(NoiseInput::Supplied, "choice")?;
    let mut raw = build(NoiseInput::Philox, "raw")?;
    let request =
        || PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())));
    let seeded = |seed: u64| -> Result<_> {
        Ok(request().with_input(
            "seed",
            Tensor::from_raw_bytes(
                seed.to_le_bytes().to_vec(),
                &[],
                nxrt_model_io::DataType::Uint64,
            )?,
        ))
    };
    let sample = |engine: &mut Engine, request| -> Result<_> {
        let result = engine.run_pipeline_outputs(request)?;
        let pixels = result.aggregate("image").unwrap().to_vec_f32()?;
        let noise = result.aggregate("selected").unwrap().to_vec_f32()?;
        Ok((pixels, noise))
    };
    let first = sample(&mut engine, seeded(42)?)?;
    let explicit = || Tensor::from_slice_f32(&first.1, &[1, 4, 3, 5]);
    let count = engine.native_component_run_count().unwrap();
    assert_eq!(
        sample(&mut engine, request().with_input("noise", explicit()?))?,
        first
    );
    assert_eq!(engine.native_component_run_count(), Some(2 * count - 1));
    for invalid in [request(), seeded(42)?.with_input("noise", explicit()?)] {
        assert!(engine.run_pipeline_outputs(invalid).is_err());
        assert_eq!(engine.native_component_run_count(), Some(2 * count - 1));
    }
    assert_eq!(
        sample(&mut engine, seeded(42)?.with_negative_prompt("unused"))?,
        first
    );
    let raw_request = |key| -> Result<_> {
        let stream = PhiloxSeed::new(key)
            .root()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        Ok(request().with_input(
            "stream",
            Tensor::from_raw_bytes(stream, &[6], nxrt_model_io::DataType::Uint32)?,
        ))
    };
    let before = raw.native_component_run_count();
    assert!(
        raw.run_pipeline_outputs(raw_request(0)?.with_negative_prompt("unused"))
            .is_err()
    );
    assert_eq!(before, raw.native_component_run_count());
    for key in [0, 42 + (1 << 32), u64::MAX] {
        let expected = sample(&mut raw, raw_request(key)?)?;
        assert_eq!(sample(&mut engine, seeded(key)?)?, expected);
        assert_ne!(sample(&mut engine, seeded(key)?)?.1, first.1);
    }
    assert_eq!(sample(&mut engine, seeded(42)?)?, first);
    Ok(())
}

#[test]
fn seeded_noise_is_request_local_and_replays_after_bad_input() -> Result<()> {
    let root = snapshot(false);
    let model = import_token_pipeline(
        root.path(),
        Arc::new(Admission),
        TokenPipelineOptions {
            noise: NoiseInput::Philox,
            t5_tokens: None,
            config_limits: Limits::default(),
            weight_limits: WeightLimits::default(),
            graph_limits: nxrt_mobius::builder::Limits {
                max_nodes: 2048,
                max_inline_bytes: 65536,
            },
            max_output_pixels: 60,
            batch: 1,
            latent_height: Some(3),
            latent_width: Some(5),
            steps: 2,
            guidance_scale: None,
        },
    )?;
    let mut engine = package(root.path(), model)?;
    let request = |seed: u64, valid: bool| -> Result<PipelineGenerateRequest> {
        let words = PhiloxSeed::new(seed).root();
        let stream = if valid { &words[..] } else { &words[..5] };
        let bytes = stream.iter().flat_map(|x| x.to_le_bytes()).collect();
        let request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(Vec::new()),
            options: Default::default(),
        })
        .with_input("input_ids", Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?)
        .with_input(
            "stream",
            Tensor::from_raw_bytes(
                bytes,
                &[stream.len() as i64],
                nxrt_model_io::DataType::Uint32,
            )?,
        );
        Ok(request)
    };
    let run = |engine: &mut Engine, request| -> Result<Vec<f32>> {
        let result = engine.run_pipeline_outputs(request)?;
        Ok(result.aggregate("image").unwrap().to_vec_f32()?)
    };
    let first = run(&mut engine, request(42, true)?)?;
    assert!(first.iter().all(|v| v.is_finite()));
    let with_steps = |n| -> Result<_> {
        Ok(request(42, true)?.with_input("steps", Tensor::from_slice_i64(&[n], &[])?))
    };
    let three = run(&mut engine, with_steps(3)?)?;
    assert_ne!(first, three);
    for invalid in [i64::MIN, -1, 0, 1000, 1001, i64::MAX] {
        assert!(
            run(&mut engine, with_steps(invalid)?).is_err(),
            "accepted steps={invalid}"
        );
    }
    assert_eq!(first, run(&mut engine, request(42, true)?)?);
    assert_eq!(three, run(&mut engine, with_steps(3)?)?);
    let other = (1 << 32) + 42;
    let second = run(&mut engine, request(other, true)?)?;
    assert_ne!(first, second);
    assert!(run(&mut engine, request(42, false)?).is_err());

    use nxrt_engine::{GenerationBoundary, GenerationCancelled, GenerationControl};
    let authority = GenerationControl::new();
    let cancel = authority.clone();
    let control = authority.with_checkpoint(move |at| {
        if at == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let cancelled = run(
        &mut engine,
        request(42, true)?.with_generation_control(control),
    )
    .unwrap_err();
    assert!(cancelled.is::<GenerationCancelled>(), "{cancelled:#}");
    assert_eq!(first, run(&mut engine, request(42, true)?)?);

    // Two independent runtimes open the same immutable package. Neither
    // request may observe the other's stream or carried latents.
    let path = root.path();
    std::thread::scope(|scope| -> Result<()> {
        let worker = scope.spawn(|| -> Result<Vec<f32>> {
            let mut peer = open_engine(&path.join("bundle"))?;
            run(&mut peer, request(other, true)?)
        });
        assert_eq!(first, run(&mut engine, request(42, true)?)?);
        assert_eq!(second, worker.join().unwrap()?);
        Ok(())
    })
}

fn write_clip_tokenizers(path: &Path) -> Result<()> {
    for (dir, pad) in [("tokenizer", "<|endoftext|>"), ("tokenizer_2", "!")] {
        write(
            path,
            &format!("{dir}/tokenizer_config.json"),
            json!({
                "tokenizer_class":"CLIPTokenizer","model_max_length":3,"do_lower_case":true,"add_prefix_space":false,
                "bos_token":{"content":"<|startoftext|>"},"eos_token":"<|endoftext|>","unk_token":"<|endoftext|>","pad_token":pad
            }),
        );
        write(
            path,
            &format!("{dir}/vocab.json"),
            json!({"!":0,"<|startoftext|>":1,"<|endoftext|>":2,"a</w>":3,"b</w>":4,"a":5,"ab</w>":6}),
        );
        fs::write(
            path.join(dir).join("merges.txt"),
            "#version: 0.2\na b</w>\n",
        )?;
    }
    Ok(())
}

#[test]
fn serialized_clip_preserves_processing_and_checks_assets() -> Result<()> {
    use crate::tokenizer::{TokenizerMode, tokenizer_bytes};
    let legacy = tempdir()?;
    write_clip_tokenizers(legacy.path())?;
    let root = legacy.path().join("tokenizer");
    let limits = Limits::default();
    let mut cfg: Value = read_json(&root.join("tokenizer_config.json"), limits)?;
    let bytes = tokenizer_bytes(&root, &cfg, limits, 7, 3, TokenizerMode::Clip)?;
    let mut doc: Value = serde_json::from_slice(&bytes)?;
    doc["added_tokens"][0]["normalized"] = json!(false);
    let saved = tempdir()?;
    cfg["backend"] = json!("tokenizers");
    let compile = |doc: &Value, limits, size| -> Result<Value> {
        write(saved.path(), "tokenizer.json", doc.clone());
        let bytes = tokenizer_bytes(saved.path(), &cfg, limits, size, 3, TokenizerMode::Clip)?;
        Ok(serde_json::from_slice(&bytes)?)
    };
    assert_eq!(compile(&doc, limits, 7)?, doc);
    assert!(compile(&doc, limits, 6).is_err());
    assert!(
        compile(
            &doc,
            Limits {
                max_config_bytes: 64
            },
            7
        )
        .is_err()
    );
    for (pointer, bad) in [
        ("/added_tokens/0/id", json!(7)),
        ("/post_processor/cls/1", json!(2)),
        ("/model/merges/0", json!(["b</w>", "a"])),
        ("/model/merges/0", json!(["a"])),
    ] {
        let mut invalid = doc.clone();
        *invalid.pointer_mut(pointer).unwrap() = bad;
        assert!(compile(&invalid, limits, 7).is_err(), "{pointer}");
    }
    Ok(())
}

#[test]
fn omitted_negative_zeros_both_conditioning_outputs_only_when_declared() -> Result<()> {
    use nxrt_metadata::{
        TensorContract, TensorDimension, WorkflowEmitMode, WorkflowOutputRole, WorkflowStep,
    };
    let root = snapshot(true);
    let path = root.path();
    write_clip_tokenizers(path)?;
    let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
    index["force_zeros_for_empty_prompt"] = json!(true);
    write(path, "model_index.json", index);
    let mut options = media_options(NoiseInput::Supplied, 1, 2);
    options.guidance_scale = Some(2.);
    let model = import_diffusers(path, Arc::new(Admission), options)?;
    let mut bundle = checked_package(&model)?;
    let mut invalid = bundle.metadata.clone();
    for binding in invalid.preprocessing.as_mut().unwrap().text.values_mut() {
        binding.rows[0] = nxrt_metadata::schema::TextRow::Empty;
    }
    assert!(
        nxrt_metadata::validate_metadata(&invalid)
            .unwrap_err()
            .iter()
            .any(|e| e.contains("negative_prompt_present"))
    );
    let wf = &mut bundle.metadata.pipeline.as_mut().unwrap().workflow;
    for (value, shape) in [("context", vec![2, 3, 24]), ("pooled", vec![2, 16])] {
        let mut port = wf.outputs["image"].clone();
        port.role = WorkflowOutputRole::Tensor;
        port.value_range = None;
        port.contract =
            TensorContract::new("float32", shape.into_iter().map(TensorDimension::Fixed));
        let output = format!("{value}_trace");
        wf.outputs.insert(output.clone(), port);
        wf.steps.push(WorkflowStep::Emit {
            output,
            value: value.into(),
            mode: WorkflowEmitMode::Replace,
            axis: None,
            when: None,
            valid_length: None,
            stream: None,
        });
    }
    let dir = path.join("bundle");
    bundle.write(&dir, ModelFormat::Binary, WeightExport::External)?;
    let mut engine = open_engine(&dir)?;
    let request = || -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?),
        )
    };
    let mut run = |req| -> Result<_> {
        let result = engine.run_pipeline_outputs(req)?;
        Ok([
            result.aggregate("context_trace").unwrap().to_vec_f32()?,
            result.aggregate("pooled_trace").unwrap().to_vec_f32()?,
        ])
    };
    let spoofed = request()?.with_input(
        "negative_present",
        Tensor::from_raw_bytes(vec![1], &[], nxrt_model_io::DataType::Bool)?,
    );
    assert!(format!("{:#}", run(spoofed).unwrap_err()).contains("cannot be supplied directly"));
    let omitted = run(request()?)?;
    let empty = run(request()?.with_negative_prompt(""))?;
    for (zero, encoded) in omitted.iter().zip(&empty) {
        let n = zero.len() / 2;
        assert!(zero[..n].iter().all(|&x| x == 0.));
        assert!(encoded[..n].iter().any(|&x| x != 0.));
        assert_eq!(zero[n..], encoded[n..]);
    }
    let raw = request()?.with_input(
        "input_ids",
        Tensor::from_slice_i64(&[1, 2, 2, 1, 6, 2], &[2, 3])?,
    );
    assert!(run(raw).is_err());
    let raw = request()?
        .with_input(
            "input_ids",
            Tensor::from_slice_i64(&[1, 2, 2, 1, 6, 2], &[2, 3])?,
        )
        .with_input(
            "input_ids_2",
            Tensor::from_slice_i64(&[1, 2, 0, 1, 6, 2], &[2, 3])?,
        );
    assert_eq!(run(raw)?, empty);
    assert_eq!(run(request()?)?, omitted);
    Ok(())
}

#[test]
fn negative_text_matches_explicit_rows_and_is_request_local() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        write_clip_tokenizers(root.path())?;
        let mut options = media_options(NoiseInput::Supplied, 2, 2);
        options.guidance_scale = Some(2.);
        let model = import_diffusers(root.path(), Arc::new(Admission), options)?;
        let mut engine = package(root.path(), model)?;
        let request = || -> Result<_> {
            Ok(
                PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
                    "ab".into(),
                )))
                .with_input("noise", Tensor::from_slice_f32(&data(120), &[2, 4, 3, 5])?),
            )
        };
        let render = |engine: &mut Engine, req| -> Result<_> {
            engine
                .run_pipeline_outputs(req)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()
                .map_err(Into::into)
        };
        let baseline = render(&mut engine, request()?)?;
        let explicit = || Tensor::from_slice_i64(&[1, 4, 2, 1, 4, 2, 1, 6, 2, 1, 6, 2], &[4, 3]);
        let mut raw = request()?.with_input("input_ids", explicit()?);
        if xl {
            raw = raw.with_input("input_ids_2", explicit()?);
        }
        let expected = render(&mut engine, raw)?;
        assert_ne!(baseline, expected);
        assert_prompt_batch_parity(
            &render(&mut engine, request()?.with_negative_prompt("b"))?,
            &expected,
        );
        let before = engine.native_component_run_count();
        let port = if xl { "input_ids_2" } else { "input_ids" };
        let conflict = request()?
            .with_negative_prompt("b")
            .with_input(port, explicit()?);
        let error = render(&mut engine, conflict).unwrap_err();
        assert!(format!("{error:#}").contains("conflicts with explicit tokens"));
        assert_eq!(before, engine.native_component_run_count());
        assert_eq!(
            render(&mut engine, request()?.with_negative_prompt(""))?,
            baseline
        );
        assert_eq!(render(&mut engine, request()?)?, baseline);
    }
    Ok(())
}

#[test]
fn packaged_text_assets_prepare_independent_clip_rows() -> Result<()> {
    use nxrt_model_io::Tokenizer;
    let root = snapshot(true);
    let path = root.path();
    write_clip_tokenizers(path)?;
    let options = || TokenPipelineOptions {
        noise: NoiseInput::Supplied,
        t5_tokens: None,
        config_limits: Limits::default(),
        weight_limits: WeightLimits::default(),
        graph_limits: nxrt_mobius::builder::Limits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
        max_output_pixels: 60,
        batch: 1,
        latent_height: Some(3),
        latent_width: Some(5),
        steps: 2,
        guidance_scale: Some(2.),
    };
    let model = import_diffusers(path, Arc::new(Admission), options())?;
    assert_eq!(model.assets().len(), 2);
    for (missing, message) in [
        (true, "declared standalone JSON"),
        (false, "matching int64"),
    ] {
        let mut invalid = model.metadata().unwrap().clone();
        let binding = invalid
            .preprocessing
            .as_mut()
            .unwrap()
            .text
            .get_mut("input_ids_2")
            .unwrap();
        if missing {
            binding.tokenizer = "missing.json".into();
        } else {
            binding.rows.pop();
        }
        let errors = nxrt_metadata::validate_metadata(&invalid).unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| e.contains("preprocessing.text.input_ids_2") && e.contains(message)),
            "{errors:?}"
        );
    }
    let alternate = |engine: &mut Engine| -> Result<_> {
        let mut run = |steps: Option<i64>| -> Result<Vec<f32>> {
            let mut req = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
                "  AB   a ".into(),
            )))
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
            if let Some(n) = steps {
                req = req.with_input("steps", Tensor::from_slice_i64(&[n], &[])?);
            }
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()?)
        };
        let first = run(None)?;
        let other = run(Some(3))?;
        assert_ne!(first, other);
        assert_eq!(first, run(None)?);
        Ok((first, other))
    };
    let mut pairs = Vec::new();
    for format in [ModelFormat::TextProto, ModelFormat::ProtoJson] {
        let bundle = path.join(format.extension());
        checked_package(&model)?.write(&bundle, format, WeightExport::External)?;
        pairs.push(alternate(&mut open_engine(&bundle)?)?);
        let variant = bundle.join("portable");
        assert_eq!(
            fs::read_dir(&variant)?.count(),
            model.components().count() + model.assets().len() + 4 + 1
        );
        for (id, _) in model.components() {
            nxrt_loader::load_model_ir_with_weights(
                variant.join(format!("{id}.{}", format.extension())),
                &Default::default(),
            )?;
        }
        let manifest: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json"))?)?;
        assert_eq!(
            manifest["components"]["model"]["variants"]["portable"]["executor_info"]["nxrt"]["model_file"],
            format!("clip.{}", format.extension())
        );
    }
    let keys = path.join("keys");
    checked_package(&model)?.write(&keys, ModelFormat::Binary, WeightExport::ByName)?;
    let variant = keys.join("portable");
    assert_eq!(
        fs::read_dir(&variant)?.count(),
        model.components().count() + model.assets().len() + 1
    );
    for (id, source) in [
        ("clip", "text_encoder/model.safetensors"),
        ("clip2", "text_encoder_2/model.safetensors"),
        ("unet", "unet/diffusion_pytorch_model.safetensors"),
        ("vae", "vae/diffusion_pytorch_model.safetensors"),
    ] {
        nxrt_loader::load_model_with_keyed_weights(
            variant.join(format!("{id}.onnx")),
            &[nxrt_loader::KeyedWeightFile::safetensors(path.join(source))],
            &Default::default(),
        )?;
    }
    let mut engine = package(path, model)?;
    let binary = alternate(&mut engine)?;
    assert!(pairs.iter().all(|pair| *pair == binary));
    let mut render = |scale: Option<f32>| -> Result<Vec<f32>> {
        let mut request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(Vec::new()),
            options: Default::default(),
        })
        .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
        for (file, name, pad) in [
            ("tokenizer.json", "input_ids", 2),
            ("tokenizer_2.json", "input_ids_2", 0),
        ] {
            let tokenizer = Tokenizer::from_file(path.join("bundle/portable").join(file))?;
            let mut batch = tokenizer.encode_i64("")?;
            assert_eq!(batch, [1, 2, pad]);
            let tokens = tokenizer.encode_i64("  AB   a ")?;
            assert_eq!(tokens, [1, 6, 2]);
            batch.extend(tokens);
            request = request.with_input(name, Tensor::from_slice_i64(&batch, &[2, 3])?);
        }
        if let Some(value) = scale {
            request = request.with_input("guidance_scale", Tensor::from_slice_f32(&[value], &[])?);
        }
        let outputs = engine.run_pipeline_outputs(request)?;
        assert_eq!(outputs.aggregate("image").unwrap().shape(), [1, 3, 6, 10]);
        Ok(outputs.aggregate("image").unwrap().to_vec_f32()?)
    };
    let baseline = render(None)?;
    assert_eq!(baseline, render(Some(2.0))?);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let message = format!("{:#}", render(Some(invalid)).unwrap_err());
        assert!(
            message.contains("guidance_scale") && message.contains("finite"),
            "{message}"
        );
    }
    let changed = render(Some(6.0))?;
    assert!(changed.iter().all(|x| x.is_finite()));
    assert_ne!(baseline, changed);
    assert_eq!(baseline, render(None)?);
    let text = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
        "  AB   a ".into(),
    )))
    .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
    let actual = engine.run_pipeline_outputs(text)?;
    assert_eq!(actual.aggregate("image").unwrap().to_vec_f32()?, baseline);
    fs::write(
        path.join("tokenizer/merges.txt"),
        "#version: 0.2\na missing\n",
    )?;
    assert!(import_diffusers(path, Arc::new(Admission), options()).is_err());
    Ok(())
}

fn media_options(noise: NoiseInput, batch: usize, steps: usize) -> TokenPipelineOptions {
    TokenPipelineOptions {
        noise,
        batch,
        steps,
        t5_tokens: None,
        config_limits: Limits::default(),
        weight_limits: WeightLimits::default(),
        graph_limits: nxrt_mobius::builder::Limits {
            max_nodes: 2048,
            max_inline_bytes: 65536,
        },
        max_output_pixels: batch * 60,
        latent_height: Some(3),
        latent_width: Some(5),
        guidance_scale: None,
    }
}

fn media_request(batch: usize) -> Result<Request> {
    Ok(Request::default().with_input(
        "input_ids",
        Tensor::from_slice_i64(&[1, 7, 2].repeat(batch), &[batch as i64, 3])?,
    ))
}

fn assert_edit_defaults(
    model: &nxrt_mobius::assembly::ModelArtifact<nxrt_loader::WeightStore>,
    strength: f64,
    guidance: f64,
) {
    let pipeline = model.metadata().unwrap().pipeline.as_ref().unwrap();
    assert!(pipeline.workflow.inputs.contains_key("source_image"));
    assert!(
        !pipeline.additional_workflows["text2image"]
            .inputs
            .contains_key("strength")
    );
    for wf in [
        &pipeline.workflow,
        &pipeline.additional_workflows["latent2image"],
    ] {
        for (name, value) in [("strength", strength), ("guidance_scale", guidance)] {
            assert_eq!(
                wf.inputs[name].default,
                Some(nxrt_metadata::LiteralValue::Scalar(
                    nxrt_metadata::ScalarValue::Float(value)
                )),
                "{name}"
            );
        }
    }
}

#[test]
fn saved_img2img_classes_select_editing_and_allow_overrides() -> Result<()> {
    for (class, strength, scale) in [
        ("StableDiffusionImg2ImgPipeline", 0.8, 7.5),
        ("StableDiffusionXLImg2ImgPipeline", 0.3, 5.),
        ("FluxImg2ImgPipeline", 0.6, 7.),
    ] {
        let xl = class == "StableDiffusionXLImg2ImgPipeline";
        let flow = class == "FluxImg2ImgPipeline";
        let root = if flow {
            flow_text_snapshot()?
        } else {
            let root = snapshot(xl);
            write_clip_tokenizers(root.path())?;
            root
        };
        let path = root.path();
        let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
        index["_class_name"] = json!(class);
        index["image_encoder"] = json!([null, null]);
        if xl {
            index["requires_aesthetics_score"] = json!(false);
        }
        write(path, "model_index.json", index.clone());
        let build = |noise, guidance| {
            let mut options = if flow {
                flow_options()
            } else {
                media_options(noise, 1, 5)
            };
            options.noise = noise;
            options.guidance_scale = guidance;
            options.steps = 5;
            import_diffusers(path, Arc::new(Admission), options)
        };
        let model = build(NoiseInput::Supplied, None)?;
        assert_edit_defaults(&model, strength, scale);
        let tmp = tempdir()?;
        let mut engine = package(tmp.path(), model)?;
        let request = || -> Result<_> {
            Ok(
                PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text(
                    "ab".into(),
                )))
                .with_input(
                    "source_image",
                    Tensor::from_slice_f32(&[0.5; 96], &[1, 3, 4, 8])?,
                )
                .with_input("noise", Tensor::from_slice_f32(&data(32), &[1, 4, 2, 4])?),
            )
        };
        let render = |engine: &mut Engine, r| -> Result<_> {
            Ok(engine
                .run_pipeline_outputs(r)?
                .aggregate("image")
                .unwrap()
                .to_vec_f32()?)
        };
        let first = render(&mut engine, request()?)?;
        let changed = render(
            &mut engine,
            request()?
                .with_input("strength", Tensor::from_slice_f32(&[1.], &[])?)
                .with_input("steps", Tensor::from_slice_i64(&[3], &[])?),
        )?;
        assert_eq!(first, render(&mut engine, request()?)?);
        assert_eq!(first.len(), 96);
        assert!(changed.iter().all(|x| x.is_finite()));
        assert_ne!(first, changed, "{class}");
        assert_edit_defaults(
            &build(NoiseInput::ImageEdit { strength: 0.5 }, Some(2.))?,
            0.5,
            2.,
        );
        assert!(build(NoiseInput::Philox, None).is_err());
        if xl {
            index["requires_aesthetics_score"] = json!(true);
            write(path, "model_index.json", index);
            assert!(build(NoiseInput::Supplied, None).is_err());
        }
    }
    Ok(())
}

#[test]
fn token_edit_peers_share_weights_without_running_the_rgb_encoder() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        let rgb = tempdir()?;
        let latent = tempdir()?;
        let text = tempdir()?;
        let export = |dir: &TempDir, mode| {
            let mut options = media_options(mode, 1, 4);
            options.guidance_scale = Some(2.);
            sampler(dir.path(), tokens(root.path(), options)?)
        };
        let mut peers = export(&rgb, NoiseInput::ImageEdit { strength: 0.5 })?;
        let mut standalone_edit = export(&latent, NoiseInput::Edit { strength: 0.5 })?;
        let mut standalone_text = export(&text, NoiseInput::Supplied)?;
        drop(root);
        for seeded in [true, false] {
            let request = |editing: bool| -> Result<_> {
                let mut req = media_request(2)?;
                if xl {
                    req = req.with_input(
                        "input_ids_2",
                        Tensor::from_slice_i64(&[1, 2, 2, 1, 8, 2], &[2, 3])?,
                    );
                }
                if editing {
                    req = req.with_input(
                        "source_latent",
                        Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?,
                    );
                }
                Ok(if seeded {
                    req.with_input(
                        "seed",
                        Tensor::from_raw_bytes(
                            22u64.to_le_bytes().to_vec(),
                            &[],
                            nxrt_model_io::DataType::Uint64,
                        )?,
                    )
                } else {
                    req.with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?)
                })
            };
            for (name, editing, reference) in [
                ("text2image", false, &mut standalone_text),
                ("latent2image", true, &mut standalone_edit),
            ] {
                let expected = reference.run(request(editing)?)?.to_vec_f32()?;
                let actual = peers.named(Some(name), request(editing)?)?.to_vec_f32()?;
                assert_eq!(actual, expected);
                let counts = peers.component_invocations();
                assert_eq!(counts["encoder"], 0);
                assert_eq!(counts["draw_noise"], u64::from(seeded));
                assert_eq!(counts["unet"], if editing { 2 } else { 4 });
            }
        }
    }
    Ok(())
}

#[test]
fn latent_edits_match_independently_noised_one_step_inputs() -> Result<()> {
    let source = data(60);
    let noise: Vec<_> = source.iter().rev().copied().collect();
    let tensor = |x: &[f32]| Tensor::from_slice_f32(x, &[1, 4, 3, 5]);
    // Leading spacing with offset one. The final timestep is one for both schedules.
    let a = 0.00085_f64.sqrt();
    let beta1 = (a + (0.012_f64.sqrt() - a) / 999.).powi(2);
    let alpha = ((1. - 0.00085) * (1. - beta1)) as f32;
    for xl in [false, true] {
        let run = |edit: bool| -> Result<Vec<f32>> {
            let root = snapshot(xl);
            let options = if edit {
                media_options(NoiseInput::Edit { strength: 0.49 }, 1, 4)
            } else {
                media_options(NoiseInput::Supplied, 1, 1)
            };
            let model = tokens(root.path(), options)?;
            let mut engine = sampler(root.path(), model)?;
            let mut req = media_request(1)?;
            if xl {
                req = req.with_input("input_ids_2", Tensor::from_slice_i64(&[1, 8, 2], &[1, 3])?);
            }
            let req = if edit {
                req.with_input("noise", tensor(&noise)?)
                    .with_input("source_latent", tensor(&source)?)
            } else {
                // Euler's ordinary initialization multiplies by sqrt(1+sigma^2).
                let input: Vec<_> = source
                    .iter()
                    .zip(&noise)
                    .map(|(x, z)| alpha.sqrt() * x + (1. - alpha).sqrt() * z)
                    .collect();
                req.with_input("noise", tensor(&input)?)
            };
            Ok(engine.run(req)?.to_vec_f32()?)
        };
        let actual = run(true)?;
        let expected = run(false)?;
        assert_eq!(actual.len(), 180);
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(x, y)| (x - y).abs() < 2e-5)
        );
    }
    Ok(())
}

// Compare the same geometry cases across the spatial and packed producers.
fn token_runner(
    root: &Path,
    o: TokenPipelineOptions,
) -> Result<Box<dyn FnMut(Request) -> Result<Tensor>>> {
    match crate::import_token_pipeline(root, Arc::new(Admission), o)? {
        DiffusersExport::Program(product) => {
            let mut engine = sampler(root, *product)?;
            Ok(Box::new(move |r| engine.run(r)))
        }
        DiffusersExport::Workflow(model) => {
            let mut engine = package(root, *model)?;
            Ok(Box::new(move |r| {
                let mut req = PipelineGenerateRequest::new(GenerateRequest::new(
                    GeneratePrompt::TokenIds(vec![]),
                ));
                for (key, value) in r.inputs {
                    req = req.with_input(key, value);
                }
                Ok(engine
                    .run_pipeline_outputs(req)?
                    .into_tensors()
                    .remove("image")
                    .unwrap())
            }))
        }
    }
}

#[test]
fn edits_resolve_source_geometry_before_noise_and_reject_broadcasts() -> Result<()> {
    for (xl, flow, rgb) in [
        (false, false, true),
        (true, false, false),
        (true, false, true),
        (false, true, false),
    ] {
        let root = if flow { flow_snapshot()? } else { snapshot(xl) };
        let default_euler = xl && rgb;
        if default_euler {
            let path = "scheduler/scheduler_config.json";
            let mut cfg: Value = read_json(&root.path().join(path), Limits::default())?;
            cfg.as_object_mut().unwrap().remove("timestep_spacing");
            write(root.path(), path, cfg);
        }
        let mut options = if flow {
            flow_options()
        } else {
            media_options(NoiseInput::Supplied, 1, 2)
        };
        options.noise = if rgb {
            NoiseInput::ImageEdit { strength: 0.5 }
        } else {
            NoiseInput::Edit { strength: 0.5 }
        };
        options.max_output_pixels = 128;
        let mut engine = token_runner(root.path(), options)?;
        let source = |b: i64, h: i64, w: i64| -> Result<_> {
            let mut req = media_request(1)?;
            if xl || flow {
                req = req.with_input(
                    "input_ids_2",
                    if flow {
                        Tensor::from_slice_i64(&[1, 8, 2, 0], &[1, 4])?
                    } else {
                        Tensor::from_slice_i64(&[1, 8, 2], &[1, 3])?
                    },
                );
            }
            let (name, c) = if rgb {
                ("source_image", 3)
            } else {
                ("source_latent", 4)
            };
            let values = data((b * c * h * w) as usize)
                .into_iter()
                .map(|v| v + 0.5)
                .collect::<Vec<_>>();
            Ok(req.with_input(name, Tensor::from_slice_f32(&values, &[b, c, h, w])?))
        };
        let factor = if rgb { 2 } else { 1 };
        let seeded = |b, h, w| -> Result<_> {
            Ok(source(b, h * factor, w * factor)?.with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let render = |engine: &mut dyn FnMut(Request) -> Result<Tensor>,
                      req,
                      b: i64,
                      h: i64,
                      w: i64|
         -> Result<_> {
            let outputs = engine(req)?;
            let image = outputs;
            assert_eq!(image.shape(), [b, 3, 2 * h, 2 * w]);
            let pixels = image.to_vec_f32()?;
            assert!(pixels.iter().all(|x| (0.0..=1.).contains(x)));
            Ok(pixels)
        };
        let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
        let baseline = render(&mut engine, seeded(1, 2, 4)?, 1, 2, 4)?;
        let with_strength = |value| -> Result<_> {
            Ok(seeded(1, 2, 4)?.with_input("strength", Tensor::from_slice_f32(&[value], &[])?))
        };
        assert_eq!(baseline, render(&mut engine, with_strength(0.5)?, 1, 2, 4)?);
        assert_ne!(baseline, render(&mut engine, with_strength(1.)?, 1, 2, 4)?);
        if flow {
            assert_eq!(
                baseline,
                render(&mut engine, with_strength(0.49)?, 1, 2, 4)?
            );
        } else {
            assert!(engine(with_strength(0.49)?).is_err());
        }
        for value in [0., 1.1, f32::NAN, f32::INFINITY] {
            assert!(engine(with_strength(value)?).is_err());
        }
        if default_euler {
            let edit = |steps, strength| -> Result<_> {
                Ok(with_strength(strength)?.with_input("steps", scalar(steps)?))
            };
            // The last row is always t=0. Any edit retaining only this row
            // must match the default two-step schedule at half strength.
            for (steps, strength) in [(1, 1.), (6, 0.25)] {
                assert_eq!(
                    baseline,
                    render(&mut engine, edit(steps, strength)?, 1, 2, 4)?
                );
            }
            // Both retain three evaluations, at different fractional times.
            let six = render(&mut engine, edit(6, 0.5)?, 1, 2, 4)?;
            let eight = render(&mut engine, edit(8, 0.375)?, 1, 2, 4)?;
            assert_ne!(six, eight);
            assert!(engine(edit(1, 0.5)?).is_err());
            assert_eq!(six, render(&mut engine, edit(6, 0.5)?, 1, 2, 4)?);
            assert_eq!(baseline, render(&mut engine, seeded(1, 2, 4)?, 1, 2, 4)?);
        }
        let inferred = render(&mut engine, seeded(2, 4, 2)?, 2, 4, 2)?;
        let explicit = seeded(2, 4, 2)?
            .with_input("batch", scalar(2)?)
            .with_input("height", scalar(8)?)
            .with_input("width", scalar(4)?);
        assert_eq!(inferred, render(&mut engine, explicit, 2, 4, 2)?);
        for (name, n) in [("batch", 1), ("height", 4), ("width", 8)] {
            assert!(engine(seeded(2, 4, 2)?.with_input(name, scalar(n)?)).is_err());
        }
        for dims in [[1, 4, 4, 2], [2, 4, 2, 4]] {
            let noise =
                Tensor::from_slice_f32(&data(dims.iter().product::<i64>() as usize), &dims)?;
            assert!(engine(source(2, 4 * factor, 2 * factor)?.with_input("noise", noise)).is_err());
        }
        assert!(engine(seeded(2, 6, 4)?).is_err());
        if rgb {
            let odd = source(1, 5, 8)?
                .with_input("noise", Tensor::from_slice_f32(&data(32), &[1, 4, 2, 4])?);
            assert!(engine(odd).is_err());
        }
        assert_eq!(baseline, render(&mut engine, seeded(1, 2, 4)?, 1, 2, 4)?);
    }
    Ok(())
}

#[test]
fn invalid_edit_strength_fails_before_admission() {
    let root = snapshot(false);
    for strength in [0., 0.24, 1.01, f64::NAN] {
        let err = import_token_pipeline(
            root.path(),
            Arc::new(Admission),
            media_options(NoiseInput::Edit { strength }, 1, 4),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("edit strength"), "{err}");
    }
}

#[test]
fn video_walk_preserves_endpoints_and_matches_independent_frame_renders() -> Result<()> {
    let start = data(60);
    let end: Vec<_> = start.iter().rev().copied().collect();
    let tensor = |v: &[f32]| Tensor::from_slice_f32(v, &[1, 4, 3, 5]);
    let root = snapshot(false);
    let build = |noise, frames| {
        let model = import_token_pipeline(
            root.path(),
            Arc::new(Admission),
            media_options(noise, frames, 2),
        )?;
        use nxrt_metadata::{PixelValueRange, WorkflowOutputRole};
        let output = &model
            .metadata()
            .unwrap()
            .pipeline
            .as_ref()
            .unwrap()
            .workflow
            .outputs["image"];
        assert_eq!(output.role, WorkflowOutputRole::Video);
        assert_eq!(output.value_range, Some(PixelValueRange::ZeroToOne));
        package(root.path(), model)
    };
    assert!(build(NoiseInput::FrameWalk, 1).is_err());
    let mut clip = build(NoiseInput::FrameWalk, 3)?;
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
            .with_input(
                "input_ids",
                Tensor::from_slice_i64(&[1, 7, 2].repeat(3), &[3, 3])?,
            )
            .with_input("start_noise", tensor(&start)?)
            .with_input("end_noise", tensor(&end)?);
    let frames = clip
        .run_pipeline_outputs(request)?
        .aggregate("image")
        .unwrap()
        .to_vec_f32()?;
    assert_eq!(frames.len(), 3 * 180);
    let dir = tempdir()?;
    let product = tokens(root.path(), media_options(NoiseInput::Supplied, 1, 2))?;
    assert!(
        product
            .metadata()
            .unwrap()
            .declaration()
            .document()
            .interfaces["supplied"]
            .outputs
            .as_ref()
            .unwrap()
            .contains_key("rgb_nchw_01")
    );
    let mut single = sampler(dir.path(), product)?;
    let mid: Vec<_> = start
        .iter()
        .zip(&end)
        .map(|(a, b)| (a + b) / 2f32.sqrt())
        .collect();
    for (actual, z) in frames.chunks_exact(180).zip([start, mid, end]) {
        let req = media_request(1)?.with_input("noise", tensor(&z)?);
        let expected = single.run(req)?.to_vec_f32()?;
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 2e-5)
        );
    }
    Ok(())
}

#[test]
fn rgb_edit_matches_diffusers_posterior_mode() -> Result<()> {
    // Diffusers 0.35.2 AutoencoderKL.encode(2*image-1).latent_dist.mode()*0.18215
    let reference: [f32; 60] = [
        -0.01233921,
        -0.01511691,
        -0.01070002,
        -0.01101501,
        -0.01501396,
        -0.00815925,
        -0.01435363,
        -0.0202,
        -0.02202366,
        -0.02522887,
        -0.01799776,
        -0.02120723,
        -0.02384343,
        -0.02131775,
        -0.01973352,
        -0.07081194,
        -0.06760641,
        -0.07762854,
        -0.0802334,
        -0.07085904,
        -0.07675079,
        -0.08623834,
        -0.08214762,
        -0.0761519,
        -0.061025,
        -0.07540867,
        -0.06668322,
        -0.05616811,
        -0.05429817,
        -0.05441456,
        -0.05731061,
        -0.05805185,
        -0.0692353,
        -0.06902501,
        -0.06544841,
        -0.06787669,
        -0.07261191,
        -0.0662365,
        -0.0572095,
        -0.0575086,
        -0.0526754,
        -0.039823,
        -0.03314342,
        -0.03763912,
        -0.04919083,
        0.00426452,
        0.00297351,
        0.00760531,
        0.00749228,
        0.00255523,
        0.00879285,
        0.00472972,
        0.00124387,
        -0.00196172,
        -0.00641054,
        0.00025972,
        -0.00372815,
        -0.00838248,
        -0.00568806,
        -0.00266751,
    ];
    let render = |rgb: bool, storage| -> Result<Vec<f32>> {
        let root = snapshot_with_storage(false, storage);
        let mode = if rgb {
            NoiseInput::ImageEdit { strength: 0.5 }
        } else {
            NoiseInput::Edit { strength: 0.5 }
        };
        let model = tokens(root.path(), media_options(mode, 1, 4))?;
        assert_eq!(model.components().any(|(n, _)| n == "encoder"), rgb);
        let mut engine = sampler(root.path(), model)?;
        let req = media_request(1)?
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?);
        let req = if rgb {
            let pixels: Vec<_> = (0..180).map(|i| (i % 17) as f32 / 16.).collect();
            req.with_input(
                "source_image",
                Tensor::from_slice_f32(&pixels, &[1, 3, 6, 10])?,
            )
        } else {
            req.with_input(
                "source_latent",
                Tensor::from_slice_f32(&reference, &[1, 4, 3, 5])?,
            )
        };
        Ok(engine.run(req)?.to_vec_f32()?)
    };
    let actual = render(true, "F32")?;
    let expected = render(false, "F32")?;
    for (storage, tolerance) in [("F16", 0.002), ("BF16", 0.012)] {
        let pixels = render(true, storage)?;
        assert_eq!(pixels.len(), expected.len());
        for (i, (a, b)) in pixels.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() < tolerance,
                "{storage} edit pixel {i}: {a} vs {b}"
            );
        }
    }
    assert_eq!(actual.len(), 180);
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 2e-5, "pixel {i}: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn anchored_walk_only_uses_first_frame_as_reference() -> Result<()> {
    let root = snapshot(false);
    let mut options = media_options(NoiseInput::AnchoredFrameWalk, 2, 2);
    options.guidance_scale = Some(2.);
    let model = import_token_pipeline(root.path(), Arc::new(Admission), options)?;
    let mut engine = package(root.path(), model)?;
    let render = |engine: &mut Engine, first: &[f32], last: &[f32]| -> Result<Vec<f32>> {
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "input_ids",
            Tensor::from_slice_i64(&[1, 2, 2, 1, 2, 2, 1, 7, 2, 1, 7, 2], &[4, 3])?,
        )
        .with_input("start_noise", Tensor::from_slice_f32(first, &[1, 4, 3, 5])?)
        .with_input("end_noise", Tensor::from_slice_f32(last, &[1, 4, 3, 5])?);
        Ok(engine
            .run_pipeline_outputs(req)?
            .aggregate("image")
            .unwrap()
            .to_vec_f32()?)
    };
    let a = data(60);
    let b: Vec<_> = a.iter().map(|x| -x).collect();
    let ab = render(&mut engine, &a, &b)?;
    let aa = render(&mut engine, &a, &a)?;
    let bb = render(&mut engine, &b, &b)?;
    assert_eq!(ab.len(), 360);
    assert_eq!(ab[..180], aa[..180]);
    assert!(
        ab[180..]
            .iter()
            .zip(&bb[180..])
            .any(|(x, y)| (x - y).abs() > 1e-6)
    );
    Ok(())
}

mod unconditional {
    use super::*;
    use nxrt_engine::application::{ApplicationModel, Argument, Inputs, TensorEntry};
    use nxrt_model_io::program;
    use nxrt_session::Tensor as Native;
    fn control(mut request: Inputs, key: &str, n: i64) -> Result<Inputs> {
        request.insert(key.into(), scalar(n)?);
        Ok(request)
    }
    fn scalar(n: i64) -> Result<Argument> {
        Ok(Argument::Tensor(Native::from_i64(&[], &[n])?))
    }
    fn noise(b: usize, h: usize, w: usize) -> Result<Argument> {
        Ok(Argument::Tensor(Native::from_f32(
            &[b, 3, h, w],
            &unet::data(b * 3 * h * w),
        )?))
    }
    fn seed() -> Result<Argument> {
        Ok(Argument::Tensor(Native::from_raw(
            nxrt_ir::DataType::Uint64,
            vec![],
            &42u64.to_le_bytes(),
        )?))
    }
    fn sampling_product(path: &Path, options: TokenPipelineOptions) -> Result<program::Product> {
        let DiffusersExport::Program(product) =
            crate::import_diffusers(path, Arc::new(Admission), options)?
        else {
            panic!("expected unconditional sampling programs")
        };
        check_components(&product);
        Ok(*product)
    }
    #[test]
    fn waveform_length_aligns_before_sampling_and_crops_each_channel() -> Result<()> {
        let root = dance::snapshot();
        let build = |limit| {
            let mut options = media_options(NoiseInput::Supplied, 1, 3);
            options.latent_height = None;
            options.latent_width = None;
            import_with_audio_limit(root.path(), Arc::new(Admission), options, Some(limit)).map(
                |export| {
                    let DiffusersExport::Program(model) = export else {
                        panic!("expected audio programs")
                    };
                    *model
                },
            )
        };
        assert!(build(28).is_err());
        assert!(build(39).is_err());
        let product = build(40)?;
        check_components(&product);
        let file = root.path().join("dance.nxrtpackage");
        program::write(&product, &file, ModelFormat::Binary, WeightExport::External)?;
        let moved = root.path().join("moved.nxrtpackage");
        fs::rename(file, &moved)?;
        let pair = |name: &str| -> Result<_> {
            let entry = || TensorEntry::Program(name.into());
            Ok((
                ApplicationModel::from_product(&product, Default::default(), Some(entry()))?,
                ApplicationModel::open_tensors(&moved, Default::default(), entry())?,
            ))
        };
        let mut seeded = pair("seeded")?;
        let mut supplied = pair("supplied")?;
        assert!(seeded.0.audio("supplied").is_err());
        drop(product);
        let mut render = |length: Option<i64>, noise: Option<usize>| -> Result<Vec<f32>> {
            let (entry, (direct, reopened)) = if noise.is_some() {
                ("supplied", &mut supplied)
            } else {
                ("seeded", &mut seeded)
            };
            let request = || -> Result<Inputs> {
                let mut inputs: Inputs = if let Some(n) = noise {
                    [(
                        "noise".into(),
                        Argument::Tensor(Native::from_f32(&[1, 2, n], &dance::signal(n * 2))?),
                    )]
                    .into()
                } else {
                    [("seed".into(), seed()?)].into()
                };
                if let Some(n) = length {
                    inputs.insert("audio_samples".into(), scalar(n)?);
                }
                Ok(inputs)
            };
            let out = reopened.run(request()?)?;
            let audio = &out["audio"];
            let n = usize::try_from(length.unwrap_or(noise.unwrap_or(32) as i64))?;
            assert_eq!(audio.shape, [1, 2, n]);
            assert_eq!(
                audio.to_vec_f32(),
                direct.run(request()?)?["audio"].to_vec_f32()
            );
            let wav = reopened.audio(entry)?.encode_buffered(audio, 44 + n * 4)?;
            assert_eq!(wav.bytes.len(), 44 + n * 4);
            assert_eq!(wav.bytes, direct.render_audio(entry, request()?)?.bytes);
            Ok(audio.to_vec_f32())
        };
        let default = render(None, None)?;
        let padded = render(Some(16), None)?;
        let cropped = render(Some(13), None)?;
        for (channel, full) in cropped.chunks_exact(13).zip(padded.chunks_exact(16)) {
            assert_eq!(channel, &full[..13]);
        }
        for n in [i64::MIN, 0, 11, 41, i64::MAX] {
            let err = render(Some(n), None).unwrap_err();
            let message = format!("{err:#}");
            assert!(
                message.contains("draw_noise") && message.contains("audio_samples"),
                "{message}"
            );
        }
        for n in [12, 15, 20] {
            assert!(render(Some(13), Some(n)).is_err());
        }
        assert!(render(None, Some(15)).is_err());
        // Diffusers 0.35.2 UNet1DModel and IPNDMScheduler, three steps,
        // dance::signal for all parameters and both channels of the aligned input.
        let short: [f32; 32] = [
            -0.2390078, -0.2085539, -0.2191951, -0.2097239, -0.1994758, -0.1852195, -0.1721345,
            -0.1624259, -0.1564078, -0.1487819, -0.1394735, -0.1308798, -0.113875, -0.1058363,
            -0.0767768, -0.07598, 0.4190587, 0.4223787, 0.4179077, 0.2023658, 0.2153711, 0.228924,
            0.2409084, 0.2545267, 0.2698944, 0.2849042, 0.2994269, 0.3144284, 0.3256029, 0.3206243,
            0.2746761, 0.2281305,
        ];
        let long: [f32; 80] = [
            -0.2419683, -0.212308, -0.2209273, -0.2104043, -0.1984684, -0.1839219, -0.170477,
            -0.1586666, -0.1490151, -0.1390378, -0.1285387, -0.1172227, -0.1050843, -0.0930099,
            -0.0813275, -0.0709235, -0.0609198, -0.0503781, -0.0385294, -0.2726403, -0.2577916,
            -0.2434749, -0.2301245, -0.2173921, -0.2048759, -0.1921287, -0.1791939, -0.1660792,
            -0.1527927, -0.1397073, -0.1268796, -0.115567, -0.1053247, -0.0943147, -0.0831484,
            -0.0740387, -0.0586897, -0.0506016, -0.2680619, -0.2649231, 0.2570312, 0.2580413,
            0.2513225, 0.2616758, 0.2748644, 0.2901717, 0.3048274, 0.3203237, 0.3365302, 0.3514853,
            0.3653891, 0.3784533, 0.3907356, 0.4031581, 0.4162621, 0.429022, 0.4417509, 0.2269477,
            0.2382486, 0.2613566, 0.2703533, 0.2797446, 0.2903708, 0.3007976, 0.3111854, 0.3216153,
            0.3320605, 0.3425918, 0.3531823, 0.3634176, 0.3732297, 0.3833737, 0.3939994, 0.4060438,
            0.4176778, 0.4303787, 0.2143921, 0.2086762, 0.1769439, 0.1314564,
        ];
        for (n, expected) in [(16, short.as_slice()), (40, long.as_slice())] {
            let full = render(None, Some(n))?;
            for (&a, &b) in full.iter().zip(expected) {
                assert!((a - b).abs() < 2e-5, "{n} samples: {a} vs {b}");
            }
            let clipped = render(Some(n as i64 - 3), Some(n))?;
            for (channel, aligned) in clipped.chunks_exact(n - 3).zip(full.chunks_exact(n)) {
                assert_eq!(channel, &aligned[..n - 3]);
            }
        }
        assert_eq!(render(Some(12), None)?.len(), 24);
        assert_eq!(render(None, None)?, default);
        Ok(())
    }

    #[test]
    fn native_audio_rebuilds_ipndm_grid_and_resets_history() -> Result<()> {
        let root = dance::snapshot();
        let d = inspect_dance_diffusion(root.path(), Limits::default())?;
        let build = |batch, steps, guidance| {
            let mut o = media_options(NoiseInput::Supplied, batch, steps);
            o.latent_height = None;
            o.latent_width = None;
            o.guidance_scale = guidance;
            sampling_product(root.path(), o)
        };
        assert!(build(1, 0, None).is_err());
        assert!(build(2, 5, None).is_err());
        assert!(build(1, 5, Some(2.)).is_err());
        let model = build(1, 5, None)?;
        let mut engine = ApplicationModel::from_product(
            &model,
            Default::default(),
            Some(TensorEntry::Program("supplied".into())),
        )?;
        let delivery = engine.audio("supplied")?;
        let media = delivery.format();
        assert_eq!(usize::from(media.channels.get()), d.channels());
        assert_eq!(media.sample_rate_hz.get(), u32::try_from(d.sample_rate())?);
        assert_eq!(media.container, nxrt_metadata::MediaContainer::Wav);
        assert_eq!(media.encoding, nxrt_metadata::MediaEncoding::PcmS16Le);
        let expected: [f32; 64] = [
            -0.2900089, -0.2532775, -0.2653009, -0.2541113, -0.2444577, -0.2315181, -0.2198541,
            -0.2088699, -0.197704, -0.1862045, -0.1737744, -0.1601023, -0.1449939, -0.1303826,
            -0.1162659, -0.1026631, -0.0894044, -0.0759349, -0.0606845, -0.3289861, -0.3129963,
            -0.2973874, -0.2834379, -0.2735646, -0.265846, -0.2558921, -0.2444687, -0.2323073,
            -0.2103796, -0.200536, -0.1641448, -0.1630615, 0.4764406, 0.4754743, 0.4669063,
            0.4800615, 0.4974857, 0.5173064, 0.2842455, 0.3031565, 0.3206611, 0.3366355, 0.3512523,
            0.3653551, 0.3787746, 0.3919736, 0.4049319, 0.4161087, 0.42667, 0.4368865, 0.4464781,
            0.4754699, 0.4845614, 0.4941395, 0.5058293, 0.5187612, 0.5323201, 0.2938209, 0.3076264,
            0.3213396, 0.3309398, 0.3220196, 0.2637693, 0.2054281,
        ];
        // Diffusers 0.35.2 UNet1DModel with each parameter and the input
        // initialized by dance::signal, IPNDMScheduler.set_timesteps per run.
        let two: [f32; 64] = [
            -0.1839251, -0.1612317, -0.1668485, -0.1591696, -0.1507881, -0.1404973, -0.131066,
            -0.1224139, -0.1144299, -0.1062308, -0.0975643, -0.0881659, -0.0779724, -0.0680728,
            -0.05847, -0.0491776, -0.0401651, -0.0308837, -0.0207748, -0.2055185, -0.1947384,
            -0.1841103, -0.174144, -0.1660487, -0.1590998, -0.1510129, -0.1420493, -0.1330923,
            -0.1182452, -0.1099449, -0.0872674, -0.0849132, 0.2953916, 0.2974899, 0.2927389,
            0.3017389, 0.3131002, 0.3263793, 0.1544459, 0.1674892, 0.1802501, 0.1920495, 0.2030583,
            0.2136188, 0.223671, 0.2335543, 0.2432494, 0.2521778, 0.2607951, 0.2692344, 0.2774203,
            0.291898, 0.2998239, 0.3078795, 0.3166521, 0.3259498, 0.3355375, 0.1606203, 0.1705515,
            0.1805631, 0.1883015, 0.1833594, 0.1496601, 0.114043,
        ];
        let seven: [f32; 64] = [
            -0.3063782, -0.2675433, -0.2808793, -0.2692187, -0.2595587, -0.2463758, -0.2345267,
            -0.2233603, -0.2118901, -0.2000669, -0.1872297, -0.17307, -0.1573723, -0.1422059,
            -0.1275672, -0.1134809, -0.0997391, -0.0857882, -0.0698975, -0.3483632, -0.3317082,
            -0.3154806, -0.3010613, -0.2910609, -0.2833727, -0.2732825, -0.2616518, -0.2492278,
            -0.226457, -0.2166829, -0.1782232, -0.177606, 0.503599, 0.5019509, 0.4928528, 0.506484,
            0.5246641, 0.5452822, 0.3057547, 0.3253866, 0.3434543, 0.3599111, 0.3749222, 0.3894032,
            0.4031707, 0.4167094, 0.4299985, 0.4413705, 0.4520792, 0.462418, 0.4720675, 0.503323,
            0.5124309, 0.5220621, 0.5339804, 0.5472484, 0.5612032, 0.3158494, 0.3300655, 0.3442094,
            0.3539394, 0.3444442, 0.2823063, 0.2205621,
        ];
        let request = |steps: Option<i64>| -> Result<Inputs> {
            let mut inputs: Inputs = [(
                "noise".into(),
                Argument::Tensor(Native::from_f32(&[1, 2, 32], &dance::signal(64))?),
            )]
            .into();
            if let Some(n) = steps {
                inputs.insert("steps".into(), scalar(n)?);
            }
            Ok(inputs)
        };
        for (steps, expected) in [
            (None, expected),
            (Some(2), two),
            (Some(7), seven),
            (Some(1), [0.; 64]),
            (None, expected),
        ] {
            if steps == Some(7) {
                for bad in [0, -1, 10001, i64::MAX] {
                    assert!(engine.run(request(Some(bad))?).is_err());
                }
            }
            let outputs = engine.run(request(steps)?)?;
            let wav = delivery.encode_buffered(&outputs["audio"], 44 + 2 * expected.len())?;
            assert_eq!(wav.channels, 2);
            assert_eq!(wav.sample_rate_hz, u32::try_from(d.sample_rate())?);
            assert_eq!(&wav.bytes[..4], b"RIFF");
            assert_eq!(&wav.bytes[8..12], b"WAVE");
            assert_eq!(wav.bytes.len(), 44 + 2 * expected.len());
            let actual = outputs["audio"].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (x - y).abs() < 2e-5,
                    "steps {steps:?}, audio sample {i}: {x} vs {y}"
                );
            }
        }
        Ok(())
    }

    fn open_pixel(
        path: &Path,
        options: TokenPipelineOptions,
        entry: &str,
    ) -> Result<ApplicationModel> {
        let product = sampling_product(path, options)?;
        let out = path.join("package");
        program::write(&product, &out, ModelFormat::Binary, WeightExport::External)?;
        let moved = path.join("moved");
        fs::rename(out, &moved)?;
        let select = || TensorEntry::Program(entry.into());
        let mut direct =
            ApplicationModel::from_product(&product, Default::default(), Some(select()))?;
        drop(product);
        let mut projected = ApplicationModel::open_tensors(
            &moved,
            Default::default(),
            TensorEntry::Projection(entry.into()),
        )?;
        let mut reopened = ApplicationModel::open_tensors(&moved, Default::default(), select())?;
        let request = || -> Result<Inputs> {
            Ok(if entry == "seeded" {
                [("seed".into(), seed()?)].into()
            } else {
                [("noise".into(), noise(1, 2, 2)?)].into()
            })
        };
        assert_eq!(
            direct.run(request()?)?["image"].to_vec_f32(),
            reopened.run(request()?)?["image"].to_vec_f32()
        );
        assert_eq!(
            direct.run(request()?)?["image"].to_vec_f32(),
            projected.run(request()?)?["rgb_nchw_01"].to_vec_f32()
        );
        Ok(reopened)
    }
    #[test]
    fn step_defaults_do_not_specialize_graphs() -> Result<()> {
        for root in [unet::pixel_checkpoint(), dance::snapshot()] {
            let export = |steps| -> Result<_> {
                let mut options = media_options(NoiseInput::Supplied, 1, steps);
                options.latent_height = None;
                options.latent_width = None;
                let product = sampling_product(root.path(), options)?;
                let mut doc = product.metadata().unwrap().declaration().document().clone();
                for program in doc.programs.values_mut() {
                    assert_eq!(
                        program.inputs.get_mut("steps").unwrap().default.take(),
                        Some(nxrt_metadata::program::Scalar::Number(steps.into()))
                    );
                }
                let dir = tempdir()?;
                program::write(
                    &product,
                    dir.path().join("pkg").as_path(),
                    ModelFormat::Binary,
                    WeightExport::ByName,
                )?;
                let mut graphs = std::collections::BTreeMap::new();
                for file in fs::read_dir(dir.path().join("pkg/portable"))? {
                    let file = file?;
                    if file.path().extension().is_some_and(|ext| ext == "onnx") {
                        graphs.insert(file.file_name(), fs::read(file.path())?);
                    }
                }
                assert_eq!(graphs.len(), product.components().count());
                Ok((doc, graphs))
            };
            let (a, x) = export(2)?;
            let (b, y) = export(7)?;
            assert_eq!(a, b);
            assert!(x == y);
        }
        Ok(())
    }
    #[test]
    fn pixel_velocity_ddim_reuses_zero_snr_grid_across_requests() -> Result<()> {
        let root = unet::pixel_checkpoint();
        let path = root.path();
        let config = "scheduler/scheduler_config.json";
        let mut cfg: Value = read_json(&path.join(config), Limits::default())?;
        cfg["prediction_type"] = json!("v_prediction");
        cfg["timestep_spacing"] = json!("trailing");
        cfg["rescale_betas_zero_snr"] = json!(true);
        write(path, config, cfg);
        let mut options = media_options(NoiseInput::Supplied, 1, 3);
        options.latent_height = None;
        options.latent_width = None;
        let mut engine = open_pixel(path, options, "supplied")?;
        // Diffusers 0.44.0 UNet2DModel and DDIMScheduler with identical weights and noise.
        for (steps, expected) in [
            (
                1,
                [
                    0.6236666, 0.6005523, 0.5543236, 0.5476075, 0.5618129, 0.5386986, 0.5749959,
                    0.6196041, 0.5163575, 0.5593709, 0.5879766, 0.6403975,
                ],
            ),
            (
                3,
                [
                    0.562058, 0.542318, 0.4925974, 0.4957964, 0.5227787, 0.5030388, 0.5647505,
                    0.6328738, 0.5064384, 0.5751919, 0.6269494, 0.7094092,
                ],
            ),
        ] {
            let pixels = engine.run(
                [
                    ("steps".into(), scalar(steps)?),
                    ("noise".into(), noise(1, 2, 2)?),
                ]
                .into(),
            )?["image"]
                .to_vec_f32();
            assert_eq!(pixels.len(), expected.len());
            for (x, y) in pixels.iter().zip(expected) {
                assert!((x - y).abs() < 2e-5, "{steps} steps: {x} vs {y}");
            }
        }
        Ok(())
    }

    // Diffusers 0.35.2 UNet2DModel + DDIMScheduler with eta zero.
    // Parameters and initial noise use the same independent unet::data sequence.
    #[test]
    fn pixel_ddim_reuses_rectangular_batches_and_checks_both_noise_paths() -> Result<()> {
        let root = unet::pixel_checkpoint();
        let path = root.path();
        let mut cfg: Value = read_json(&path.join("unet/config.json"), Limits::default())?;
        cfg["sample_size"] = json!([2, 4]);
        write(path, "unet/config.json", cfg);
        let mut o = media_options(NoiseInput::Supplied, 1, 3);
        o.latent_height = None;
        o.latent_width = None;
        o.max_output_pixels = 16;
        let mut draw = open_pixel(path, o, "seeded")?;
        let mut supplied_model = ApplicationModel::open_tensors(
            &path.join("moved"),
            Default::default(),
            TensorEntry::Program("supplied".into()),
        )?;
        let seeded = || -> Result<Inputs> { Ok([("seed".into(), seed()?)].into()) };
        let supplied =
            |b, h, w| -> Result<Inputs> { Ok([("noise".into(), noise(b, h, w)?)].into()) };
        assert!(draw.run(Inputs::new()).is_err());
        let mut both = seeded()?;
        both.insert("noise".into(), noise(1, 2, 4)?);
        assert!(draw.run(both).is_err());
        let mut render = |req: Inputs| -> Result<_> {
            let model = if req.contains_key("seed") {
                &mut draw
            } else {
                &mut supplied_model
            };
            let result = model.run(req)?;
            let image = &result["image"];
            Ok((image.shape.to_vec(), image.to_vec_f32()))
        };
        let baseline = render(seeded()?)?;
        assert_eq!(baseline.0, [1, 3, 2, 4]);
        let (shape, pixels) = render(control(supplied(2, 2, 4)?, "steps", 2)?)?;
        assert_eq!(shape, [2, 3, 2, 4]);
        // Diffusers 0.35.2 UNet2DModel and DDIMScheduler, eta=0, two steps.
        let expected = [
            0.4092446, 0.4155304, 0.4362841, 0.454383, 0.4410944, 0.4380248, 0.4589167, 0.49486,
            0.516932, 0.5102172, 0.5318112, 0.5633933, 0.6021702, 0.6187212, 0.6345563, 0.6775404,
            0.6347648, 0.6582924, 0.6791282, 0.3779159, 0.4091767, 0.449347, 0.4633049, 0.4810664,
            0.4970001, 0.5001478, 0.5165762, 0.5357614, 0.5300341, 0.5213226, 0.5392644, 0.5782671,
            0.605477, 0.5952343, 0.611571, 0.6441531, 0.6890099, 0.7031003, 0.3776816, 0.4215061,
            0.3837038, 0.4023435, 0.4223854, 0.461148, 0.4958395, 0.5364664, 0.5537659, 0.5777078,
        ];
        for (i, (x, y)) in pixels.into_iter().zip(expected).enumerate() {
            assert!((x - y).abs() < 2e-5, "pixel {i}: {x} vs {y}");
        }
        let mut resized = seeded()?;
        resized.extend([
            ("batch".into(), scalar(2)?),
            ("width".into(), scalar(2)?),
            ("height".into(), scalar(4)?),
        ]);
        assert_eq!(render(resized)?.0, [2, 3, 4, 2]);
        for invalid in [
            control(seeded()?, "width", 3)?,
            control(seeded()?, "batch", 3)?,
            control(seeded()?, "height", i64::MAX)?,
            supplied(1, 2, 3)?,
            supplied(3, 2, 4)?,
            control(supplied(2, 2, 4)?, "batch", 1)?,
            control(supplied(1, 2, 4)?, "height", 4)?,
        ] {
            assert!(render(invalid).is_err());
        }
        assert_eq!(render(seeded()?)?, baseline);
        Ok(())
    }

    #[test]
    fn denoise_function_matches_expansion_and_preserves_cancellation() -> Result<()> {
        compare_denoise(false)
    }

    #[test]
    #[ignore = "explicit native timing probe, no latency assertion"]
    fn measure_denoise_functions() -> Result<()> {
        compare_denoise(true)
    }

    fn compare_denoise(measure: bool) -> Result<()> {
        use nxrt_engine::pipeline::program::{Budget, ProgramRuntime, Strategy};
        use nxrt_metadata::program::{Names, Step};
        use nxrt_session::{ExecutionProviderOrder, HostTensorAllocator};
        use std::cell::Cell;
        for (root, id, output) in [
            (unet::pixel_checkpoint(), "pkg.nxrt.denoise.ddim@1", "image"),
            (dance::snapshot(), "pkg.nxrt.denoise.ipndm@1", "audio"),
        ] {
            let mut opts = media_options(NoiseInput::Supplied, 1, 3);
            opts.latent_height = None;
            opts.latent_width = None;
            let product = sampling_product(root.path(), opts)?;
            let doc = product.metadata().unwrap().declaration().document();

            assert_eq!(doc.functions.len(), 1);
            assert!(matches!(doc.functions[id].body.as_slice(), [Step::Loop(_)]));
            let entries = ["seeded", "supplied"];
            for entry in entries {
                let calls = doc.programs[entry]
                    .body
                    .iter()
                    .filter_map(|s| match s {
                        Step::Call(op) => Some(op.function.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                assert_eq!(calls, [id]);
            }
            let resources =
                ExecutionProviderOrder::new(Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?))
                    .into();
            let mut runtime = ProgramRuntime::from_product(
                &product,
                &entries,
                &resources,
                &Names::new(),
                Names::new(),
                HostTensorAllocator::standalone(),
            )?;
            let budget = Budget {
                instructions: 128,
                events: 0,
                bytes: 1 << 20,
            };
            for entry in entries {
                let inputs = || -> Result<_> {
                    let (key, Argument::Tensor(value)) = (if entry == "seeded" {
                        ("seed", seed()?)
                    } else if output == "audio" {
                        (
                            "noise",
                            Argument::Tensor(Native::from_f32(&[1, 2, 32], &dance::signal(64))?),
                        )
                    } else {
                        ("noise", noise(1, 4, 4)?)
                    }) else {
                        unreachable!()
                    };
                    Ok(Names::from([(key.into(), value)]))
                };
                let mut expected = None;
                let strategies = [Strategy::Reference, Strategy::Reuse, Strategy::Specialize];
                for strategy in strategies {
                    runtime.set_strategy(strategy);
                    let polls = Cell::new(0);
                    let out = runtime.run(entry, inputs()?, budget, &|| {
                        polls.set(polls.get() + 1);
                        false
                    })?;
                    let actual = (
                        out.values[output].to_vec_f32(),
                        out.invocations,
                        polls.get(),
                    );
                    assert_eq!(&actual, expected.get_or_insert_with(|| actual.clone()));
                    let stop = polls.get() / 2;
                    assert!(stop > 0);
                    polls.set(0);
                    assert!(
                        runtime
                            .run(entry, inputs()?, budget, &|| {
                                polls.set(polls.get() + 1);
                                polls.get() >= stop
                            })
                            .is_err()
                    );
                    assert_eq!(polls.get(), stop);
                    let retry = runtime.run(entry, inputs()?, budget, &|| false)?;
                    assert_eq!(retry.values[output].to_vec_f32(), actual.0);
                    assert_eq!(retry.invocations, actual.1);
                }
                if measure {
                    let mut samples = strategies.map(|_| Vec::new());
                    for round in 0..24 {
                        for index in 0..strategies.len() {
                            let i = (round + index) % strategies.len();
                            runtime.set_strategy(strategies[i]);
                            let request = inputs()?;
                            let start = std::time::Instant::now();
                            let result = runtime.run(entry, request, budget, &|| false)?;
                            let elapsed = start.elapsed();
                            assert_eq!(
                                result.values[output].to_vec_f32(),
                                expected.as_ref().unwrap().0
                            );
                            if round >= 3 {
                                samples[i].push(elapsed);
                            }
                        }
                    }
                    for (strategy, mut durations) in strategies.into_iter().zip(samples) {
                        durations.sort();
                        eprintln!(
                            "{id} {entry} {strategy:?} n={} median={:?}",
                            durations.len(),
                            durations[durations.len() / 2]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn native_pixel_ddim_matches_three_steps() -> Result<()> {
        let mut comparisons = References::default();
        let root = unet::pixel_checkpoint();
        let build = |max_pixels| {
            let mut o = media_options(NoiseInput::Supplied, 1, 3);
            o.max_output_pixels = max_pixels;
            o.latent_height = None;
            o.latent_width = None;
            sampling_product(root.path(), o)
        };
        assert!(build(15).err().unwrap().to_string().contains("16 pixels"));
        let product = build(16)?;
        let mut engine = ApplicationModel::from_product(
            &product,
            Default::default(),
            Some(TensorEntry::Program("supplied".into())),
        )?;
        let pixels = engine.run([("noise".into(), noise(1, 4, 4)?)].into())?["image"].to_vec_f32();
        let expected: [f32; 48] = [
            0.4241205, 0.4326029, 0.4552293, 0.4709548, 0.4481823, 0.434053, 0.4513472, 0.4941622,
            0.5108666, 0.4877875, 0.5032236, 0.5500063, 0.5882061, 0.5690123, 0.585703, 0.6361669,
            0.6877962, 0.6765006, 0.6992031, 0.3626865, 0.3905492, 0.3918034, 0.4046992, 0.4691792,
            0.4605827, 0.4576351, 0.4701819, 0.5418413, 0.5588345, 0.5728776, 0.5907669, 0.6524848,
            0.5926533, 0.6169192, 0.639303, 0.6874529, 0.693655, 0.728619, 0.3672829, 0.4039911,
            0.4039049, 0.4379884, 0.4487959, 0.489456, 0.5170358, 0.5760858, 0.5997909, 0.6239861,
        ];
        assert_eq!(pixels.len(), expected.len());
        comparisons.compare(&pixels, &expected, 2e-5, format_args!("pixel"));
        let mut cfg: Value = read_json(&root.path().join("unet/config.json"), Limits::default())?;
        cfg["attention_head_dim"] = json!(3);
        write(root.path(), "unet/config.json", cfg);
        assert!(format!("{:#}", build(16).err().unwrap()).contains("head"));
        comparisons.finish()
    }
}
// Diffusers 0fe91f0, time and position IDs follow each pipeline convention.
// Every parameter and each input tensor starts its own flow::weights sequence.
#[test]
fn native_packed_predictions_match_diffusers() -> Result<()> {
    let mut comparisons = References::default();
    let expected: [[f32; 64]; 4] = [
        [
            0.5895895, -0.121873, -0.8312371, -0.4355498, -0.5506154, 0.5714911, 0.6968478,
            0.2771024, -0.9436694, -0.4947966, -0.5422636, 0.3546053, 0.8041061, 0.6691214,
            -0.3831551, -0.4296441, 0.5974754, 0.1184995, -0.8111763, -0.338498, -0.6011565,
            0.4395692, 0.7014581, 0.3998289, -0.7056967, -0.5770535, -0.3547524, -0.0074889,
            0.8054408, 0.4794185, -0.0568333, -0.6823061, 0.5962361, 0.0614133, -0.5905405,
            -0.3479428, -0.4083802, 0.0963784, 0.6962942, 0.0791565, -0.4720112, -0.7664177,
            -0.1637549, -0.1779191, 0.7963524, 0.3916034, 0.0628322, -0.5944468, 0.6241584,
            -0.3824893, -0.5455084, -0.5813473, -0.1142738, 0.1438749, 0.7243475, -0.1354655,
            -0.453961, -0.8590554, -0.0004178, 0.0194778, 0.8245366, 0.3264742, -0.0879739,
            -0.5375813,
        ],
        [
            0.5890865, -0.1224241, -0.8265439, -0.43754, -0.5564845, 0.5714743, 0.6964046,
            0.2705771, -0.9403448, -0.4786842, -0.5453606, 0.3492539, 0.8037226, 0.6697667,
            -0.3884445, -0.4253547, 0.5986016, 0.1184226, -0.8091721, -0.3407273, -0.6080483,
            0.4409189, 0.7026765, 0.3943891, -0.704659, -0.5623379, -0.357744, -0.0121388,
            0.8067514, 0.4806148, -0.0624508, -0.6805061, 0.5984845, 0.0613322, -0.5884557,
            -0.3504927, -0.4142537, 0.0964631, 0.6986283, 0.0730005, -0.4710297, -0.7553199,
            -0.1662208, -0.1829554, 0.7987721, 0.3928301, 0.0582848, -0.5934505, 0.6267916,
            -0.3855644, -0.5429767, -0.5858397, -0.1187547, 0.1444245, 0.7270764, -0.1435767,
            -0.4530321, -0.8476526, -0.0018778, 0.0152534, 0.8273611, 0.3275196, -0.0939215,
            -0.5361073,
        ],
        [
            0.5710784, -0.0841448, -0.9000173, -0.4841609, -0.5042262, 0.5633417, 0.6755567,
            0.3448044, -1.0158801, -0.5018294, -0.4910781, 0.3395275, 0.7800349, 0.6641268,
            -0.28749, -0.4641806, 0.5786477, 0.1440773, -0.8494179, -0.3551615, -0.5661197,
            0.4157437, 0.6780202, 0.4470856, -0.7381024, -0.5712098, -0.3056199, -0.0478727,
            0.7773927, 0.4489585, 0.0452156, -0.7049032, 0.6046547, 0.1136434, -0.6403921,
            -0.4017071, -0.4077939, 0.1027054, 0.7041777, 0.1482732, -0.5082079, -0.7845234,
            -0.1488735, -0.2005547, 0.8037007, 0.3870935, 0.1739458, -0.6457505, 0.6103315,
            -0.3347356, -0.5759706, -0.6480402, -0.0911595, 0.1416513, 0.7108425, -0.0574311,
            -0.4749193, -0.8667444, 0.027572, -0.0022282, 0.8113536, 0.323293, 0.0280661,
            -0.5703754,
        ],
        [
            0.6654764, -0.0812675, -0.9021298, -0.7458315, -0.6193128, 0.6459376, 0.7717831,
            0.4934939, -0.8226115, -0.6822429, -0.6661995, 0.5065792, 0.8780897, 0.8007029,
            -0.2211646, -0.5043315, 0.7218052, 0.1664467, -0.8733041, -0.5433002, -0.716342,
            0.5095084, 0.8234838, 0.5733076, -0.5436574, -0.7495211, -0.524958, 0.0337556,
            0.9251624, 0.5778341, 0.0712809, -0.7807292, 0.7331528, 0.1526936, -0.6909776,
            -0.6335744, -0.5066186, 0.2095448, 0.8342823, 0.2328387, -0.3046474, -0.9541256,
            -0.3140897, -0.1478112, 0.9354119, 0.4731272, 0.2443746, -0.7464795, 0.6992963,
            -0.2671828, -0.5661914, -0.8940037, -0.2144074, 0.2419003, 0.8010602, 0.0622801,
            -0.2574252, -0.9954584, -0.1478715, 0.0614329, 0.9028242, 0.4283323, 0.1151659,
            -0.6223959,
        ],
    ];
    use PackedImageModel::*;
    for ((model, time), reference) in [(Bria, 731.), (Fibo, 731.), (LongCat, 0.731), (Ovis, 0.731)]
        .into_iter()
        .zip(expected)
    {
        let root = flow::packed_checkpoint(false, model);
        let build = |kind: PackedImageModel| {
            kind.import(
                &root.path().join("transformer"),
                FlowGeometry {
                    batch: 1,
                    text_tokens: 3,
                    rows: 2,
                    columns: 2,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let wrong = match model {
            PackedImageModel::Bria => PackedImageModel::Fibo,
            _ => PackedImageModel::Bria,
        };
        assert!(build(wrong).is_err());
        let mut engine = package(root.path(), build(model)?.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&flow::weights(64), &[1, 4, 16])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&flow::weights(96), &[1, 3, 32])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[time], &[1])?);
        if matches!(model, PackedImageModel::Fibo) {
            req = req.with_input(
                "text_encoder_layers",
                Tensor::from_slice_f32(&flow::weights(72), &[2, 1, 3, 12])?,
            );
        }
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), reference.len());
        comparisons.compare(&actual, &reference, 2e-5, format_args!("prediction"));
    }
    comparisons.finish()
}
mod audio;
mod patch;

mod video;
fn values(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 19) as f32 - 9.) / 32.).collect()
}
pub(super) fn weight_values(name: &str, n: usize) -> Vec<f32> {
    let mut v = values(n);
    if name.starts_with("transformer_blocks.1.") || name.starts_with("blocks.1.") {
        for f in &mut v {
            *f *= -0.75;
        }
    }
    v
}
mod qwen;

mod sd3;
pub(super) fn distinct_weights(key: &str, n: usize) -> Vec<f32> {
    // Distinguish same-shaped projections, including SwiGLU gate and value.
    let mut data = weight_values(key, n);
    data.rotate_right((key.bytes().map(usize::from).sum::<usize>() % 13) % n);
    data
}

mod aura;
mod chroma;
mod fibo2;
mod flux2;
mod image_flow;

mod conditioned_unet;
mod cosmos;
mod cosmos3;
mod ernie;
mod hidream;
mod hunyuan_dit;
mod ideogram;
mod joint;
mod joint_video;
mod joy;
mod kandinsky;
mod krea;
mod ltx;
mod lumina;
mod mochi;
mod nucleus;
mod omnigen;
mod prior;
mod prx;
mod refiners;
mod sana;
mod view;
mod world;
mod zimage;

#[test]
fn spatial_requests_reuse_one_package_and_restore_defaults() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        write_clip_tokenizers(root.path())?;
        let build = |noise, h, w| -> Result<_> {
            let mut options = media_options(noise, 1, 2);
            options.max_output_pixels = 96;
            options.latent_height = Some(h);
            options.latent_width = Some(w);
            options.guidance_scale = Some(2.);
            import_diffusers(root.path(), Arc::new(Admission), options)
        };
        let mut engine = package(root.path(), build(NoiseInput::Supplied, 3, 5)?)?;
        let request = || {
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_negative_prompt("b")
        };
        let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
        let seeded = || -> Result<_> {
            Ok(request().with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let render = |engine: &mut Engine, req, h: i64, w: i64| -> Result<_> {
            let result = engine.run_pipeline_outputs(req)?;
            let image = result.aggregate("image").unwrap();
            assert_eq!(image.shape(), [1, 3, h, w]);
            let pixels = image.to_vec_f32()?;
            assert!(pixels.iter().all(|x| (0.0..=1.0).contains(x)));
            Ok(pixels)
        };
        let default = render(&mut engine, seeded()?, 6, 10)?;
        for (h, w) in [(8, 8), (10, 6), (6, 16)] {
            let req = seeded()?
                .with_input("height", scalar(h)?)
                .with_input("width", scalar(w)?);
            let actual = render(&mut engine, req, h, w)?;
            // Fixed-shape stream export is independent of the new draw path and time IDs.
            let dir = tempdir()?;
            let mut fixed = package(
                dir.path(),
                build(NoiseInput::Philox, h as usize / 2, w as usize / 2)?,
            )?;
            let words = PhiloxSeed::new(42)
                .root()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let req = request().with_input(
                "stream",
                Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
            );
            assert_eq!(actual, render(&mut fixed, req, h, w)?);
        }
        let supplied = || -> Result<_> {
            Ok(request().with_input("noise", Tensor::from_slice_f32(&data(64), &[1, 4, 4, 4])?))
        };
        let implicit = render(&mut engine, supplied()?, 8, 8)?;
        assert_eq!(
            implicit,
            render(
                &mut engine,
                supplied()?.with_input("width", scalar(8)?),
                8,
                8
            )?
        );
        assert!(
            engine
                .run_pipeline_outputs(supplied()?.with_input("height", scalar(6)?))
                .is_err()
        );
        for (h, w) in [
            (0, 4),
            (-2, 4),
            (8, 7),
            (10, 10),
            (i64::MIN, 2),
            (2, i64::MAX),
            (i64::MAX - 1, i64::MAX - 1),
        ] {
            let req = seeded()?
                .with_input("height", scalar(h)?)
                .with_input("width", scalar(w)?);
            assert!(
                engine.run_pipeline_outputs(req).is_err(),
                "accepted {h}x{w}"
            );
        }
        assert_eq!(default, render(&mut engine, seeded()?, 6, 10)?);
    }
    Ok(())
}

#[test]
fn checkpoint_grid_defaults_are_baked_into_requests() -> Result<()> {
    for (xl, size, width, expected) in [
        (false, json!(3), None, 6),
        (true, json!([3, 5]), None, 10),
        (true, json!([3, 5]), Some(4), 8),
    ] {
        let root = snapshot(xl);
        let path = root.path();
        write_clip_tokenizers(path)?;
        let build = |noise| {
            let mut options = media_options(noise, 1, 2);
            options.latent_height = None;
            options.latent_width = width;
            import_diffusers(path, Arc::new(Admission), options)
        };
        let mut cfg: Value = read_json(&path.join("unet/config.json"), Limits::default())?;
        cfg["sample_size"] = json!([0, 5]);
        write(path, "unet/config.json", cfg.clone());
        assert!(
            build(NoiseInput::Supplied)
                .err()
                .unwrap()
                .to_string()
                .contains("sample_size")
        );
        cfg["sample_size"] = size;
        write(path, "unet/config.json", cfg);
        assert!(
            build(NoiseInput::Philox)
                .err()
                .unwrap()
                .to_string()
                .contains("fixed grids")
        );
        let dir = tempdir()?;
        let mut engine = package(dir.path(), build(NoiseInput::Supplied)?)?;
        drop(root);
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        42u64.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                );
        let result = engine.run_pipeline_outputs(request)?;
        assert_eq!(
            result.aggregate("image").unwrap().shape(),
            [1, 3, 6, expected]
        );
    }
    Ok(())
}

#[test]
fn cfg_switch_matches_fixed_branches_and_restores_positive_default() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        let path = root.path();
        write_clip_tokenizers(path)?;
        if xl {
            let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
            index["force_zeros_for_empty_prompt"] = json!(true);
            write(path, "model_index.json", index);
        }
        let build = |noise, scale| -> Result<_> {
            let mut options = media_options(noise, 2, 2);
            options.guidance_scale = scale;
            import_diffusers(path, Arc::new(Admission), options)
        };
        let mut dynamic = package(path, build(NoiseInput::Supplied, None)?)?;
        let request = || {
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
        };
        let seeded = || -> Result<_> {
            Ok(request().with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let render = |engine: &mut Engine, req| -> Result<_> {
            let result = engine.run_pipeline_outputs(req)?;
            let image = result.aggregate("image").unwrap();
            assert_eq!(image.shape(), [2, 3, 6, 10]);
            Ok(image.to_vec_f32()?)
        };
        let fixed = |scale| -> Result<_> {
            let dir = tempdir()?;
            let mut engine = package(dir.path(), build(NoiseInput::Philox, scale)?)?;
            let words = PhiloxSeed::new(42)
                .root()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            render(
                &mut engine,
                request().with_input(
                    "stream",
                    Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
                ),
            )
        };
        let positive = fixed(None)?;
        let guided = fixed(Some(3.))?;
        assert_ne!(positive, guided);
        let baseline = render(&mut dynamic, seeded()?)?;
        assert_prompt_batch_parity(&baseline, &positive);
        for scale in [3., 1., 0., -1., 3.] {
            let mut req =
                seeded()?.with_input("guidance_scale", Tensor::from_slice_f32(&[scale], &[])?);
            if scale <= 1. {
                req = req.with_negative_prompt("b");
            }
            let expected = if scale > 1. { &guided } else { &positive };
            assert_prompt_batch_parity(&render(&mut dynamic, req)?, expected);
        }
        assert_eq!(render(&mut dynamic, seeded()?)?, baseline);
    }
    Ok(())
}

#[test]
fn shared_prompts_reach_both_clip_towers_once_per_active_group() -> Result<()> {
    use nxrt_metadata::program::prompts::PromptLayout;
    use nxrt_mobius::models::diffusion::policy::{guidance_rows, optional_negative_rows};
    use nxrt_session::{InferenceSession, Tensor};
    let limits = media_options(NoiseInput::Supplied, 1, 2).graph_limits;
    for present in [None, Some(true), Some(false)] {
        let graph = if present.is_some() {
            optional_negative_rows(limits, true)?
        } else {
            guidance_rows(limits, true, PromptLayout::NegativeFirst)?
        };
        let mut session = InferenceSession::builder()
            .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
            .build()?;
        for (scale, rows, expected, mapping) in [
            (1., 2, vec![1], vec![0, 0, 0]),
            (2., 2, vec![0, 1], vec![0, 0, 0, 1, 1, 1]),
            (1., 6, vec![3, 4, 5], vec![0, 1, 2]),
            (2., 6, vec![0, 1, 2, 3, 4, 5], vec![0, 1, 2, 3, 4, 5]),
        ] {
            let ids = Tensor::from_i64(&[rows, 1], &(0..rows as i64).collect::<Vec<_>>())?;
            let second = Tensor::from_i64(&[rows, 1], &(10..10 + rows as i64).collect::<Vec<_>>())?;
            let (expected, mapping) = match (present, scale > 1., rows) {
                (Some(false), true, 2) => (vec![1], vec![0; 6]),
                (Some(false), true, 6) => (vec![3, 4, 5], vec![0, 1, 2, 0, 1, 2]),
                _ => (expected, mapping),
            };
            let inputs = [
                ("ids", &ids),
                ("ids_2", &second),
                ("scale", &Tensor::from_f32(&[], &[scale])?),
                ("batch", &Tensor::from_i64(&[], &[3])?),
                ("time_ids", &Tensor::from_f32(&[1, 6], &[1.; 6])?),
            ];
            let mut feeds = inputs.to_vec();
            let flag;
            if let Some(present) = present {
                flag = Tensor::from_raw(nxrt_ir::DataType::Bool, vec![], &[u8::from(present)])?;
                feeds.push(("negative_present", &flag));
            }
            let result = session.run(&feeds)?;
            let get = |name: &str| {
                &result[session
                    .outputs()
                    .iter()
                    .position(|o| o.name == name)
                    .unwrap()]
            };
            assert_eq!(get("tokens").to_vec_i64(), expected);
            assert_eq!(
                get("tokens_2").to_vec_i64(),
                expected.iter().map(|i| i + 10).collect::<Vec<_>>()
            );
            assert_eq!(get("attention").shape, [expected.len(), 1]);
            assert_eq!(get("conditioning_rows").to_vec_i64(), mapping);
            assert_eq!(get("geometry").shape, [mapping.len(), 6]);
        }
    }
    Ok(())
}

#[test]
fn token_batches_switch_guidance_without_tokenizer_assets() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        let build = |scale| {
            let mut options = media_options(NoiseInput::Supplied, 1, 2);
            options.max_output_pixels = 180;
            options.guidance_scale = scale;
            tokens(root.path(), options)
        };
        let other = tempdir()?;
        let mut positive = sampler(root.path(), build(None)?)?;
        let mut paired = sampler(other.path(), build(Some(2.))?)?;
        let request = |rows: usize, paired: bool| -> Result<_> {
            let mut tokens = [1, 4, 2].repeat(if paired { rows } else { 0 });
            for i in 0..rows {
                tokens.extend([1, 6 + i as i64, 2]);
            }
            let ids = || Tensor::from_slice_i64(&tokens, &[(tokens.len() / 3) as i64, 3]);
            let mut req = Request::default()
                .with_input("input_ids", ids()?)
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        42u64.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                );
            if xl {
                req = req.with_input("input_ids_2", ids()?);
            }
            Ok(req)
        };
        let render = |engine: &mut Sampler, req, batch| -> Result<_> {
            let result = engine.run(req)?;
            let image = result;
            assert_eq!(image.shape(), [batch, 3, 6, 10]);
            Ok(image.to_vec_f32()?)
        };
        let baseline = render(&mut paired, request(1, true)?, 1)?;
        for b in [2, 3, 1] {
            let expected = render(&mut positive, request(b, false)?, b as i64)?;
            let disabled =
                request(b, true)?.with_input("guidance_scale", Tensor::from_slice_f32(&[1.], &[])?);
            assert_eq!(render(&mut paired, disabled, b as i64)?, expected);
            let guided = render(&mut paired, request(b, true)?, b as i64)?;
            assert_ne!(guided, expected);
        }
        for (engine, pairs) in [(&mut positive, false), (&mut paired, true)] {
            let shared = request(1, pairs)?.with_input("batch", Tensor::from_slice_i64(&[3], &[])?);
            render(engine, shared, 3)?;
            let mismatch =
                request(2, pairs)?.with_input("batch", Tensor::from_slice_i64(&[3], &[])?);
            assert!(engine.run(mismatch).is_err());
        }
        assert!(paired.run(request(3, false)?).is_err());
        assert_eq!(render(&mut paired, request(1, true)?, 1)?, baseline);
    }
    Ok(())
}

#[test]
fn image_batch_reuses_one_engine_across_request_sizes() -> Result<()> {
    for xl in [false, true] {
        let root = snapshot(xl);
        write_clip_tokenizers(root.path())?;
        let build = |noise, batch| {
            let mut options = media_options(noise, batch, 2);
            options.max_output_pixels = 180;
            options.guidance_scale = Some(2.);
            import_diffusers(root.path(), Arc::new(Admission), options)
        };
        let mut engine = package(root.path(), build(NoiseInput::Supplied, 1)?)?;
        let request = || {
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_negative_prompt("b")
        };
        let seeded = || -> Result<_> {
            Ok(request().with_input(
                "seed",
                Tensor::from_raw_bytes(
                    42u64.to_le_bytes().to_vec(),
                    &[],
                    nxrt_model_io::DataType::Uint64,
                )?,
            ))
        };
        let scalar = |b| Tensor::from_slice_i64(&[b], &[]);
        let render = |engine: &mut Engine, req, b| -> Result<_> {
            let result = engine.run_pipeline_outputs(req)?;
            let image = result.aggregate("image").unwrap();
            assert_eq!(image.shape(), [b, 3, 6, 10]);
            Ok(image.to_vec_f32()?)
        };
        let baseline = render(&mut engine, seeded()?, 1)?;
        for b in [3, 2] {
            let actual = render(&mut engine, seeded()?.with_input("batch", scalar(b)?), b)?;
            let explicit = || -> Result<_> {
                let ids = || {
                    let mut tokens = [1, 4, 2].repeat(b as usize);
                    tokens.extend([1, 6, 2].repeat(b as usize));
                    Tensor::from_slice_i64(&tokens, &[2 * b, 3])
                };
                let mut req = PipelineGenerateRequest::new(GenerateRequest::new(
                    GeneratePrompt::TokenIds(vec![]),
                ))
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        42u64.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                )
                .with_input("input_ids", ids()?);
                if xl {
                    req = req.with_input("input_ids_2", ids()?);
                }
                Ok(req)
            };
            assert_prompt_batch_parity(&actual, &render(&mut engine, explicit()?, b)?);
            assert!(
                engine
                    .run_pipeline_outputs(explicit()?.with_input("batch", scalar(1)?))
                    .is_err()
            );
            let dir = tempdir()?;
            let mut reference = package(dir.path(), build(NoiseInput::Philox, b as usize)?)?;
            let words = PhiloxSeed::new(42)
                .root()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let req = request().with_input(
                "stream",
                Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
            );
            assert_prompt_batch_parity(&actual, &render(&mut reference, req, b)?);
        }
        let supplied = || -> Result<_> {
            Ok(request().with_input("noise", Tensor::from_slice_f32(&data(120), &[2, 4, 3, 5])?))
        };
        let inferred = render(&mut engine, supplied()?, 2)?;
        assert_eq!(
            inferred,
            render(&mut engine, supplied()?.with_input("batch", scalar(2)?), 2)?
        );
        assert!(
            engine
                .run_pipeline_outputs(supplied()?.with_input("batch", scalar(1)?))
                .is_err()
        );
        for invalid in [0, -1, 4, i64::MIN, i64::MAX] {
            assert!(
                engine
                    .run_pipeline_outputs(seeded()?.with_input("batch", scalar(invalid)?))
                    .is_err()
            );
        }
        let bad =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input("noise", Tensor::from_slice_f32(&data(120), &[2, 4, 3, 5])?)
                .with_input(
                    "input_ids",
                    Tensor::from_slice_i64(&[1, 6, 2].repeat(3), &[3, 3])?,
                );
        assert!(engine.run_pipeline_outputs(bad).is_err());
        assert_eq!(baseline, render(&mut engine, seeded()?, 1)?);
    }
    Ok(())
}

#[test]
fn flow_rectangles_share_one_denoiser_and_match_static_phases() -> Result<()> {
    let root = flow_snapshot()?;
    let path = root.path();
    let defaults = || {
        let mut defaults = flow_options();
        defaults.latent_height = None;
        defaults.latent_width = None;
        defaults.max_output_pixels = 256 * 256;
        defaults
    };
    let artifact = import_token_pipeline(path, Arc::new(Admission), defaults())?;
    let inputs = &artifact
        .metadata()
        .unwrap()
        .pipeline
        .as_ref()
        .unwrap()
        .workflow
        .inputs;
    for axis in ["default_height", "default_width"] {
        assert_eq!(
            inputs[axis].default,
            Some(nxrt_metadata::LiteralValue::Scalar(
                nxrt_metadata::ScalarValue::Integer(256)
            ))
        );
    }
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({
            "_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,
            "shift":3.0,"use_dynamic_shifting":true,"base_image_seq_len":2,
            "max_image_seq_len":16,"base_shift":0.0,"max_shift":1.15
        }),
    );
    // The tiny test schedule cannot extrapolate to 4096 patches in FP32.
    let rejected = import_token_pipeline(path, Arc::new(Admission), defaults())
        .err()
        .unwrap();
    assert!(format!("{rejected:#}").contains("FP32 flow shift"));
    let build = |noise, h, w| {
        let mut opts = flow_options();
        opts.noise = noise;
        opts.max_output_pixels = 128;
        opts.latent_height = Some(h);
        opts.latent_width = Some(w);
        import_token_pipeline(path, Arc::new(Admission), opts)
    };
    let mut engine = package(path, build(NoiseInput::Supplied, 2, 4)?)?;
    let request = || -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("input_ids", Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?)
                .with_input(
                    "input_ids_2",
                    Tensor::from_slice_i64(&[1, 8, 2, 0], &[1, 4])?,
                ),
        )
    };
    let seeded = || -> Result<_> {
        Ok(request()?.with_input(
            "seed",
            Tensor::from_raw_bytes(
                42u64.to_le_bytes().to_vec(),
                &[],
                nxrt_model_io::DataType::Uint64,
            )?,
        ))
    };
    let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
    let render = |engine: &mut Engine, req, h, w| -> Result<_> {
        let result = engine.run_pipeline_outputs(req)?;
        let image = result.aggregate("image").unwrap();
        assert_eq!(image.shape(), [1, 3, h, w]);
        Ok(image.to_vec_f32()?)
    };
    let baseline = render(&mut engine, seeded()?, 4, 8)?;
    for (h, w) in [(8, 4), (8, 12), (12, 8), (8, 16)] {
        let req = seeded()?
            .with_input("height", scalar(h)?)
            .with_input("width", scalar(w)?);
        let actual = render(&mut engine, req, h, w)?;
        let dir = tempdir()?;
        let mut reference = package(
            dir.path(),
            build(NoiseInput::Philox, h as usize / 2, w as usize / 2)?,
        )?;
        let words = PhiloxSeed::new(42)
            .root()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let req = request()?.with_input(
            "stream",
            Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
        );
        let expected = render(&mut reference, req, h, w)?;
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 2e-5, "{h}x{w} pixel {i}: {a} vs {b}");
        }
    }
    let noise = || Tensor::from_slice_f32(&data(96), &[1, 4, 6, 4]);
    render(&mut engine, request()?.with_input("noise", noise()?), 12, 8)?;
    assert!(
        engine
            .run_pipeline_outputs(
                request()?
                    .with_input("noise", noise()?)
                    .with_input("width", scalar(4)?)
            )
            .is_err()
    );
    for (h, w) in [(6, 8), (8, 6), (16, 16), (4, i64::MAX)] {
        assert!(
            engine
                .run_pipeline_outputs(
                    seeded()?
                        .with_input("height", scalar(h)?)
                        .with_input("width", scalar(w)?)
                )
                .is_err()
        );
    }
    assert_eq!(baseline, render(&mut engine, seeded()?, 4, 8)?);
    Ok(())
}

fn flow_text_snapshot() -> Result<TempDir> {
    let root = flow_snapshot()?;
    let path = root.path();
    write_clip_tokenizers(path)?;
    write(
        path,
        "tokenizer_2/tokenizer_config.json",
        json!({
            "tokenizer_class":"T5Tokenizer","model_max_length":8,"pad_token":"<pad>","eos_token":"</s>"
        }),
    );
    write(
        path,
        "tokenizer_2/tokenizer.json",
        json!({
            "version":"1.0","added_tokens":[],
            "model":{"type":"Unigram","unk_id":2,"byte_fallback":false,
            "vocab":[["<pad>",0.0],["</s>",0.0],["<unk>",0.0],["a",-1.0],["b",-1.0]]},
            "post_processor":{"type":"TemplateProcessing",
                "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":0}}],
                "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}}
        }),
    );
    Ok(root)
}

#[test]
fn flow_batch_shares_one_prompt_and_matches_independent_images() -> Result<()> {
    let root = flow_text_snapshot()?;
    let path = root.path();
    let mut options = flow_options();
    options.max_output_pixels = 96;
    options.batch = 2;
    let mut engine = package(path, import_diffusers(path, Arc::new(Admission), options)?)?;
    let request =
        || PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ababa".into())));
    let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
    let seeded = || -> Result<_> {
        Ok(request().with_input(
            "seed",
            Tensor::from_raw_bytes(
                42u64.to_le_bytes().to_vec(),
                &[],
                nxrt_model_io::DataType::Uint64,
            )?,
        ))
    };
    let render = |engine: &mut Engine, req, batch| -> Result<_> {
        let result = engine.run_pipeline_outputs(req)?;
        let image = result.aggregate("image").unwrap();
        assert_eq!(image.shape(), [batch, 3, 4, 8]);
        Ok(image.to_vec_f32()?)
    };
    let baseline = render(&mut engine, seeded()?, 2)?;
    for (batch, length) in [(3, 2), (1, 8), (2, 4)] {
        let noise = data(32 * batch);
        let explicit = |values: &[f32]| -> Result<_> {
            Ok(request()
                .with_input("t5_tokens", scalar(length)?)
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(values, &[(values.len() / 32) as i64, 4, 2, 4])?,
                ))
        };
        let images = render(&mut engine, explicit(&noise)?, batch as i64)?;
        for (image, row) in images.chunks_exact(96).zip(noise.chunks_exact(32)) {
            let single = render(&mut engine, explicit(row)?, 1)?;
            for (a, b) in image.iter().zip(single) {
                assert!((a - b).abs() < 2e-5, "{a} vs {b}");
            }
        }
        let size = batch as i64;
        let seeded_images = render(
            &mut engine,
            seeded()?.with_input("batch", scalar(size)?),
            size,
        )?;
        // Changing batch size may change the FP32 reduction order.
        for (a, b) in seeded_images[..96].iter().zip(&baseline[..96]) {
            assert!((a - b).abs() < 2e-5, "{a} vs {b}");
        }
        assert!(
            engine
                .run_pipeline_outputs(explicit(&noise)?.with_input("batch", scalar(size % 3 + 1)?))
                .is_err()
        );
    }
    for invalid in [0, -1, 4, i64::MAX] {
        assert!(
            engine
                .run_pipeline_outputs(seeded()?.with_input("batch", scalar(invalid)?))
                .is_err()
        );
    }
    assert_eq!(render(&mut engine, seeded()?, 2)?, baseline);
    Ok(())
}

#[test]
fn flow_text_lengths_match_fixed_tokenizers_and_preserve_eos() -> Result<()> {
    let root = flow_text_snapshot()?;
    let path = root.path();
    let build = |noise, n| {
        let mut options = flow_options();
        options.noise = noise;
        options.t5_tokens = std::num::NonZeroUsize::new(n);
        import_diffusers(path, Arc::new(Admission), options)
    };
    let mut engine = package(path, build(NoiseInput::Supplied, 0)?)?;
    let request =
        || PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ababa".into())));
    let seeded = || -> Result<_> {
        Ok(request().with_input(
            "seed",
            Tensor::from_raw_bytes(
                42u64.to_le_bytes().to_vec(),
                &[],
                nxrt_model_io::DataType::Uint64,
            )?,
        ))
    };
    let render = |engine: &mut Engine, req| -> Result<_> {
        let result = engine.run_pipeline_outputs(req)?;
        Ok(result.aggregate("image").unwrap().to_vec_f32()?)
    };
    let baseline = render(&mut engine, seeded()?)?;
    let sized = |n| -> Result<_> {
        Ok(seeded()?.with_input("t5_tokens", Tensor::from_slice_i64(&[n], &[])?))
    };
    let raw_dir = tempdir()?;
    let mut options = flow_options();
    options.t5_tokens = std::num::NonZeroUsize::new(8);
    let mut raw = package(
        raw_dir.path(),
        import_token_pipeline(path, Arc::new(Admission), options)?,
    )?;
    let clip = nxrt_model_io::Tokenizer::from_file(path.join("bundle/portable/tokenizer.json"))?
        .encode_i64("ababa")?;
    let explicit = |ids: &[i64]| -> Result<_> {
        Ok(seeded()?
            .with_input("input_ids", Tensor::from_slice_i64(&clip, &[1, 3])?)
            .with_input(
                "input_ids_2",
                Tensor::from_slice_i64(ids, &[1, ids.len() as i64])?,
            ))
    };
    assert!(raw.run_pipeline_outputs(explicit(&[0; 9])?).is_err());
    for n in [2, 6, 4, 8] {
        let actual = render(&mut engine, sized(n)?)?;
        let dir = tempdir()?;
        let mut fixed = package(dir.path(), build(NoiseInput::Philox, n as usize)?)?;
        let ids = nxrt_model_io::Tokenizer::from_file(
            dir.path().join("bundle/portable/tokenizer_2.json"),
        )?
        .encode_i64("ababa")?;
        assert_eq!(actual, render(&mut raw, explicit(&ids)?)?);
        let words = PhiloxSeed::new(42)
            .root()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let req = request().with_input(
            "stream",
            Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
        );
        let expected = render(&mut fixed, req)?;
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 2e-5),
            "length {n}"
        );
        if n == 8 {
            assert_eq!(baseline, actual);
        } else {
            assert_ne!(baseline, actual);
        }
    }
    for n in [0, -1, 9, i64::MAX] {
        let before = engine.native_component_run_count().unwrap();
        assert!(engine.run_pipeline_outputs(sized(n)?).is_err());
        // Only the length policy can run. No noise draw or learned tower.
        assert!(engine.native_component_run_count().unwrap() <= before + 1);
    }
    assert_eq!(baseline, render(&mut engine, seeded()?)?);
    Ok(())
}

fn set_pndm(path: &Path) -> Result<()> {
    let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
    index["scheduler"] = json!(["diffusers", "PNDMScheduler"]);
    write(path, "model_index.json", index);
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"PNDMScheduler","num_train_timesteps":1000,"beta_start":0.00085,"beta_end":0.012,"beta_schedule":"scaled_linear","steps_offset":1,"set_alpha_to_one":false,"clip_sample":false,"skip_prk_steps":true}),
    );
    Ok(())
}

// Append each test-only estimate and update to the exported declaration, then reopen it through
// the public loader so every observed register is type checked again.
fn trace_steps(path: &Path) -> Result<()> {
    use nxrt_metadata::program::{Document, Emit, Family, Mode, Operand, Output, Step};
    let file = path.join("bundle/portable/inference_metadata.json");
    let mut doc: Document = serde_json::from_slice(&fs::read(&file)?)?;
    let p = doc.programs.get_mut("supplied").unwrap();
    let body = p
        .body
        .iter_mut()
        .find_map(|step| {
            if let Step::Loop(l) = step {
                Some(&mut l.body)
            } else {
                None
            }
        })
        .unwrap();
    let invoke = |key: &str| {
        body.iter().find_map(|step| match step {
            Step::Invoke(op) if op.component == key => Some(op),
            _ => None,
        })
    };
    let solver = invoke("solver").unwrap();
    let estimate = invoke("history").unwrap_or(solver).inputs["estimate"].clone();
    let next = Operand::Name(solver.outputs["next_state"].clone());
    let noise = &p.inputs["noise"];
    let mut shape = noise.shape.clone();
    shape[0] = nxrt_metadata::program::Dim::Symbol("trajectory_rows".into());
    p.outputs.insert(
        "trajectory".into(),
        Output {
            dtype: noise.dtype,
            shape,
            family: Family::Materialized,
            optional: true,
            protocol: None,
        },
    );
    doc.interfaces
        .get_mut("supplied")
        .unwrap()
        .outputs
        .as_mut()
        .unwrap()
        .insert("trajectory".into(), "trajectory".into());
    for value in [estimate, next] {
        body.push(Step::Emit(Emit {
            output: "trajectory".into(),
            value: Some(value),
            mode: Mode::Append,
            axis: Some(0),
            parameters: None,
        }));
    }
    doc.clone().check(Default::default())?;
    fs::write(file, serde_json::to_vec(&doc)?)?;
    Ok(())
}
