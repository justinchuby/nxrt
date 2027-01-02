//! Compose a V3 tensor program. Graphs implement the selected policies.
//! Assembly checks the actual port types and resources when artifacts exist.

use serde_json::{Map, Value, json};

use crate::ComfyUiConfigError;
use crate::layout::ComponentLayout;
use crate::plan::{Conditioning, LatentSource, Prediction, Solver, WorkflowPlan};

const LATENT_HEIGHT: &str = "latent_height";
const LATENT_WIDTH: &str = "latent_width";

pub(crate) struct Lowering<'a> {
    plan: &'a WorkflowPlan,
    layout: &'a ComponentLayout,
    inputs: Map<String, Value>,
    components: Map<String, Value>,
    constants: Map<String, Value>,
    setup: Vec<Value>,
    body: Vec<Value>,
    carry: Map<String, Value>,
    tail: Vec<Value>,
    outputs: Map<String, Value>,
}

impl<'a> Lowering<'a> {
    pub(crate) fn new(plan: &'a WorkflowPlan, layout: &'a ComponentLayout) -> Self {
        Self {
            plan,
            layout,
            inputs: Map::new(),
            components: Map::new(),
            constants: Map::new(),
            setup: Vec::new(),
            body: Vec::new(),
            carry: Map::new(),
            tail: Vec::new(),
            outputs: Map::new(),
        }
    }

    pub(crate) fn build(mut self, targets: &[String]) -> Result<Value, ComfyUiConfigError> {
        self.declare_inputs();
        self.declare_schedule();
        self.declare_conditioning();
        let initial = self.declare_initial_latent()?;
        self.declare_state(&initial);
        self.build_loop_body()?;
        self.build_tail();

        for target in targets {
            if !self.components.contains_key(target) {
                return Err(ComfyUiConfigError::InvalidMetadata(format!(
                    "adapter target {target:?} has no graph in the converted program, supply a manifest for this workflow"
                )));
            }
            for step in self
                .setup
                .iter_mut()
                .chain(&mut self.body)
                .chain(&mut self.tail)
            {
                if step["invoke"]["component"] == target.as_str() {
                    for port in ["adapter_segments", "adapter_counts", "adapter_scales"] {
                        step["invoke"]["inputs"][port] = json!(format!("request.{port}"));
                    }
                }
            }
        }
        if let LatentSource::Noise { batch_size, .. } = self.plan.latent {
            for (name, spec) in self
                .inputs
                .iter_mut()
                .chain(self.outputs.iter_mut())
                .chain(self.constants.iter_mut())
            {
                if !matches!(
                    name.as_str(),
                    "request.max_iterations" | "package.false" | "package.loop_0_active"
                ) {
                    spec["shape"][0] = json!(batch_size);
                }
            }
        }
        let mut body = vec![json!({"loop": {
            "setup": self.setup, "body": self.body, "while": "loop_0_active",
            "limit": "request.max_iterations", "carry": self.carry, "index": "loop.iteration",
        }})];
        body.extend(self.tail);
        Ok(json!({
            "schema_version":"v3", "default":"main", "components": self.components,
            "programs":{"main":{"inputs":self.inputs, "constants":self.constants,
                "outputs":self.outputs, "body":body}},
            "interfaces":{"display":{"program":"main","contract":"pkg.nxrt.visual@1",
                "parameters":{"image":{"output":"image","range":"negative_one_to_one"}}}}
        }))
    }

    // ── inputs ──────────────────────────────────────────────────────────────

    fn declare_inputs(&mut self) {
        let plan = self.plan;
        self.request_input("request.input_ids", token_contract(), None);
        self.request_input(
            "request.max_iterations",
            json!({"dtype": "int64", "shape": [1]}),
            Some(json!(plan.iterations())),
        );
        self.request_input(
            "request.seed",
            row_contract("int64"),
            Some(json!(plan.seed)),
        );
        self.literal_input("package.rng_offset", row_contract("int64"), json!(0));
        self.literal_input("package.false", row_contract("bool"), json!(false));
        self.literal_input(
            "package.loop_0_active",
            json!({"dtype": "bool", "shape": [1]}),
            json!(true),
        );

        if plan.uses_guidance() {
            self.request_input("request.negative_input_ids", token_contract(), None);
            let scale = plan
                .guidance
                .as_ref()
                .map_or(1.0, |guidance| guidance.scale);
            self.request_input(
                "request.guidance_scale",
                row_contract("float32"),
                Some(json!(scale)),
            );
        }

        if plan.conditioning == Conditioning::SdxlDual {
            self.request_input("request.input_ids_2", token_contract(), None);
            if plan.uses_guidance() {
                self.request_input("request.negative_input_ids_2", token_contract(), None);
            }
            // SDXL micro-conditioning: (original h, original w, crop top, crop
            // left, target h, target w) per request row.
            self.request_input(
                "request.time_ids",
                json!({
                    "dtype": "float32",
                    "shape": [1, 6],
                }),
                None,
            );
        }

        if plan.is_image_to_image() {
            self.request_input("request.source_image", image_contract(3), None);
        }
        if plan.is_inpainting() {
            // The mask lives in latent space, because it gates the latent the
            // solver produces, not the pixels the VAE later decodes.
            self.request_input("request.mask", latent_mask_contract(), None);
        }
        if !plan.controlnets.is_empty() {
            self.request_input("request.control_hint", image_contract(3), None);
            let strength = plan.controlnets[0].strength;
            self.request_input(
                "request.control_strength",
                row_contract("float32"),
                Some(json!(strength)),
            );
        }
        if plan.start_step > 0 {
            self.literal_input(
                "package.start_step",
                row_contract("int64"),
                json!(plan.start_step),
            );
        }
    }

    fn request_input(&mut self, name: &str, mut spec: Value, default: Option<Value>) {
        if let Some(default) = default {
            spec["default"] = default;
        }
        self.inputs.insert(name.to_owned(), spec);
    }

    fn literal_input(&mut self, name: &str, mut spec: Value, fill: Value) {
        spec["fill"] = fill;
        self.constants.insert(name.to_owned(), spec);
    }

    // ── components and setup ────────────────────────────────────────────────

    fn declare_schedule(&mut self) {
        self.component("diffusion_schedule", self.policy("diffusion_schedule"));
        self.component("diffusion_timesteps", self.policy("diffusion_timesteps"));
        self.component("schedule_lookup", self.layout.policy("schedule_lookup"));
        self.component("model_input", self.layout.policy("model_input"));
        self.component(
            "continue_predicate",
            self.layout.policy("continue_predicate"),
        );
        self.component("latent_row_shape", self.layout.policy("latent_row_shape"));
        self.component("latent_noise", self.layout.policy("latent_noise"));

        self.setup.push(invoke(
            "diffusion_schedule",
            json!({}),
            json!({"schedule": "diffusion.schedule"}),
        ));
        self.setup.push(invoke(
            "diffusion_timesteps",
            json!({}),
            json!({"schedule": "diffusion.timesteps"}),
        ));
        self.setup.push(invoke(
            "latent_row_shape",
            json!({}),
            json!({"shape": "diffusion.latent_row_shape"}),
        ));
        self.setup.push(invoke(
            "latent_noise",
            json!({
                "seed": "request.seed",
                "offset": "package.rng_offset",
                "row_shape": "diffusion.latent_row_shape",
            }),
            json!({"noise": "diffusion.noise", "next_offset": "diffusion.rng_offset"}),
        ));
    }

    fn declare_conditioning(&mut self) {
        let plan = self.plan;
        self.component(
            "text_encoder",
            self.layout.artifact(&self.layout.text_encoder),
        );
        self.setup.push(invoke(
            "text_encoder",
            json!({"input_ids": "request.input_ids"}),
            conditioning_outputs(plan, "conditional"),
        ));
        if plan.uses_guidance() {
            self.setup.push(invoke(
                "text_encoder",
                json!({"input_ids": "request.negative_input_ids"}),
                conditioning_outputs(plan, "unconditional"),
            ));
        }
        if plan.conditioning == Conditioning::SdxlDual {
            self.component(
                "text_encoder_2",
                self.layout.artifact(&self.layout.text_encoder_2),
            );
            self.setup.push(invoke(
                "text_encoder_2",
                json!({"input_ids": "request.input_ids_2"}),
                json!({
                    "encoder_hidden_states": "conditioning.conditional_2",
                    "pooled_embeds": "conditioning.conditional_pooled_2",
                }),
            ));
            if plan.uses_guidance() {
                self.setup.push(invoke(
                    "text_encoder_2",
                    json!({"input_ids": "request.negative_input_ids_2"}),
                    json!({
                        "encoder_hidden_states": "conditioning.unconditional_2",
                        "pooled_embeds": "conditioning.unconditional_pooled_2",
                    }),
                ));
            }
        }
    }

    fn declare_initial_latent(&mut self) -> Result<String, ComfyUiConfigError> {
        let plan = self.plan;
        match &plan.latent {
            LatentSource::Noise { .. } => {
                if !plan.add_initial_noise {
                    return Err(ComfyUiConfigError::AmbiguousTopology {
                        detail: "the sampler disables noise but starts from an empty latent, so \
                                 it would denoise an all-zero tensor"
                            .to_owned(),
                        remedy: "enable 'add_noise', or start the sampler from a VAE-encoded \
                                 latent to continue an existing trajectory"
                            .to_owned(),
                    });
                }
                Ok("diffusion.noise".to_owned())
            }
            LatentSource::Image { .. } | LatentSource::Inpaint { .. } => {
                self.component(
                    "vae_encoder",
                    self.layout.artifact(&self.layout.vae_encoder),
                );
                self.setup.push(invoke(
                    "vae_encoder",
                    json!({"image": "request.source_image"}),
                    json!({"latent": "diffusion.encoded"}),
                ));
                if !plan.add_initial_noise {
                    return Ok("diffusion.encoded".to_owned());
                }
                self.component("add_noise", self.layout.policy("add_noise"));
                let start = if plan.start_step > 0 {
                    "package.start_step"
                } else {
                    "package.rng_offset"
                };
                self.setup.push(invoke(
                    "add_noise",
                    json!({
                        "sample": "diffusion.encoded",
                        "noise": "diffusion.noise",
                        "step": start,
                        "schedule": "diffusion.schedule",
                    }),
                    json!({"noisy": "diffusion.initial_latent"}),
                ));
                Ok("diffusion.initial_latent".to_owned())
            }
        }
    }

    fn declare_state(&mut self, initial: &str) {
        let plan = self.plan;
        self.carry.insert(
            "latent_state".into(),
            json!({"initial":initial,
            "next": if plan.is_inpainting() {"latent.blended"} else {"latent.body"}}),
        );
        self.carry.insert(
            "loop_0_active".into(),
            json!({"initial":"package.loop_0_active","next":"loop.continue"}),
        );
        if plan.solver.needs_history() {
            self.component(
                "history_initializer",
                self.layout.policy("history_initializer"),
            );
            self.setup.push(invoke(
                "history_initializer",
                json!({"reference": initial}),
                json!({"zeros": "diffusion.initial_history"}),
            ));
            self.carry.insert(
                "history".into(),
                json!({"initial":"diffusion.initial_history","next":"history.body"}),
            );
        }
        if plan.solver.needs_step_noise() {
            self.carry.insert(
                "rng_offset".into(),
                json!({"initial":"diffusion.rng_offset","next":"diffusion.next_rng_offset"}),
            );
        }
        self.setup.push(invoke(
            "continue_predicate",
            json!({"done": "package.false"}),
            json!({"continue": "setup.continue"}),
        ));
    }

    // ── loop body ───────────────────────────────────────────────────────────

    fn build_loop_body(&mut self) -> Result<(), ComfyUiConfigError> {
        let plan = self.plan;
        let step_value = if plan.start_step > 0 {
            self.component("step_offset", self.layout.policy("step_offset"));
            self.body.push(invoke(
                "step_offset",
                json!({"iteration": "loop.iteration", "offset": "package.start_step"}),
                json!({"step": "diffusion.step"}),
            ));
            "diffusion.step"
        } else {
            "loop.iteration"
        };

        self.body.push(invoke(
            "schedule_lookup",
            json!({"schedule": "diffusion.timesteps", "step": step_value}),
            json!({"timestep": "diffusion.timestep"}),
        ));
        self.body.push(invoke(
            "model_input",
            json!({
                "sample": "latent_state",
                "step": step_value,
                "schedule": "diffusion.schedule",
            }),
            json!({"model_input": "diffusion.model_input"}),
        ));

        self.declare_controlnet()?;
        self.declare_denoiser();
        self.declare_solver(step_value);
        self.declare_mask_blend(step_value);

        self.body.push(invoke(
            "continue_predicate",
            json!({"done": "package.false"}),
            json!({"continue": "loop.continue"}),
        ));
        Ok(())
    }

    fn declare_controlnet(&mut self) -> Result<(), ComfyUiConfigError> {
        let plan = self.plan;
        let Some(controlnet) = plan.controlnets.first() else {
            return Ok(());
        };
        if plan.controlnets.len() > 1 {
            return Err(ComfyUiConfigError::UnsupportedFeature {
                feature: format!("{} chained ControlNets", plan.controlnets.len()),
                detail: "each ControlNet contributes its own residual tensor, and the canonical \
                         denoiser ABI accepts exactly one `control` input. Combining residuals \
                         needs a residual-merge contract that this metadata schema does not \
                         define, so importing the chain would silently drop every ControlNet \
                         after the first"
                    .to_owned(),
                remedy: "import a workflow with a single ControlNetApply, or extend the \
                         canonical component vocabulary with a residual-merge contract first"
                    .to_owned(),
            });
        }
        if controlnet.start_percent > f64::EPSILON
            || (controlnet.end_percent - 1.0).abs() > f64::EPSILON
        {
            return Err(ComfyUiConfigError::UnsupportedFeature {
                feature: "a step-windowed ControlNet".to_owned(),
                detail: format!(
                    "the ControlNet applies only between {:.3} and {:.3} of the schedule, which \
                     makes the denoiser's inputs differ between steps",
                    controlnet.start_percent, controlnet.end_percent
                ),
                remedy: "set start_percent to 0 and end_percent to 1; a step window needs a \
                         branch on the loop induction value, which this importer will not \
                         fabricate from an approximate percentage"
                    .to_owned(),
            });
        }

        self.component("controlnet", self.layout.artifact(&self.layout.controlnet));
        self.body.push(invoke(
            "controlnet",
            json!({
                "sample": "diffusion.model_input",
                "timestep": "diffusion.timestep",
                "encoder_hidden_states": "conditioning.conditional",
                "hint": "request.control_hint",
                "conditioning_scale": "request.control_strength",
            }),
            json!({"control": "controlnet.conditional"}),
        ));
        if controlnet.applies_to_negative && plan.uses_guidance() {
            self.body.push(invoke(
                "controlnet",
                json!({
                    "sample": "diffusion.model_input",
                    "timestep": "diffusion.timestep",
                    "encoder_hidden_states": "conditioning.unconditional",
                    "hint": "request.control_hint",
                    "conditioning_scale": "request.control_strength",
                }),
                json!({"control": "controlnet.unconditional"}),
            ));
        }
        Ok(())
    }

    fn declare_denoiser(&mut self) {
        let plan = self.plan;
        self.component("denoiser", self.layout.artifact(&self.layout.denoiser));

        let branch = |plan: &WorkflowPlan, kind: &str, out: &str| -> Value {
            let mut inputs = Map::new();
            inputs.insert("sample".to_owned(), json!("diffusion.model_input"));
            inputs.insert("timestep".to_owned(), json!("diffusion.timestep"));
            inputs.insert(
                "encoder_hidden_states".to_owned(),
                json!(format!("conditioning.{kind}")),
            );
            if plan.conditioning == Conditioning::SdxlDual {
                inputs.insert(
                    "text_embeds".to_owned(),
                    json!(format!("conditioning.{kind}_pooled_2")),
                );
                inputs.insert("time_ids".to_owned(), json!("request.time_ids"));
            }
            if let Some(controlnet) = plan.controlnets.first() {
                // A basic ControlNetApply patches only the branch it sits on,
                // so the unconditional pass reuses the conditional residual
                // only when the workflow explicitly applied it to both.
                let residual = if kind == "unconditional" && !controlnet.applies_to_negative {
                    "controlnet.conditional".to_owned()
                } else {
                    format!("controlnet.{kind}")
                };
                inputs.insert("control".to_owned(), json!(residual));
            }
            invoke(
                "denoiser",
                Value::Object(inputs),
                json!({ "noise_pred": out }),
            )
        };

        if plan.uses_guidance() {
            let unconditional = branch(plan, "unconditional", "denoiser.unconditional");
            let conditional = branch(plan, "conditional", "denoiser.conditional");
            self.body.push(unconditional);
            self.body.push(conditional);
            self.component("guidance_combine", self.layout.policy("guidance_combine"));
            self.body.push(invoke(
                "guidance_combine",
                json!({
                    "unconditional": "denoiser.unconditional",
                    "conditional": "denoiser.conditional",
                    "scale": "request.guidance_scale",
                }),
                json!({"estimate": "denoiser.estimate"}),
            ));
        } else {
            let conditional = branch(plan, "conditional", "denoiser.estimate");
            self.body.push(conditional);
        }
    }

    fn declare_solver(&mut self, step_value: &str) {
        let plan = self.plan;
        let mut call = Map::new();
        call.insert("sample".to_owned(), json!("latent_state"));
        call.insert("estimate".to_owned(), json!("denoiser.estimate"));
        call.insert("step".to_owned(), json!(step_value));
        call.insert("schedule".to_owned(), json!("diffusion.schedule"));
        let mut results = Map::new();
        results.insert("next_state".to_owned(), json!("latent.body"));

        if plan.solver.needs_history() {
            call.insert("history".to_owned(), json!("history"));
            results.insert("next_history".to_owned(), json!("history.body"));
        }
        if plan.solver.needs_step_noise() {
            call.insert("noise".to_owned(), json!("diffusion.step_noise"));
            self.body.push(invoke(
                "latent_noise",
                json!({
                    "seed": "request.seed",
                    "offset": "rng_offset",
                    "row_shape": "diffusion.latent_row_shape",
                }),
                json!({"noise": "diffusion.step_noise", "next_offset": "diffusion.next_rng_offset"}),
            ));
        }

        self.component("solver_step", self.policy("solver_step"));
        self.body.push(invoke(
            "solver_step",
            Value::Object(call),
            Value::Object(results),
        ));
    }

    fn declare_mask_blend(&mut self, step_value: &str) {
        if !self.plan.is_inpainting() {
            return;
        }
        self.component("masked_blend", self.layout.policy("masked_blend"));
        self.body.push(invoke(
            "masked_blend",
            json!({
                "current": "latent.body",
                "reference": "diffusion.encoded",
                "noise": "diffusion.noise",
                "mask": "request.mask",
                "step": step_value,
                "schedule": "diffusion.schedule",
            }),
            json!({"blended": "latent.blended"}),
        ));
    }

    fn build_tail(&mut self) {
        self.component(
            "vae_decoder",
            self.layout.artifact(&self.layout.vae_decoder),
        );
        self.tail.push(invoke(
            "vae_decoder",
            json!({"latent": "latent_state"}),
            json!({"image": "vae.image"}),
        ));
        for (output, value, spec) in [
            ("image", "vae.image", image_contract(3)),
            ("latent", "latent_state", latent_contract()),
        ] {
            self.tail
                .push(json!({"emit":{"value":value, "output":output}}));
            self.outputs.insert(output.into(), spec);
        }
    }

    // A graph implements one concrete schedule. Distinguish even schedules
    // with identical port signatures in the artifact references.
    fn policy(&self, name: &str) -> String {
        let p = self.plan;
        self.layout.policy(&format!(
            "{}-{}-{}-{}/{name}",
            p.solver.as_str(),
            p.spacing.as_str(),
            p.prediction.as_str(),
            p.steps
        ))
    }

    fn component(&mut self, name: &str, artifact: String) {
        self.components
            .insert(name.into(), json!({"graph":artifact}));
    }

    pub(crate) fn declare_adapter_selection(&mut self, max_adapters: usize) {
        self.request_input(
            "request.adapter_segments",
            json!({
                "dtype": "int64",
                "shape": [1, max_adapters],
            }),
            None,
        );
        self.request_input("request.adapter_counts", row_contract("int64"), None);
        self.request_input(
            "request.adapter_scales",
            json!({
                "dtype": "float32",
                "shape": [1, max_adapters],
            }),
            None,
        );
    }
}

fn conditioning_outputs(plan: &WorkflowPlan, kind: &str) -> Value {
    if plan.conditioning == Conditioning::SdxlDual {
        json!({
            "encoder_hidden_states": format!("conditioning.{kind}"),
            "pooled_embeds": format!("conditioning.{kind}_pooled"),
        })
    } else {
        json!({"encoder_hidden_states": format!("conditioning.{kind}")})
    }
}

fn invoke(component: &str, inputs: Value, outputs: Value) -> Value {
    json!({
        "invoke": {
        "component": component,
        "inputs": inputs,
        "outputs": outputs,}
    })
}

fn row_contract(dtype: &str) -> Value {
    json!({
        "dtype": dtype,
        "shape": [1],
    })
}

fn token_contract() -> Value {
    json!({
        "dtype": "int64",
        "shape": [1, "prompt_sequence"],
    })
}

fn latent_contract() -> Value {
    json!({
        "dtype": "float32",
        "shape": [1, "channels", LATENT_HEIGHT, LATENT_WIDTH],
    })
}

fn latent_mask_contract() -> Value {
    json!({
        "dtype": "float32",
        "shape": [1, 1, LATENT_HEIGHT, LATENT_WIDTH],
    })
}

fn image_contract(channels: i64) -> Value {
    json!({
        "dtype": "float32",
        "shape": [1, channels, "height", "width"],
    })
}

pub(crate) fn supported_prediction(
    prediction: Prediction,
    solver: Solver,
) -> Result<(), ComfyUiConfigError> {
    if prediction == Prediction::FlowVelocity && solver == Solver::Ddim {
        return Err(ComfyUiConfigError::UnsupportedFeature {
            feature: "DDIM over a flow-matching model".to_owned(),
            detail: "DDIM inverts a variance-preserving noise schedule, which a flow-matching \
                     velocity field does not define"
                .to_owned(),
            remedy: "select the euler sampler, which is the flow-matching solver ComfyUI itself \
                     uses for SD3/Flux-family models"
                .to_owned(),
        });
    }
    Ok(())
}
