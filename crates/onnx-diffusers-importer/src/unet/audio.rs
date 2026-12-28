//! Ordered attention stacks over two independently masked encoders.
use super::*;
use nxrt_mobius::builder::Input;

pub(super) struct Routes {
    pub widths: [usize; 2],
    pub stages: Vec<Vec<Option<usize>>>,
}
impl Routes {
    pub(super) fn parse(value: Value, down: &[bool], up: &[bool]) -> Result<Self> {
        let dims: Vec<Value> =
            serde_json::from_value(value).context("expected per-stage cross_attention_dim")?;
        ensure!(
            dims.len() == down.len(),
            "expected one attention layout per resolution"
        );
        let mut widths = [0; 2];
        let mut stages = Vec::new();
        for (j, dim) in dims.into_iter().enumerate() {
            let active = down[j] || up[up.len() - 1 - j] || j + 1 == down.len();
            let slots: Vec<Option<usize>> = if dim.is_array() {
                serde_json::from_value(dim)?
            } else {
                vec![serde_json::from_value(dim)?]
            };
            ensure!(
                (1..=4).contains(&slots.len()),
                "expected 1 to 4 attention slots at resolution {j}"
            );
            let mut routes = Vec::new();
            for (slot, d) in slots.into_iter().enumerate() {
                // Null slots keep their position in the flattened weight list.
                let source = usize::from(slot >= 2);
                if let Some(d) = d
                    && active
                {
                    ensure!(
                        (1..=65536).contains(&d) && (widths[source] == 0 || widths[source] == d),
                        "inconsistent encoder {source} width at resolution {j}"
                    );
                    widths[source] = d;
                }
                routes.push(d.map(|_| source));
            }
            stages.push(routes);
        }
        ensure!(
            !widths.contains(&0),
            "AudioLDM2 requires two active encoder streams"
        );
        Ok(Self { widths, stages })
    }
}

/// AudioLDM2 latent spectrogram geometry and sequence lengths.
pub struct AudioUnet {
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub tokens: [usize; 2],
}
impl AudioUnet {
    pub fn import(
        self,
        dir: &Path,
        config: Limits,
        limits: WeightLimits,
        budget: GraphLimits,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<UnetGraph> {
        let source = Component::read(
            dir.into(),
            Role::Denoiser,
            "AudioLDM2UNet2DConditionModel".into(),
            config,
        )?;
        let c = Config::audio(&source.config)?;
        let routes = c.audio.as_ref().context("missing encoder routes")?;
        let Self {
            batch,
            height,
            width,
            tokens,
        } = self;
        check_geometry(&[batch, c.channels, height, width])?;
        for (length, dim) in tokens.into_iter().zip(routes.widths) {
            check_geometry(&[batch, length, dim])?;
        }
        let inspected = source.inspect_weights(Role::Denoiser, None, limits)?;
        let bindings = Bindings::new(&c, &inspected)?;
        let dtype = bindings.dtype;
        let mut g = GraphBuilder::new(budget);
        let sample = g.input(
            "sample",
            dtype,
            vec![batch.into(), c.channels.into(), height.into(), width.into()],
        )?;
        let step = g.input("timestep", dtype, vec![batch.into()])?;
        let mut streams = Vec::new();
        for (i, suffix) in ["", "_1"].into_iter().enumerate() {
            let states = g.input(
                &format!("encoder_hidden_states{suffix}"),
                dtype,
                vec![batch.into(), tokens[i].into(), routes.widths[i].into()],
            )?;
            let mask = g.input(
                &format!("encoder_attention_mask{suffix}"),
                dtype,
                vec![batch.into(), tokens[i].into()],
            )?;
            let mut op = g.ops();
            let discard = op.onnx("Sub", &[Input::F32(1.), (&mask).into()], &[])?;
            let bias = op.onnx("Mul", &[(&discard).into(), Input::F32(-10000.)], &[])?;
            let bias = op.reshape_to(&bias, &[batch as i64, 1, 1, tokens[i] as i64])?;
            streams.push((states, bias));
        }
        let contexts = streams
            .iter()
            .map(|(states, bias)| EncoderContext {
                states,
                bias: Some(bias),
            })
            .collect::<Vec<_>>();
        let ctx = SpatialContext {
            tensors: &bindings.tensors,
            dtype,
        };
        let out = bindings.model()?.forward_with_contexts(
            &mut g.ops(),
            &ctx,
            &sample,
            step,
            &contexts,
            None,
        )?;
        g.output("noise_pred", &out)?;
        bindings.finish(g.finish()?, inspected, admission)
    }
}
