//! Diffusers AutoencoderOobleck synthesis weights.
use super::*;
use nxrt_mobius::models::diffusion::audio::oobleck::{
    Decoder, Filter, LogSnake, Residual, Upsample,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    _class_name: String,
    _diffusers_version: Option<String>,
    _name_or_path: Option<String>,
    #[serde(rename = "encoder_hidden_size")]
    _encoder_hidden_size: Option<usize>,
    downsampling_ratios: Vec<usize>,
    channel_multiples: Vec<usize>,
    decoder_channels: usize,
    decoder_input_channels: usize,
    audio_channels: usize,
    sampling_rate: usize,
}
impl SourceProfile for Config {
    fn skip(&self, name: &str) -> bool {
        name.starts_with("encoder.")
    }
}

pub(crate) struct Synthesis {
    pub component: ComponentGraph,
    pub latent_channels: usize,
    pub ratios: Vec<usize>,
    pub channels: usize,
    pub sample_rate: usize,
}

pub(crate) fn decode(
    dir: &Path,
    config: Limits,
    weights: WeightLimits,
    limits: GraphLimits,
    admission: Arc<dyn ExternalMappingAdmission>,
) -> Result<Synthesis> {
    let source = Component::read(
        dir.into(),
        Role::Autoencoder,
        "AutoencoderOobleck".into(),
        config,
    )?;
    let c: Config =
        serde_json::from_value(source.config.clone()).context("Oobleck decoder config")?;
    let depth = c.downsampling_ratios.len();
    ensure!(
        (1..=16).contains(&depth)
            && depth == c.channel_multiples.len()
            && (1..=64).contains(&c.audio_channels)
            && c.sampling_rate > 0
            && u32::try_from(c.sampling_rate).is_ok()
            && (1..=65536).contains(&c.decoder_input_channels)
            && c.downsampling_ratios.iter().all(|s| (2..=256).contains(s))
            && c.downsampling_ratios
                .iter()
                .try_fold(1i32, |n, &s| n.checked_mul(s as i32))
                .is_some(),
        "invalid Oobleck channels, rate or upsampling ratios"
    );
    let widths = std::iter::once(1)
        .chain(c.channel_multiples.iter().copied())
        .map(|m| {
            m.checked_mul(c.decoder_channels)
                .filter(|w| (1..=65536).contains(w))
                .context("invalid Oobleck block width")
        })
        .collect::<Result<Vec<_>>>()?;
    let inspected = source.inspect_weights(Role::Autoencoder, None, weights)?;
    let b = Bindings::new(&c, &inspected)?;
    let mut blocks = Vec::with_capacity(depth);
    for (i, (&stride, pair)) in c
        .downsampling_ratios
        .iter()
        .zip(widths.windows(2))
        .rev()
        .enumerate()
    {
        let name = format!("decoder.block.{i}");
        let (input, output) = (pair[1], pair[0]);
        let unit = |j| -> Result<_> {
            let n = format!("{name}.res_unit{j}");
            Ok(Residual {
                first: b.log_snake(&format!("{n}.snake1"), output)?,
                dilated: b.filter(&format!("{n}.conv1"), [output, output, 7], Some(output))?,
                second: b.log_snake(&format!("{n}.snake2"), output)?,
                pointwise: b.filter(&format!("{n}.conv2"), [output, output, 1], Some(output))?,
            })
        };
        blocks.push(Upsample {
            activation: b.log_snake(&format!("{name}.snake1"), input)?,
            convolution: b.filter(
                &format!("{name}.conv_t1"),
                [input, output, 2 * stride],
                Some(output),
            )?,
            stride,
            residuals: [unit(1)?, unit(2)?, unit(3)?],
        });
    }
    let model = Decoder {
        input: b.filter(
            "decoder.conv1",
            [widths[depth], c.decoder_input_channels, 7],
            Some(widths[depth]),
        )?,
        blocks,
        activation: b.log_snake("decoder.snake1", widths[0])?,
        output: b.filter("decoder.conv2", [c.audio_channels, widths[0], 7], None)?,
    };
    Ok(Synthesis {
        latent_channels: c.decoder_input_channels,
        ratios: c.downsampling_ratios.clone(),
        component: b.finish(model.build(limits)?, inspected, admission)?,
        channels: c.audio_channels,
        sample_rate: c.sampling_rate,
    })
}

impl Bindings<'_, Config> {
    fn filter(&self, n: &str, shape: [usize; 3], bias: Option<usize>) -> Result<Filter> {
        let (g, v) = if self.tensors.contains_key(&format!("{n}.weight_g")) {
            ("weight_g", "weight_v")
        } else {
            (
                "parametrizations.weight.original0",
                "parametrizations.weight.original1",
            )
        };
        Ok(Filter {
            direction: self.parameter(format!("{n}.{v}"), &shape)?,
            magnitude: self.parameter(format!("{n}.{g}"), &[shape[0], 1, 1])?,
            bias: bias
                .map(|d| self.parameter(format!("{n}.bias"), &[d]))
                .transpose()?,
        })
    }
    fn log_snake(&self, n: &str, d: usize) -> Result<LogSnake> {
        Ok(LogSnake {
            alpha: self.parameter(format!("{n}.alpha"), &[1, d, 1])?,
            beta: self.parameter(format!("{n}.beta"), &[1, d, 1])?,
        })
    }
}
