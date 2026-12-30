//! An image embedding is invariant across control predictions. The two
//! graphs bind disjoint roles from a single admitted checkpoint.
use super::*;
use nxrt_ir::Dim;
use nxrt_mobius::builder::Input;

pub(crate) struct ControlGraphs {
    pub image: Graph,
    pub control: ComponentGraph,
    pub unet: ComponentGraph,
    pub residuals: Vec<String>,
    pub rows: Graph,
}

struct Skip {
    name: String,
    level: usize,
    channels: usize,
}

fn layout(c: &Config) -> Vec<Skip> {
    let mut skips = Vec::new();
    for (i, &channels) in c.widths.iter().enumerate() {
        let entry = c.widths[i.saturating_sub(1)];
        for width in std::iter::once(entry).chain(std::iter::repeat_n(channels, c.layers)) {
            skips.push(Skip {
                name: format!("control_{}", skips.len()),
                level: i,
                channels: width,
            });
        }
    }
    skips.push(Skip {
        name: "control_middle".into(),
        level: c.widths.len() - 1,
        channels: *c.widths.last().unwrap(),
    });
    skips
}

pub(super) fn ports(
    g: &mut GraphBuilder,
    c: &Config,
    dtype: DataType,
    b: Dim,
    h: Dim,
    w: Dim,
) -> Result<Vec<nxrt_mobius::builder::Value>> {
    layout(c)
        .into_iter()
        .map(|s| {
            let (h, w) = if s.level == 0 {
                (h, w)
            } else {
                (
                    g.symbol(&format!("height_{}", s.level))?,
                    g.symbol(&format!("width_{}", s.level))?,
                )
            };
            Ok(g.input(&s.name, dtype, vec![b, s.channels.into(), h, w])?)
        })
        .collect()
}

fn embedding_widths(base: &Value, control: &Value, factor: usize) -> Result<Vec<usize>> {
    for key in [
        "in_channels",
        "block_out_channels",
        "attention_head_dim",
        "down_block_types",
        "cross_attention_dim",
        "layers_per_block",
        "norm_num_groups",
        "norm_eps",
    ] {
        ensure!(
            control[key] == base[key],
            "ControlNet {key} differs from its base UNet"
        );
    }
    for (key, default) in [
        ("act_fn", serde_json::json!("silu")),
        ("conditioning_channels", serde_json::json!(3)),
        (
            "controlnet_conditioning_channel_order",
            serde_json::json!("rgb"),
        ),
        ("global_pool_conditions", serde_json::json!(false)),
        ("use_linear_projection", serde_json::json!(false)),
        ("transformer_layers_per_block", serde_json::json!(1)),
        ("only_cross_attention", serde_json::json!(false)),
        ("upcast_attention", serde_json::json!(false)),
        ("downsample_padding", serde_json::json!(1)),
        ("flip_sin_to_cos", serde_json::json!(true)),
        ("freq_shift", serde_json::json!(0)),
        ("resnet_time_scale_shift", serde_json::json!("default")),
        (
            "mid_block_type",
            serde_json::json!("UNetMidBlock2DCrossAttn"),
        ),
    ] {
        ensure!(
            control.get(key).unwrap_or(&default) == &default
                && base.get(key).unwrap_or(&default) == &default,
            "unsupported SD ControlNet setting {key}"
        );
    }
    ensure!(
        control["addition_embed_type"].is_null()
            && control["class_embed_type"].is_null()
            && control["num_class_embeds"].is_null()
            && control
                .get("mid_block_scale_factor")
                .is_none_or(|v| v.as_f64() == Some(1.)),
        "expected a text-conditioned SD ControlNet without extra embeddings"
    );
    let widths: Vec<usize> =
        serde_json::from_value(control["conditioning_embedding_out_channels"].clone())?;
    ensure!(
        factor.is_power_of_two()
            && widths.len() == factor.ilog2() as usize + 1
            && !widths.contains(&0),
        "ControlNet image encoder must downsample by the VAE factor {factor}"
    );
    Ok(widths)
}

impl Inventory {
    pub(crate) fn control_graphs(
        &self,
        dir: &Path,
        factor: usize,
        o: &TokenPipelineOptions,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<ControlGraphs> {
        let config = Config::parse(self)?;
        let c = Component::read(
            dir.to_owned(),
            Role::Denoiser,
            "ControlNetModel".into(),
            o.config_limits,
        )?;
        let widths = embedding_widths(&self.components[&Role::Denoiser].config, &c.config, factor)?;
        let weights = c.inspect_weights(Role::Denoiser, None, o.weight_limits)?;
        let b = Bindings::new(&config, &weights)?;
        let unet_weights = self.inspect_weights(Role::Denoiser, None, o.weight_limits)?;
        let base = Bindings::new(&config, &unet_weights)?;
        ensure!(
            base.dtype == b.dtype,
            "choose matching ControlNet and UNet checkpoint precision"
        );
        let limits = o.graph_limits;
        let image = b.control_image(limits, &widths)?;
        let skips = layout(&config);
        let prediction = b.control_prediction(limits, &skips)?;
        let unet = base.prediction_graph(limits, DataType::Float32, true)?;
        let rows = condition_rows(limits, b.dtype, config.widths[0])?;
        Ok(ControlGraphs {
            control: b.finish_with_auxiliary(
                prediction,
                Some(&image),
                weights,
                admission.clone(),
            )?,
            image,
            unet: base.finish(unet, unet_weights, admission)?,
            residuals: skips.into_iter().map(|s| s.name).collect(),
            rows,
        })
    }
}

// Duplicate feature rows in negative-first CFG order once per request.
fn condition_rows(limits: GraphLimits, dtype: DataType, channels: usize) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = vec![
        g.symbol("batch")?,
        channels.into(),
        g.symbol("height")?,
        g.symbol("width")?,
    ];
    let x = g.input("features", dtype, dims)?;
    let cfg = g.input("enabled", DataType::Bool, vec![])?;
    let mut op = g.ops();
    let reps = op.onnx(
        "Where",
        &[
            (&cfg).into(),
            Input::Ints(&[2, 1, 1, 1]),
            Input::Ints(&[1, 1, 1, 1]),
        ],
        &[],
    )?;
    let y = op.onnx("Tile", &[(&x).into(), (&reps).into()], &[])?;
    g.output("condition", &y)?;
    Ok(g.finish()?)
}

impl Bindings<'_, Config> {
    fn control_image(&self, limits: GraphLimits, widths: &[usize]) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let dims = vec![
            g.symbol("batch")?,
            3.into(),
            g.symbol("height")?,
            g.symbol("width")?,
        ];
        let image = g.input("image", DataType::Float32, dims)?;
        let x = port_cast(&mut g.ops(), image, DataType::Float32, self.dtype)?;
        let mut layers =
            vec![self.conv("controlnet_cond_embedding.conv_in", 3, widths[0], 3, 1)?];
        for (i, pair) in widths.windows(2).enumerate() {
            let name = |n| format!("controlnet_cond_embedding.blocks.{n}");
            layers.push(self.conv(&name(2 * i), pair[0], pair[0], 3, 1)?);
            layers.push(self.conv(&name(2 * i + 1), pair[0], pair[1], 3, 2)?);
        }
        let output = self.conv(
            "controlnet_cond_embedding.conv_out",
            *widths.last().unwrap(),
            self.config.widths[0],
            3,
            1,
        )?;
        let ctx = SpatialContext {
            tensors: &self.tensors,
            dtype: self.dtype,
        };
        let features = ControlEmbedding { layers, output }.forward(&mut g.ops(), &ctx, &x)?;
        g.output("features", &features)?;
        Ok(g.finish()?)
    }

    fn control_prediction(&self, limits: GraphLimits, skips: &[Skip]) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let c = self.config;
        let (b, h, w, seq) = (
            g.symbol("batch")?,
            g.symbol("height")?,
            g.symbol("width")?,
            g.symbol("sequence")?,
        );
        let f = DataType::Float32;
        let x = g.input("sample", f, vec![b, c.channels.into(), h, w])?;
        let step = g.input("timestep", f, vec![b])?;
        let text = g.input(
            "encoder_hidden_states",
            f,
            vec![
                b,
                seq,
                c.cross.context("missing ControlNet context")?.into(),
            ],
        )?;
        let condition = g.input("condition", self.dtype, vec![b, c.widths[0].into(), h, w])?;
        let scale = g.input("scale", f, vec![])?;
        let x = port_cast(&mut g.ops(), x, f, self.dtype)?;
        let text = port_cast(&mut g.ops(), text, f, self.dtype)?;
        let scale = port_cast(&mut g.ops(), scale, f, self.dtype)?;
        let projections = skips
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let name = if i + 1 == skips.len() {
                    "controlnet_mid_block".to_owned()
                } else {
                    format!("controlnet_down_blocks.{i}")
                };
                self.conv(&name, s.channels, s.channels, 1, 1)
            })
            .collect::<Result<Vec<_>>>()?;
        let model = ControlNet {
            encoder: self.encoder()?,
            projections,
        };
        let ctx = SpatialContext {
            tensors: &self.tensors,
            dtype: self.dtype,
        };
        let values = model.forward(&mut g.ops(), &ctx, &x, step, &text, &condition)?;
        for (s, v) in skips.iter().zip(values) {
            let scaled = g.ops().mul(&v, &scale)?;
            g.output(&s.name, &scaled)?;
        }
        Ok(g.finish()?)
    }
}
