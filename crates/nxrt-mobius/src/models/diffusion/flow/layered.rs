//! Fuse text encoder layers per token before caption and joint attention.
use super::*;
use crate::{
    builder::Parameter,
    models::diffusion::{
        TimeFeatures,
        patch::{shifted_scale, table},
        unsqueeze,
    },
    nn::{GatedMlp, Mlp, read_parameter},
};

pub struct GatedBlock {
    pub norms: [RmsNorm; 2],
    pub attention: CaptionAttention,
    pub gate: Linear,
    pub ff: GatedMlp,
}

impl GatedBlock {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        attn: &JointAttention,
        x: Value,
        params: Option<[Value; 6]>,
    ) -> Result<Value> {
        let input = |op: &mut OpBuilder<'_>, x: &Value, i: usize| {
            let norm = self.norms[i].forward(op, x.clone())?;
            match &params {
                Some(p) => shifted_scale(op, &norm, &p[3 * i + 1], &p[3 * i]),
                None => Ok(norm),
            }
        };
        let add = |op: &mut OpBuilder<'_>, x: &Value, y: Value, i: usize| match &params {
            Some(p) => residual(op, x, &p[3 * i + 2], y),
            None => op.add(x, &y),
        };
        let norm = input(op, &x, 0)?;
        let y = attn.forward(op, &self.attention.stream, &norm, None)?;
        let gate = self.gate.forward(op, norm)?;
        let gate = op.unary("Sigmoid", &gate)?;
        let y = op.mul(&y, &gate)?;
        let y = self.attention.output.forward(op, y)?;
        let x = add(op, &x, y, 0)?;
        let norm = input(op, &x, 1)?;
        let y = self.ff.forward(op, norm)?;
        add(op, &x, y, 1)
    }
}

pub struct LayeredCaption {
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub layerwise: Vec<GatedBlock>,
    pub projector: Parameter,
    pub refiners: Vec<GatedBlock>,
    pub norm: RmsNorm,
    pub projection: Mlp,
}

impl LayeredCaption {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        mask: &Value,
        tokens: usize,
    ) -> Result<Value> {
        let d = self.width as i64;
        let mut attn = JointAttention::without_positions(self.heads, self.width / self.heads);
        let mut x = op.reshape_to(&x, &[-1, self.layers as i64, d])?;
        for block in &self.layerwise {
            x = block.forward(op, &attn, x, None)?;
        }
        // [B*T,L,D] -> [B*T,D,1] without materializing a layer-last copy.
        let weights = read_parameter(op, &self.projector, F)?;
        let y = op.onnx(
            "Gemm",
            &[(&x).into(), (&weights).into()],
            &[("transA", Attribute::Int(1)), ("transB", Attribute::Int(1))],
        )?;
        let mut x = op.reshape_to(&y, &[-1, tokens as i64, d])?;
        if !self.refiners.is_empty() {
            let visible = op.cast(mask, DataType::Bool)?;
            attn.mask = Some(unsqueeze(op, &visible, &[1, 2])?);
            for block in &self.refiners {
                x = block.forward(op, &attn, x, None)?;
            }
        }
        let x = self.norm.forward(op, x)?;
        self.projection.forward(op, x)
    }
}

pub struct LayeredFlow {
    pub grid: JointGrid,
    pub base: f64,
    pub text: LayeredCaption,
    pub image: Linear,
    pub features: TimeFeatures,
    pub time: Mlp,
    pub modulation: Linear,
    pub blocks: Vec<(GatedBlock, Parameter)>,
    pub final_table: Parameter,
    pub norm: RmsNorm,
    pub output: Linear,
}
impl LayeredFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let b = grid.batch;
        let n = grid
            .rows
            .checked_mul(grid.columns)
            .ok_or_else(|| invalid("patch count overflow"))?;
        let t = grid.text;
        let d = self.image.output_width();
        if [self.text.layers, self.text.width, self.text.heads].contains(&0)
            || !self.text.width.is_multiple_of(self.text.heads)
            || self.blocks.is_empty()
        {
            return Err(invalid("invalid layered text dimensions or depth"));
        }
        let mut attn =
            grid.positioned_attention(&mut g.ops(), F, self.base, JointPositions::StationaryText)?;
        let image = g.input(
            "hidden_states",
            F,
            vec![b.into(), n.into(), self.image.input_width().into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                t.into(),
                self.text.layers.into(),
                self.text.width.into(),
            ],
        )?;
        let mask = g.input("encoder_attention_mask", F, vec![b.into(), t.into()])?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        attn.mask = Some(caption_visibility(op, &mask, n)?);
        let text = self.text.forward(op, text, &mask, t)?;
        let image = self.image.forward(op, image)?;
        let mut x = op.onnx(
            "Concat",
            &[(&text).into(), (&image).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let t_scaled = op.onnx("Mul", &[(&time).into(), Input::F32(1000.)], &[])?;
        let features = self.features.forward(op, t_scaled)?;
        let time = self.time.forward(op, features)?;
        let activated = Activation::GeluTanh.forward(op, time.clone())?;
        let shared = self.modulation.forward(op, activated)?;
        let shared = op.reshape_to(&shared, &[0, 6, d as i64])?;
        for (block, bias) in &self.blocks {
            let params = table(op, bias, &shared, d, false)?;
            x = block.forward(op, &attn, x, Some(params))?;
        }
        let image = slice(op, &x, t as i64, i64::MAX)?;
        let time = unsqueeze(op, &time, &[1])?;
        let [scale, shift] = table(op, &self.final_table, &time, d, false)?;
        let image = self.norm.forward(op, image)?;
        let image = shifted_scale(op, &image, &shift, &scale)?;
        let y = self.output.forward(op, image)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
