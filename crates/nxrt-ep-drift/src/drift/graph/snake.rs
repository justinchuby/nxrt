//! Collapse a private Snake activation into one dispatch, keeping the sine
//! and its square in registers. Both scale tensors must broadcast identically.
use super::*;

pub(super) static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, alpha, gain) => {
        phase = Mul(x, alpha)
        wave = Sin(phase)
        square = Mul(wave, wave)
        scaled = Mul(square, gain)
        out = Add(x, scaled)
        return out
    }",
    )
});

nxrt_ir::define_operator!(pub(super) Snake,crate::drift::DRIFT_DOMAIN,"Snake",1,
    inputs [x,alpha,gain], optional [], outputs [output], optional [], attributes []);

pub(super) struct Broadcast;
impl nxrt_ep_api::registry::KernelSpec for Broadcast {
    type Op<'g> = Snake;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Snake, graph: &Graph) -> bool {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(graph);
        [op.x, op.alpha, op.gain, op.output].into_iter().all(|v| {
            graph
                .try_value(v)
                .is_some_and(|v| v.dtype() == DataType::Float32)
                && layout
                    .select(v, &[nxrt_ir::LayoutConstraint::Contiguous])
                    .is_some()
        }) && op.broadcast(graph).is_some()
    }
}

impl Snake {
    pub fn recognize(graph: &Graph, matched: &nxrt_ir::pattern::Match<'_>) -> Option<Self> {
        if !no_artifacts_or_overload(graph, matched)
            || !matched.nodes().iter().all(|&id| {
                let n = graph.node(id);
                n.is_default_domain()
                    && n.attributes.is_empty()
                    && graph.effective_opset(n).is_some_and(|v| v >= 7)
                    && n.output_values()
                        .all(|id| graph.value(id).dtype() == DataType::Float32)
            })
        {
            return None;
        }
        let get = |name| capture_value(matched, name).ok();
        let op = Self {
            x: get("x")?,
            alpha: get("alpha")?,
            gain: get("gain")?,
            output: get("out")?,
        };
        nxrt_ep_api::registry::KernelSpec::admits(&Broadcast, &op, graph).then_some(op)
    }
    fn broadcast(&self, graph: &Graph) -> Option<()> {
        let Self {
            x,
            alpha: a,
            gain: b,
            output,
        } = *self;
        let shape = logical_shape(graph, x).ok()?;
        let scale = logical_shape(graph, a).ok()?;
        if shape.len() > 4
            || shape.len() != scale.len()
            || logical_shape(graph, b).ok()? != scale
            || logical_shape(graph, output).ok()? != shape
            || !scale.iter().zip(shape).all(|(&n, m)| n == 1 || n == m)
        {
            return None;
        }
        Some(())
    }
}

pub(super) fn emit(builder: &mut Builder, inputs: [Value; 3], target: Tensor) -> Result<Value> {
    let [input, alpha, gain] = inputs;
    if input.shape() != target.shape()
        || alpha.shape() != gain.shape()
        || !alpha
            .shape()
            .into_iter()
            .zip(input.shape())
            .all(|(s, n)| s == 1 || s == n)
    {
        return Err(invalid(format!(
            "Snake requires matching broadcast layouts, got {:?}, {:?}, {:?} -> {:?}",
            input.shape(),
            alpha.shape(),
            gain.shape(),
            target.shape()
        )));
    }
    let [batch, h, w, c] = alpha.shape();
    let mut shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int linear_x = ucl::GetGlobalId<0>();
  int b = linear_x / args.output.Width();
  int x = linear_x % args.output.Width();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (b >= args.output.Batch() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 src = args.src.Read(x,y,s,b);
  float4 a = args.alpha.Read({xx},{yy},{ss},{bb});
  float4 k = args.gain.Read({xx},{yy},{ss},{bb});
  float4 result = ucl::Init<float4>(0.0f);
  for (int i=0; i<4; ++i) {{
    float value = src[i] * a[{lane}];
"#,
        bb = if batch == 1 { "0" } else { "b" },
        xx = if w == 1 { "0" } else { "x" },
        yy = if h == 1 { "0" } else { "y" },
        ss = if c == 1 { "0" } else { "s" },
        lane = if c == 1 { "0" } else { "i" }
    );
    crate::unary_shader::append_portable_trig(&mut shader, true);
    shader.push_str(&format!(
        r#"
    result[i] = src[i] + (value * value) * k[{lane}];
  }}
  args.output.Write(result,x,y,s,b);
}}
"#,
        lane = if c == 1 { "0" } else { "i" }
    ));
    // SAFETY: each scale axis is singleton or matches the corresponding
    // output axis. The shader selects lane zero for scalar channels.
    let result = unsafe {
        builder.shader(
            &shader,
            &[(c"src", &input), (c"alpha", &alpha), (c"gain", &gain)],
            &[(c"output", target)],
            None,
            None,
        )
    }?;
    Ok(result[0].clone())
}
