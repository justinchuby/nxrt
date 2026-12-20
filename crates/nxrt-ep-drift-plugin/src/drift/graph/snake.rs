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

pub(super) struct Snake {
    pub output: ValueId,
    pub inputs: [ValueId; 3],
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
        let inputs = [get("x")?, get("alpha")?, get("gain")?];
        if !inputs
            .iter()
            .all(|&id| graph.value(id).dtype() == DataType::Float32)
        {
            return None;
        }
        let output = get("out")?;
        let [x, a, b] = inputs;
        let shape = logical_shape(graph, x).ok()?;
        let scale = logical_shape(graph, a).ok()?;
        // The linked shader path does not reliably preserve batch strides
        // across a following convolution. Keep batched layouts decomposed.
        if matches!(shape.as_slice(), [batch,_,_,_] if *batch != 1)
            || shape.len() > 4
            || shape.len() != scale.len()
            || logical_shape(graph, b).ok()? != scale
            || logical_shape(graph, output).ok()? != shape
            || !scale.iter().zip(shape).all(|(&n, m)| n == 1 || n == m)
        {
            return None;
        }
        Some(Self { inputs, output })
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
    let [_, h, w, c] = alpha.shape();
    let mut shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  float4 src = args.src.Read(x,y,s,0);
  float4 a = args.alpha.Read({xx},{yy},{ss},0);
  float4 k = args.gain.Read({xx},{yy},{ss},0);
  float4 result = ucl::Init<float4>(0.0f);
  for (int i=0; i<4; ++i) {{
    float value = src[i] * a[{lane}];
"#,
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
  args.output.Write(result,x,y,s,0);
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
