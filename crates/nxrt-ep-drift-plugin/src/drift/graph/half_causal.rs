//! Depthwise causal convolution and raw history in flat packed storage.
use super::*;
use crate::{causal_conv, region::word_cast_shader as cast};

pub(super) fn matches(g: &Graph, n: &Node) -> bool {
    n.is_default_domain()
        && causal_conv::matches(n, g.effective_opset(n).unwrap_or(0))
        && n.input_values()
            .next()
            .is_some_and(|x| matches!(g.value(x).dtype(), DataType::Float16 | DataType::BFloat16))
}

pub(super) fn admits(g: &Graph, n: &Node) -> bool {
    // Keep a standalone symbolic chunk eligible for the host carry-only
    // path when no samples arrive. Fused graphs specialize concrete lengths.
    if g.nodes().len() == 1
        && n.input_values()
            .next()
            .is_some_and(|id| g.value(id).shape().iter().any(|d| d.as_static().is_none()))
    {
        return false;
    }
    cfg!(target_endian = "little")
        && causal_conv::admits_standard(n, g)
        && n.input_values()
            .chain(n.output_values())
            .all(|id| g.value(id).shape().iter().all(|d| d.as_static() != Some(0)))
}

pub(super) fn emit(
    g: &Graph,
    n: &Node,
    spec: &causal_conv::Spec,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
) -> Result<()> {
    let fail = || {
        unsupported(
            n,
            "expected matching packed FP16 or BF16 input, depthwise weights and positive state extents",
        )
    };
    let ([Some(x), Some(w), ..], [Some(y), Some(state)]) = (n.inputs(), n.outputs()) else {
        return Err(fail());
    };
    if !admits(g, n) {
        return Err(fail());
    }
    let opt_shape = |i| {
        n.inputs()
            .get(i)
            .copied()
            .flatten()
            .map(|id| logical_shape(g, id))
            .transpose()
    };
    let bias = opt_shape(2)?;
    let past = opt_shape(3)?;
    let shape = logical_shape(g, *x)?;
    let dims = spec
        .geometry(
            &shape,
            &logical_shape(g, *w)?,
            bias.as_deref(),
            past.as_deref(),
        )
        .map_err(|e| unsupported(n, e))?;
    let [batch, channels, length, _, history, _] = dims;
    if logical_shape(g, *y)? != shape || logical_shape(g, *state)? != [batch, channels, history] {
        return Err(fail());
    }
    let mut bound = Vec::new();
    for (name, id) in [c"x", c"w", c"bias", c"past"].into_iter().zip(n.inputs()) {
        if let Some(id) = id {
            let value = bind_value(g, builder, values, *id)?;
            if value.shape() != tensor(g, *id)?.shape() {
                return Err(fail());
            }
            bound.push((name, value));
        }
    }
    let inputs = bound.iter().map(|(name, v)| (*name, v)).collect::<Vec<_>>();
    let outputs = [(c"dst", tensor(g, *y)?), (c"present", tensor(g, *state)?)];
    let grid =
        crate::region::builder::word_grid((batch * channels * length.max(history)).div_ceil(2));
    let source = source(
        dims,
        g.value(*x).dtype(),
        bias.is_some(),
        past.is_some(),
        spec.silu,
        grid,
    );
    // SAFETY: geometry bounds each row, tap and history offset in signed indexing.
    // One thread owns both packed slices, zeroing unused tail lanes.
    let results = unsafe {
        builder.shader(
            &source,
            &inputs,
            &outputs,
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    values.insert(*y, results[0].clone());
    values.insert(*state, results[1].clone());
    Ok(())
}

fn source(
    [batch, channels, length, taps, history, dilation]: [usize; 6],
    dtype: DataType,
    bias: bool,
    past: bool,
    silu: bool,
    [gx, gy, _]: [i32; 3],
) -> String {
    let (unpack, pack) = if dtype == DataType::Float16 {
        (cast::UNPACK_F16, cast::PACK_F16)
    } else {
        (cast::UNPACK_BF16, cast::PACK_BF16)
    };
    let raw = cast::half_bits;
    let current = raw("x", "row * length + (pos - history)");
    let previous = if past {
        raw("past", "row * history + pos")
    } else {
        "0u".into()
    };
    let sample = format!("pos >= history ? ({current}) : ({previous})");
    let load = |target: &str, bits: &str| {
        format!(
            "{{ uint bits = {bits}; {unpack} {target} = ucl::Reinterpret<uint, float>(widened); }}"
        )
    };
    let init = if bias {
        load("total", &raw("bias", "channel"))
    } else {
        String::new()
    };
    let weight = load("coeff", &raw("w", "channel * taps + tap"));
    let input = load("value", &sample);
    let convert = cast::PACK_VALUE.replace("args.src.Read(0, 0, index / 4)[index % 4]", "total");
    // Standard ONNX applies SiLU after rounding the convolution to its declared type.
    let activate = if silu {
        format!(
            "{{ {convert} {pack} {} total /= 1.0f + exp(-total); }}",
            load("total", "narrowed")
        )
    } else {
        String::new()
    };
    let count = batch * channels * length;
    let states = batch * channels * history;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int x_id = ucl::GetGlobalId<0>();
  int y_id = ucl::GetGlobalId<1>();
  if (x_id >= {gx} || y_id >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y_id) * {gx} + x_id;
  if (slice >= args.dst.Slices() && slice >= args.present.Slices()) return;
  const int length = {length};
  const int history = {history};
  const int taps = {taps};
  int4 out_data = ucl::Init<int4>(0);
  int4 saved = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {{
    uint data_pair = 0u;
    uint state_pair = 0u;
    for (int part = 0; part < 2; ++part) {{
      int index = slice * 8 + lane * 2 + part;
      if (index < {states}) {{
        int row = index / history;
        int pos = length + index % history;
        uint original = {sample};
        state_pair |= original << ucl::Convert<uint>(16 * part);
      }}
      if (index < {count}) {{
        int row = index / length;
        int channel = row % {channels};
        float total = 0.0f;
        {init}
        for (int tap = 0; tap < taps; ++tap) {{
          int pos = index % length + tap * {dilation};
          float value;
          float coeff;
          {input}
          {weight}
          total += coeff * value;
        }}
        {activate}
        {convert}
        {pack}
        data_pair |= narrowed << ucl::Convert<uint>(16 * part);
      }}
    }}
    out_data[lane] = ucl::Reinterpret<uint, int>(data_pair);
    saved[lane] = ucl::Reinterpret<uint, int>(state_pair);
  }}
  if (slice < args.dst.Slices()) args.dst.Write(out_data, 0, 0, slice);
  if (slice < args.present.Slices()) args.present.Write(saved, 0, 0, slice);
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, static_shape};

    fn graph(dtype: DataType, length: usize, history: usize, bias: bool, past: bool) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([1, 3, length]));
        let w = g.create_value(dtype, static_shape([3, 1, 3]));
        let b = bias.then(|| g.create_value(dtype, static_shape([3])));
        let carry = past.then(|| g.create_value(dtype, static_shape([1, 3, history])));
        let y = g.create_value(dtype, static_shape([1, 3, length]));
        let state = g.create_value(dtype, static_shape([1, 3, history]));
        let slots = vec![Some(x), Some(w), b, carry];
        g.set_inputs(slots.iter().flatten().copied().collect());
        g.set_outputs(vec![y, state]);
        let mut n = Node::new(NodeId(0), "CausalConvWithState", slots, vec![y, state]);
        n.attributes.insert("dilation".into(), Attribute::Int(2));
        n.attributes
            .insert("activation".into(), Attribute::String("silu".into()));
        g.insert_node(n);
        g
    }

    #[test]
    fn packed_causal_checks_history_and_type_before_claiming() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut g = graph(dtype, 5, 4, true, true);
            assert!(admits_source(&g));
            let id = g.outputs()[1];
            g.value_mut(id).set_shape(static_shape([1, 3, 2]));
            assert!(!admits_source(&g));
            assert!(!admits_source(&graph(dtype, 0, 4, true, false)));
            let mut mixed = graph(dtype, 3, 4, false, true);
            let carry = mixed.inputs()[2];
            mixed.value_mut(carry).set_dtype(DataType::Float32);
            assert!(!admits_source(&mixed));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn packed_causal_lowers_state_and_silu_as_one_shader() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for (length, bias, past) in [(1, false, true), (3, true, false), (7, true, true)] {
                crate::drift::tests::assert_single_shader(&graph(dtype, length, 4, bias, past))?;
            }
        }
        Ok(())
    }
}
