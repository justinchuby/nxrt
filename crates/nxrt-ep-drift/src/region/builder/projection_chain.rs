use super::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn fixed_shader_graph(
    api: &Api,
    ports: &[ShaderPort<'_>],
    outputs: &[ShaderPort<'_>],
    grid: [i32; 3],
    source: &str,
    readout: Option<ShaderReadout<'_>>,
    projection: Option<ShaderProjection<'_>>,
    fanout: Option<ShaderFanout<'_>>,
    prelude: Option<AttentionPrelude<'_>>,
    stream: Option<StreamPrelude<'_>>,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let count = |shape| {
        elements(shape)
            .filter(|&count| count < i32::MAX)
            .ok_or_else(|| invalid("packed shader tensor exceeds the word cast extent"))
    };
    let mut inputs = Vec::with_capacity(ports.len());
    let mut derived = None;
    let mut shared_weights = None;
    let mut stream_injection = None;
    let projected = if let Some(prelude) = &prelude {
        // SAFETY: activation is an unbound FP32 runtime operand.
        let shape = stream
            .as_ref()
            .map_or(prelude.qkv.activation, |stage| stage.activation);
        let activation = unsafe { builder.input(shape, None)? };
        let (qkv_weights, gate_weights) = if let Some(shape) = prelude.shared_weights {
            let weights = builder.word_input(shape)?;
            shared_weights = Some(weights);
            (weights, weights)
        } else {
            (
                builder.word_input(prelude.qkv.weights)?,
                builder.word_input(prelude.rates.weights)?,
            )
        };
        let activation = if let Some(stream) = stream {
            let emitted = append_packed_projection_chain(
                &mut builder,
                activation,
                qkv_weights,
                stream.projection,
                stream.stage,
            )?;
            let [injection, mixed] = emitted.as_slice() else {
                return Err(invalid(
                    "stream projection must emit injection and mixed activation",
                ));
            };
            if mixed.shape != prelude.qkv.activation {
                return Err(invalid(
                    "stream mixture shape differs from attention activation",
                ));
            }
            stream_injection = Some(*injection);
            *mixed
        } else {
            activation
        };
        let qkv = append_projection(
            &mut builder,
            activation,
            qkv_weights,
            prelude.qkv.output,
            prelude.qkv.partials,
            prelude.qkv.source,
        )?;
        let rates = append_projection(
            &mut builder,
            activation,
            gate_weights,
            prelude.rates.output,
            prelude.rates.partials,
            prelude.rates.source,
        )?;
        Some((qkv, rates))
    } else {
        None
    };
    let fanout_values = if let Some(fanout) = fanout {
        let inputs = fanout
            .inputs
            .iter()
            .enumerate()
            .map(|(index, &(name, shape))| {
                if index == 0
                    && let Some((qkv, _)) = projected
                {
                    return Ok((name, qkv));
                }
                // SAFETY: these are external FP32 operands with no attached constants.
                unsafe { builder.input(shape, None) }.map(|value| (name, value))
            })
            .collect::<Result<Vec<_>>>()?;
        if let (Some(prelude), Some((qkv, rates))) = (&prelude, projected) {
            let past = inputs
                .get(2)
                .ok_or_else(|| invalid("projected convolution requires input history"))?
                .1;
            let gate =
                builder.named_shader([(c"projected", qkv)], prelude.gate.0, prelude.gate.1)?;
            let decay =
                builder.named_shader([(c"projected", rates)], prelude.decay.0, prelude.decay.1)?;
            let beta =
                builder.named_shader([(c"projected", rates)], prelude.beta.0, prelude.beta.1)?;
            let history = builder.named_shader(
                [(c"projected", qkv), (c"past", past)],
                prelude.history.0,
                prelude.history.1,
            )?;
            derived = Some((gate, decay, beta, history));
        }
        let outputs: Vec<_> = ports[..fanout.outputs]
            .iter()
            .map(|p| (p.name, p.shape))
            .collect();
        builder.multi_output_shader(&inputs, &outputs, fanout.grid, fanout.source)?
    } else {
        Vec::new()
    };
    for (index, port) in ports.iter().enumerate() {
        let derived_rate = derived.and_then(|(_, decay, beta, _)| match port.name.to_bytes() {
            b"decay" => Some(decay),
            b"beta" => Some(beta),
            _ => None,
        });
        let input = if let Some(value) = derived_rate {
            value
        } else if let Some(value) = fanout_values.get(index) {
            *value
        } else if let Some(format) = port.packed {
            let count = count(port.shape)?;
            let words = builder.word_input([1, 1, 1, (count + 1) / 2])?;
            let floats = builder.cast_float16_words(words, count, format, true)?;
            builder.reshape(floats, port.shape)?
        } else {
            // SAFETY: external FP32 ports have no borrowed constant backing.
            unsafe { builder.input(port.shape, None)? }
        };
        let input = if let Some(source) = port.transform {
            builder.named_shader([(c"input", input)], port.shape, source)?
        } else {
            input
        };
        inputs.push((port.name, input));
    }
    let descriptors: Vec<_> = outputs.iter().map(|port| (port.name, port.shape)).collect();
    let mut results = builder.multi_output_shader(&inputs, &descriptors, grid, source)?;
    if let Some(readout) = readout {
        let result = results
            .first_mut()
            .ok_or_else(|| invalid("shader readout requires a primary output"))?;
        // SAFETY: additional FP32 operands have no attached constants.
        let scale = unsafe { builder.input(readout.scale, None)? };
        let gate = if let Some((gate, _, _, _)) = derived {
            gate
        } else {
            unsafe { builder.input(readout.gate, None)? }
        };
        *result = builder.named_shader(
            [(c"readout", *result), (c"scale", scale), (c"gate", gate)],
            result.shape,
            readout.source,
        )?;
    }
    if let Some(projection) = projection {
        let output = results
            .first_mut()
            .ok_or_else(|| invalid("projection requires a primary output"))?;
        let activation = builder.reshape(*output, projection.activation)?;
        let weights = if let Some(weights) = shared_weights {
            weights
        } else {
            builder.word_input(projection.weights)?
        };
        *output = append_projection(
            &mut builder,
            activation,
            weights,
            projection.output,
            projection.partials,
            projection.source,
        )?;
    }
    for (port, result) in outputs.iter().zip(&mut results) {
        let pack = |builder: &mut Builder<'_>, value: Value, format| {
            let count = count(port.shape)?;
            let flat = builder.reshape(value, [1, 1, 1, count])?;
            builder.cast_float16_words(flat, count, format, false)
        };
        if let Some(source) = port.transform {
            if let Some(format) = port.packed {
                let rounded = pack(&mut builder, *result, format)?;
                let floats =
                    builder.cast_float16_words(rounded, count(port.shape)?, format, true)?;
                *result = builder.reshape(floats, port.shape)?;
            }
            *result = builder.named_shader([(c"input", *result)], port.shape, source)?;
        }
        if let Some(format) = port.packed {
            *result = pack(&mut builder, *result, format)?;
        }
    }
    if let Some((_, _, _, history)) = derived {
        results.push(history);
    }
    if let Some(injection) = stream_injection {
        results.push(injection);
    }
    builder.finish(&results)
}

pub(crate) fn append_packed_projection_chain(
    builder: &mut Builder<'_>,
    activation: Value,
    weights: Value,
    projection: (i32, &str),
    stage: PackedProjectionStage<'_>,
) -> Result<Vec<Value>> {
    let projected = append_projection(
        builder,
        activation,
        weights,
        stage.bank_output,
        projection.0,
        projection.1,
    )?;
    let gate = builder.named_shader(
        [(c"projected", projected)],
        stage.gate_output,
        stage.gate_shader,
    )?;
    if let ProjectionOutputs::SeparateWithSubgroupTail { shape, shader } = stage.outputs {
        let result = builder.subgroup_shader(
            [
                (c"x", gate),
                (c"weights", weights),
                (c"residual", activation),
            ],
            shape,
            [32, shape[2], (shape[3] - 1) / 4 + 1],
            shader,
        )?;
        return Ok(vec![projected, result]);
    }
    let down = append_projection(
        builder,
        gate,
        weights,
        stage.down_output,
        stage.down.0,
        stage.down.1,
    )?;
    Ok(match stage.outputs {
        ProjectionOutputs::Separate => vec![projected, down],
        ProjectionOutputs::SeparateWithTail { shape, shader } => {
            let result =
                builder.named_shader([(c"down", down), (c"x", activation)], shape, shader)?;
            vec![projected, result]
        }
        ProjectionOutputs::DownOnly => vec![down],
        ProjectionOutputs::SeparateWithSubgroupTail { .. } => unreachable!(),
        ProjectionOutputs::Joined { shape, shader } => {
            let joined = builder.named_shader(
                [(c"projected", projected), (c"down", down)],
                shape,
                shader,
            )?;
            vec![joined]
        }
    })
}

/// Compile a shader with FP32 activation rows and two word-buffer inputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn packed_projection(
    api: &Api,
    subgroup: bool,
    activation: Shape,
    indices: Shape,
    weights: Shape,
    output: Shape,
    (shader, reduce): (&str, Option<(i32, &str)>),
    down: Option<(Shape, &str)>,
    mixture: Option<Shape>,
    iq_grids: [bool; 2],
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    // SAFETY: this binds a runtime input and does not read any data.
    let activation = unsafe { builder.input(activation, None)? };
    let indices = builder.word_input(indices)?;
    let weights = builder.word_input(weights)?;
    // SAFETY: mixture coefficients are an unbound runtime input.
    let coefficients = mixture
        .map(|shape| unsafe { builder.input(shape, None) })
        .transpose()?;
    let mut projection_shape = output;
    if let Some((height, _)) = reduce {
        projection_shape[1] = height;
    }
    let iq = iq_grids
        .into_iter()
        .any(|needed| needed)
        .then(|| crate::packed_codecs::iq::bind(&mut builder))
        .transpose()?;
    let emit = |builder: &mut Builder<'_>, activation, shape: Shape, source, iq_grid| {
        let mut inputs = vec![
            (c"x", activation),
            (c"routes", indices),
            (c"weights", weights),
        ];
        if iq_grid {
            inputs.extend(iq.map(|value| (c"iq_table", value)));
        }
        if subgroup {
            builder.subgroup_shader(
                inputs,
                shape,
                [32, shape[2], (shape[3] - 1) / 4 + 1],
                source,
            )
        } else {
            builder.named_shader(inputs, shape, source)
        }
    };
    let result = emit(
        &mut builder,
        activation,
        projection_shape,
        shader,
        iq_grids[0],
    )?;
    let result = if let Some((_, source)) = reduce {
        builder.named_shader([(c"partial", result)], output, source)?
    } else {
        result
    };
    let output = if let Some((shape, source)) = down {
        emit(&mut builder, result, shape, source, iq_grids[1])?
    } else {
        result
    };
    let output = if let Some(coefficients) = coefficients {
        let shape = [1, 1, coefficients.shape[2], output.shape[3]];
        builder.named_shader(
            [(c"experts", output), (c"coefficients", coefficients)],
            shape,
            crate::packed_grouped::MIXTURE_SHADER,
        )?
    } else {
        output
    };
    builder.finish(&[output])
}

pub(super) fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift Rust builder: {detail}"))
}

#[derive(Clone, Copy)]
pub(super) enum MatrixRight<'a> {
    Value(Value),
    Packed { shape: Shape, data: &'a [f32] },
}

#[repr(u32)]
pub(crate) enum UnaryPrimitive {
    Neg = 2,
    Sigmoid = 3,
    Sqrt = 4,
    Abs = 5,
    Exp = 6,
    Log = 7,
    Tanh = 8,
    Ceil = 9,
    Floor = 10,
    HardSwish = 11,
    Sign = 12,
    Mish = 13,
    Gelu = 14,
    GeluTanh = 15,
    Square = 16,
}

pub(super) enum Command {
    Axis(crate::LayoutOp),
    UnaryShader(u32),
    Convolution { transposed: bool },
    Pool(u32),
    Binary(Operation),
    Unary(UnaryPrimitive),
    Shrink,
    SmallAttention,
    CompareSelect,
    Slice,
    Pad(layout::PadMode),
    MatMul,
    PackedProjection,
    Reshape,
    Expand,
    Transpose,
    Concat,
    Softmax,
    Mean,
    Rms,
}
