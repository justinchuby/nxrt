use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_preprocess::{self, Imputation, IntegerThreshold, Norm, Operation};
use nxrt_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, as_static_shape, diagnostic,
    lowering_binary::ElementwiseOperation as Binary,
    region::{
        builder::{Api, Builder, ReductionPrimitive as Reduce, UnaryPrimitive as Unary, Value},
        word_cast_shader::{ADD_BINARY64, F64_WORDS_TO_F32_BITS, MULTIPLY_BINARY64_BY_BINARY32},
    },
    word_buffer::with_word_buffers,
};

#[path = "ml_preprocess/f64_normalize.rs"]
mod f64_normalize;

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    ml_preprocess::matches(node, opset)
}

fn imputation_words(imputation: &Imputation, storage: i32) -> Vec<i32> {
    match imputation {
        Imputation::Float { values, .. } if storage == 3 => values
            .iter()
            .flat_map(|&value| wide_words(f64::from(value).to_bits()))
            .collect(),
        Imputation::Float { values, .. } => {
            values.iter().map(|value| value.to_bits() as i32).collect()
        }
        Imputation::Integer { values, .. } if storage == 2 => values
            .iter()
            .flat_map(|&value| wide_words(value as u64))
            .collect(),
        Imputation::Integer { values, .. } => values.iter().map(|&value| value as i32).collect(),
    }
}

fn wide_words(bits: u64) -> [i32; 2] {
    [bits as i32, (bits >> 32) as i32]
}

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift {op}: {reason}"))
}

fn geometry(
    operation: &Operation,
    op: &str,
    dtype: DataType,
    shape: &[usize],
) -> Result<Option<[i32; 9]>> {
    let dtype_code = match dtype {
        DataType::Float32 => 0,
        DataType::Int32 => 1,
        DataType::Int64 if cfg!(target_endian = "little") => 2,
        DataType::Float64
            if cfg!(target_endian = "little")
                && matches!(
                    operation,
                    Operation::Binarizer(_)
                        | Operation::Imputer(_)
                        | Operation::Scaler { .. }
                        | Operation::Normalizer(Norm::Max | Norm::L1)
                ) =>
        {
            3
        }
        _ => {
            return Err(failure(
                op,
                format_args!(
                    "expected FP32 or INT32, little-endian INT64, or little-endian FP64 for Binarizer/Imputer/Scaler and MAX/L1 Normalizer, got {dtype:?}"
                ),
            ));
        }
    };
    let features = shape.last().copied().unwrap_or(1);
    operation.validate(dtype, shape.len(), Some(features))?;
    // Binary64 norms visit a row in input order without partitioning its sum.
    const MAX_SOFTWARE_NORM_WIDTH: usize = 65_536;
    if dtype_code == 3
        && matches!(operation, Operation::Normalizer(_))
        && features > MAX_SOFTWARE_NORM_WIDTH
    {
        return Err(failure(
            op,
            format_args!(
                "FP64 normalization width {features} exceeds the {MAX_SOFTWARE_NORM_WIDTH}-feature Metal limit; use a provider with wider native normalization"
            ),
        ));
    }
    let mut descriptor = [0; 9];
    descriptor[1] = dtype_code;
    descriptor[0] = match operation {
        Operation::Binarizer(threshold) => {
            if dtype_code == 0 {
                descriptor[5] = threshold.to_bits() as i32;
            } else if dtype_code == 3 {
                [descriptor[5], descriptor[6]] = wide_words(f64::from(*threshold).to_bits());
            } else {
                descriptor[4] = match ml_preprocess::integer_threshold(*threshold, dtype) {
                    IntegerThreshold::Never => -1,
                    IntegerThreshold::Always => 1,
                    IntegerThreshold::GreaterThan(threshold) => {
                        descriptor[5] = threshold as i32;
                        descriptor[6] = (threshold >> 32) as i32;
                        0
                    }
                };
            }
            0
        }
        Operation::Normalizer(_) => 1,
        Operation::Imputer(imputation) => {
            let count = imputation.count();
            match imputation {
                Imputation::Float { sentinel, .. } if dtype_code == 3 => {
                    [descriptor[5], descriptor[6]] = wide_words(f64::from(*sentinel).to_bits());
                }
                Imputation::Float { sentinel, .. } => descriptor[5] = sentinel.to_bits() as i32,
                Imputation::Integer { sentinel, .. } => {
                    [descriptor[5], descriptor[6]] = wide_words(*sentinel as u64);
                }
            }
            descriptor[7] =
                i32::try_from(count).map_err(|_| failure(op, "feature attribute is too large"))?;
            5
        }
        Operation::Scaler { offset, scale } => {
            for (slot, values) in [(7, offset), (8, scale)] {
                descriptor[slot] = i32::try_from(values.len())
                    .map_err(|_| failure(op, "feature attribute is too large"))?;
            }
            4
        }
    };
    if shape.contains(&0) {
        return Ok(None);
    }
    let max_elements = (i32::MAX - 3) as usize / if matches!(dtype_code, 2 | 3) { 4 } else { 1 };
    let elements = shape
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .filter(|&count| count <= max_elements)
        .ok_or_else(|| {
            failure(
                op,
                format_args!("shape {shape:?} exceeds the GPU element count limit"),
            )
        })?;
    let features = if matches!(operation, Operation::Binarizer(_)) {
        elements
    } else {
        features
    };
    descriptor[2] = (elements / features) as i32;
    descriptor[3] = features as i32;
    Ok(Some(descriptor))
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let operation = Operation::parse(node)?;
    let op = node.op_type.as_str();
    let ([shape], [dtype]) = (shapes, dtypes) else {
        return Err(failure(op, "requires a known input rank and numeric dtype"));
    };
    let dims = as_static_shape(shape);
    // Known ranks and trailing feature widths are checked before claiming a
    // symbolic node. Runtime checks the resolved dimensions again.
    let rank_shape = || {
        shape
            .iter()
            .map(|dimension| dimension.as_static().unwrap_or(1))
            .collect::<Vec<_>>()
    };
    let mut probe = dims.unwrap_or_else(rank_shape);
    if shape.last().is_some_and(|dim| dim.as_static().is_none()) {
        let feature_count = match &operation {
            Operation::Scaler { offset, scale } => offset.len().max(scale.len()),
            Operation::Imputer(imputation) => imputation.count(),
            _ => 1,
        };
        if let Some(last) = probe.last_mut() {
            *last = feature_count;
        }
    }
    geometry(&operation, op, *dtype, &probe)?;
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PreprocessKernel {
        op: node.op_type.clone(),
        operation: Operation::parse(node)?,
        backend,
        cached: Mutex::new(None),
    }))
}

struct PreprocessKernel {
    op: String,
    operation: Operation,
    backend: Arc<Backend>,
    cached: Mutex<Option<([i32; 9], DeviceGraph)>>,
}

impl Kernel for PreprocessKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure(&self.op, "expected one input and one output"));
        };
        let dtype = self.operation.output_dtype(input.dtype);
        if input.is_absent()
            || output.is_absent()
            || output.dtype != dtype
            || output.shape != input.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                &self.op,
                format_args!(
                    "expected dense host tensors of shape {:?} with output type {dtype:?}",
                    input.shape
                ),
            ));
        }
        input.validate()?;
        output.validate()?;
        let Some(desc) = geometry(&self.operation, &self.op, input.dtype, input.shape)? else {
            return Ok(());
        };

        let mut error = [0; 1024];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure(&self.op, "compiled graph cache lock was poisoned"))?;
        let graph = match cached.as_ref() {
            Some((entry, graph)) if entry == &desc => graph,
            _ => {
                let handle = compile(&self.operation, &self.backend.builder_api, desc)?;
                &cached
                    .insert((
                        desc,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle,
                        },
                    ))
                    .1
            }
        };
        // SAFETY: input validation proved the nonempty dense host buffer owns these bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let run = |source: *const u32, destination: *mut u32| {
            // SAFETY: buffers match the compiled ports and remain live through synchronous dispatch.
            let status = unsafe {
                graph
                    .handle
                    .run(&[source.cast()], &[destination.cast()], &mut error)
            };
            if status != 0 {
                Err(diagnostic(&format!("execute {}", self.op), &error))
            } else {
                Ok(())
            }
        };
        // SAFETY: the checked dense host buffers are readable and writable.
        unsafe { with_word_buffers(bytes, output.data_ptr_mut::<u8>(), output.byte_size(), run) }
    }
}

const BINARY_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  args.source::type values = args.source.Read(x, 0, slice);
  args.output::type result = args.output::zero_value;
"#;

const BINARY_WIDE: &str = r#"
  uint value = ucl::Reinterpret<int, uint>(values.x);
  uint threshold = ucl::Reinterpret<int, uint>(args.low);
  bool greater = values.y > args.high || (values.y == args.high && value > threshold);
  result.x = args.mode > 0 || (args.mode == 0 && greater) ? 1 : 0;
"#;

const BINARY_WORD: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = args.mode > 0 || (args.mode == 0 && values[lane] > args.low) ? 1 : 0;
  }
"#;

const BINARY_FLOAT: &str = r#"
  float threshold = ucl::Reinterpret<int, float>(args.low);
  for (int lane = 0; lane < 4; ++lane) {
    result[lane] = values[lane] > threshold ? 1.0f : 0.0f;
  }
"#;

// Both FP64 comparisons use magnitude words, with signs retained separately.
const DOUBLE_FIELDS: &str = r#"
  uint value_lo = ucl::Reinterpret<int, uint>(VALUE.x);
  uint value_hi = ucl::Reinterpret<int, uint>(VALUE.y);
  uint bound_lo = ucl::Reinterpret<int, uint>(BOUND_LOW);
  uint bound_hi = ucl::Reinterpret<int, uint>(BOUND_HIGH);
  uint v = value_hi & 0x7fffffffu;
  uint b = bound_hi & 0x7fffffffu;
  bool v_zero = (v | value_lo) == 0u;
  bool b_zero = (b | bound_lo) == 0u;
  bool v_nan = v > 0x7ff00000u || (v == 0x7ff00000u && value_lo != 0u);
  bool b_nan = b > 0x7ff00000u || (b == 0x7ff00000u && bound_lo != 0u);
"#;

const BINARY_DOUBLE: &str = r#"
  bool v_neg = (value_hi >> 31u) != 0u;
  bool b_neg = (bound_hi >> 31u) != 0u;
  bool greater = false;
  if (!v_nan && !b_nan && !(v_zero && b_zero)) {
    if (v_neg != b_neg) {
      greater = !v_neg;
    } else if (v_neg) {
      greater = v < b || (v == b && value_lo < bound_lo);
    } else {
      greater = v > b || (v == b && value_lo > bound_lo);
    }
  }
  result.y = greater ? 0x3ff00000 : 0;
"#;

const BINARY_END: &str = r#"
  args.output.Write(result, x, 0, slice);
}
"#;

const IMPUTE_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 result = args.source.Read(x, 0, slice, 0);
"#;

const IMPUTE_WIDE: &str = r#"
  if (result.x == args.sentinel_low && result.y == args.sentinel_high) {
    int feature = args.scalar != 0 ? 0 : x % args.features;
    result = args.values.Read(feature, 0, 0, 0);
  }
"#;

const IMPUTE_DOUBLE: &str = r#"
  if ((b_nan && v_nan) || (b_zero && v_zero) ||
      (value_lo == bound_lo && value_hi == bound_hi)) {
    int feature = args.scalar != 0 ? 0 : x % args.features;
    result = args.values.Read(feature, 0, 0, 0);
  }
"#;

const IMPUTE_WORD: &str = r#"
  int feature_slice = args.scalar != 0 ? 0 : slice;
  int4 replacement = args.values.Read(0, 0, feature_slice, 0);
  for (int lane = 0; lane < 4; ++lane) {
    bool replace = result[lane] == args.sentinel_low;
"#;

const IMPUTE_FLOAT: &str = r#"
    uint bits = ucl::Reinterpret<int, uint>(result[lane]) & 0x7fffffffu;
    uint sentinel = ucl::Reinterpret<int, uint>(args.sentinel_low) & 0x7fffffffu;
    if (sentinel == 0u) {
      replace = bits == 0u;
    } else if (sentinel > 0x7f800000u) {
      replace = bits > 0x7f800000u;
    }
"#;

const IMPUTE_REPLACE: &str = r#"
    if (replace) {
      int index = args.scalar != 0 ? 0 : lane;
      result[lane] = replacement[index];
    }
  }
"#;

const IMPUTE_END: &str = r#"
  args.output.Write(result, x, 0, slice, 0);
}
"#;

pub(super) fn feature_input(
    builder: &mut Builder<'_>,
    rows: i32,
    features: i32,
    storage: i32,
) -> Result<Value> {
    let shape = [1, 1, rows, features];
    match storage {
        2 => builder.i64_import(shape),
        3 => builder.f64_import(shape),
        1 => {
            let input = builder.word_input(shape)?;
            builder.named_shader([(c"source", input)], shape, CAST_I32)
        }
        _ => builder.float_input(shape),
    }
}

fn compile(
    operation: &Operation,
    api: &Api,
    geometry: [i32; 9],
) -> Result<crate::drift::HostExecutable> {
    let [_, storage, rows, features, mode, low, high, count, _] = geometry;
    let mut builder = Builder::new(api)?;
    let matrix = [1, 1, rows, features];
    let wide = matches!(storage, 2 | 3);
    let wire = if wide {
        [1, 1, rows * features, 2]
    } else {
        matrix
    };
    let word = |bits: i32| format!("ucl::Reinterpret<uint, int>(0x{:08x}u)", bits as u32);
    let output = match operation {
        Operation::Binarizer(_) => {
            let body = match storage {
                3 => [DOUBLE_FIELDS, BINARY_DOUBLE]
                    .concat()
                    .replace("VALUE", "values")
                    .replace("BOUND_LOW", "args.low")
                    .replace("BOUND_HIGH", "args.high"),
                2 => BINARY_WIDE.into(),
                1 => BINARY_WORD.into(),
                _ => BINARY_FLOAT.into(),
            };
            let code = [BINARY_START, &body, BINARY_END]
                .concat()
                .replace("args.low", &word(low))
                .replace("args.high", &word(high))
                .replace("args.mode", &mode.to_string());
            if storage == 0 {
                let input = builder.float_input(wire)?;
                builder.named_shader([(c"source", input)], wire, &code)?
            } else {
                let input = builder.word_input(wire)?;
                builder.named_word_shader([(c"source", input)], wire, None, &code)?
            }
        }
        Operation::Imputer(imputation) => {
            let input = builder.word_input(wire)?;
            let replacement_shape = if wide {
                [1, 1, count, 2]
            } else {
                [1, 1, 1, count]
            };
            let replacement =
                builder.word_constant(replacement_shape, &imputation_words(imputation, storage))?;
            let double = DOUBLE_FIELDS
                .replace("VALUE", "result")
                .replace("BOUND_LOW", "args.sentinel_low")
                .replace("BOUND_HIGH", "args.sentinel_high");
            let mut parts = vec![IMPUTE_START];
            if storage == 3 {
                parts.extend([double.as_str(), IMPUTE_DOUBLE]);
            } else if storage == 2 {
                parts.push(IMPUTE_WIDE);
            } else {
                parts.push(IMPUTE_WORD);
                if storage == 0 {
                    parts.push(IMPUTE_FLOAT);
                }
                parts.push(IMPUTE_REPLACE);
            }
            parts.push(IMPUTE_END);
            let shader = parts
                .concat()
                .replace("args.sentinel_low", &word(low))
                .replace("args.sentinel_high", &word(high))
                .replace("args.features", &features.to_string())
                .replace("args.scalar", &i32::from(count == 1).to_string());
            builder.named_word_shader(
                [(c"source", input), (c"values", replacement)],
                wire,
                None,
                &shader,
            )?
        }
        Operation::Scaler { offset, scale } => {
            if storage == 3 {
                let input = builder.word_input(wire)?;
                let offset_words: Vec<_> = offset
                    .iter()
                    .flat_map(|&value| wide_words((-f64::from(value)).to_bits()))
                    .collect();
                let scale_words: Vec<_> =
                    scale.iter().map(|value| value.to_bits() as i32).collect();
                let offset =
                    builder.word_constant([1, 1, offset.len() as i32, 2], &offset_words)?;
                let scale = builder.word_constant([1, 1, scale.len() as i32, 1], &scale_words)?;
                let code = [
                    SCALER_DOUBLE_START,
                    ADD_BINARY64,
                    MULTIPLY_BINARY64_BY_BINARY32,
                    F64_WORDS_TO_F32_BITS,
                    SCALER_DOUBLE_END,
                ]
                .concat();
                builder.named_shader(
                    [(c"source", input), (c"offset", offset), (c"scale", scale)],
                    matrix,
                    &code,
                )?
            } else {
                let input = feature_input(&mut builder, rows, features, storage)?;
                let offset = builder.float_constant([1, 1, 1, offset.len() as i32], offset)?;
                let scale = builder.float_constant([1, 1, 1, scale.len() as i32], scale)?;
                let offset = builder.tile(offset, matrix)?;
                let scale = builder.tile(scale, matrix)?;
                let centered = builder.elementwise(Binary::Sub, input, offset, matrix)?;
                builder.elementwise(Binary::Mul, centered, scale, matrix)?
            }
        }
        Operation::Normalizer(norm) if storage == 3 => {
            let input = builder.word_input(wire)?;
            f64_normalize::emit(&mut builder, input, rows, features, norm)?
        }
        Operation::Normalizer(norm) => {
            let input = feature_input(&mut builder, rows, features, storage)?;
            let result = match norm {
                Norm::Max => builder.reduce(input, Reduce::Maximum, 8)?,
                Norm::L1 => {
                    let abs = builder.unary(input, Unary::Abs)?;
                    builder.reduce(abs, Reduce::Sum, 8)?
                }
                Norm::L2 => {
                    let square = builder.unary(input, Unary::Square)?;
                    let sum = builder.reduce(square, Reduce::Sum, 8)?;
                    builder.unary(sum, Unary::Sqrt)?
                }
            };
            builder.named_shader([(c"source", input), (c"norm", result)], matrix, NORMALIZE)?
        }
    };
    builder.finish(&[output])
}

const SCALER_DOUBLE_START: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  int features = args.output.Channels();
  for (int lane = 0; lane < 4; ++lane) {
    int feature = 4 * slice + lane;
    if (feature >= features) continue;
    int4 a_words = args.source.Read(row * features + feature, 0, 0);
    int4 b_words = args.offset.Read(args.offset.Width() == 1 ? 0 : feature, 0, 0);
    uint multiplier = ucl::Reinterpret<int, uint>(args.scale.Read(args.scale.Width() == 1 ? 0 : feature, 0, 0).x);
"#;

const SCALER_DOUBLE_END: &str = r#"
    result[lane] = ucl::Reinterpret<uint, float>(narrowed);
  }
  args.output.Write(result, row, 0, slice);
}
"#;

const CAST_I32: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 source_lanes = args.source.Read(row, 0, slice);
  float4 result = ucl::Convert<float4>(source_lanes);
  args.output.Write(result, row, 0, slice);
}
"#;

const NORMALIZE: &str = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 source_lanes = args.source.Read(row, 0, slice);
  float norm = args.norm.Read(row, 0, 0).x;
  args.output.Write(norm == 0.0f ? source_lanes : source_lanes / norm, row, 0, slice);
}
"#;
