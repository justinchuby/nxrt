use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::ml_features::FeatureWidths;
use nxrt_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::{
        builder::{Api, Builder},
        word_cast_shader::F64_WORDS_TO_F32_BITS,
    },
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "ai.onnx.ml" && opset >= 1 && node.op_type == "FeatureVectorizer"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift FeatureVectorizer: {reason}"))
}

const LIMIT: usize = (i32::MAX - 3) as usize;

fn device_widths(node: &Node) -> Result<FeatureWidths> {
    let widths = FeatureWidths::read(node)?;
    if widths.output() > LIMIT {
        return Err(failure(
            "total feature width exceeds the GPU limit; reduce inputdimensions",
        ));
    }
    Ok(widths)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Storage {
    Float32,
    Int32,
    Int64,
    Float64,
}

impl Storage {
    fn is_wide(self) -> bool {
        matches!(self, Self::Int64 | Self::Float64)
    }
}

fn storage(dtype: DataType) -> Result<Storage> {
    match dtype {
        DataType::Float32 => Ok(Storage::Float32),
        DataType::Int32 => Ok(Storage::Int32),
        DataType::Int64 if cfg!(target_endian = "little") => Ok(Storage::Int64),
        DataType::Float64 if cfg!(target_endian = "little") => Ok(Storage::Float64),
        _ => Err(failure(format_args!(
            "requires FP32, INT32, or little-endian FP64/INT64 inputs, got {dtype:?}"
        ))),
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    device_widths(node)?.admit(shapes, dtypes)?;
    storage(dtypes[0])?;
    Ok(())
}

#[derive(PartialEq, Eq)]
struct Geometry {
    rows: i32,
    storage: Storage,
    widths: Vec<i32>,
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(Vectorizer {
        widths: device_widths(node)?,
        backend,
        cache: Mutex::new(None),
    }))
}

struct Vectorizer {
    widths: FeatureWidths,
    backend: Arc<Backend>,
    cache: Mutex<Option<(Geometry, DeviceGraph)>>,
}

impl Kernel for Vectorizer {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([first, ..], [output]) = (inputs, outputs) else {
            return Err(failure("requires input tensors and one output"));
        };
        let code = storage(first.dtype)?;
        let mut rows = None;
        let mut widths = Vec::with_capacity(inputs.len());
        if inputs.len() != self.widths.capacities().len() {
            return Err(failure("input count does not match inputdimensions"));
        }
        for (slot, view) in inputs.iter().enumerate() {
            let (batch, width) = match view.shape {
                [width] => (1, *width),
                [batch, width] => (*batch, *width),
                _ => return Err(failure(format_args!("input {slot} must have rank 1 or 2"))),
            };
            let limit = LIMIT / if code.is_wide() { 4 } else { 1 };
            if view.is_absent()
                || !view.is_contiguous()
                || !view.device.is_host_accessible()
                || view.dtype != first.dtype
                || width == 0
                || width > limit
                || batch.checked_mul(width).is_none_or(|count| count > limit)
                || rows.is_some_and(|rows| rows != batch)
            {
                return Err(failure(format_args!(
                    "input {slot} must be dense host storage with matching row count and representable feature width"
                )));
            }
            view.validate()?;
            rows = Some(batch);
            widths.push(width as i32);
        }
        let rows = rows.unwrap_or_default();
        if output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.dtype != DataType::Float32
            || output.shape != [rows, self.widths.output()]
            || rows
                .checked_mul(self.widths.output())
                .is_none_or(|count| count > LIMIT)
        {
            return Err(failure(format_args!(
                "output must be dense FP32 [{rows}, {}] within GPU limits",
                self.widths.output()
            )));
        }
        output.validate()?;
        if rows == 0 {
            return Ok(());
        }
        let geometry = Geometry {
            rows: rows as i32,
            storage: code,
            widths,
        };
        let mut error = [0; 1024];
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| failure("compiled graph cache lock was poisoned"))?;
        let graph = match cache.as_ref() {
            Some((cached, graph)) if cached == &geometry => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, &geometry, &self.widths)?;
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            backend: Arc::clone(&self.backend),
                            handle,
                        },
                    ))
                    .1
            }
        };
        let staged = inputs
            .iter()
            .map(|view| {
                // SAFETY: every buffer is validated, dense, nonempty, and host-accessible.
                let bytes =
                    unsafe { std::slice::from_raw_parts(view.data_ptr::<u8>(), view.byte_size()) };
                WordInput::new(bytes)
            })
            .collect::<Vec<_>>();
        let pointers = staged
            .iter()
            .map(|view| view.as_ptr().cast())
            .collect::<Vec<_>>();
        // SAFETY: validated output storage remains live and disjoint through synchronous dispatch.
        unsafe {
            with_word_output(output.data_ptr_mut::<u8>(), output.byte_size(), |dst| {
                let status = graph.handle.run(&pointers, &[dst.cast()], &mut error);
                if status != 0 {
                    Err(diagnostic("execute FeatureVectorizer", &error))
                } else {
                    Ok(())
                }
            })
        }
    }
}

fn compile(
    api: &Api,
    geometry: &Geometry,
    widths: &FeatureWidths,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let mut parts = Vec::with_capacity(geometry.widths.len());
    let rows = geometry.rows;
    for (&width, &capacity) in geometry.widths.iter().zip(widths.capacities()) {
        let shape = [1, 1, rows, width];
        let input = match geometry.storage {
            Storage::Float32 => builder.float_input(shape)?,
            Storage::Int32 => builder.word_input(shape)?,
            Storage::Int64 | Storage::Float64 => builder.word_input([1, 1, rows * width, 2])?,
        };
        let wide = if geometry.storage.is_wide() {
            READ_WIDE
        } else {
            ""
        };
        let (convert, read) = match geometry.storage {
            Storage::Float32 => ("", READ_FLOAT),
            Storage::Int32 => ("", READ_INT),
            Storage::Int64 => ("", READ_WIDE_INT),
            Storage::Float64 => (F64_WORDS_TO_F32_BITS, READ_WIDE_FLOAT),
        };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 value = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width} || column >= args.output.Channels()) continue;
    {wide}
    {convert}
    {read}
  }}
  args.output.Write(value, row, 0, slice);
}}
"#
        );
        parts.push(builder.named_shader(
            [(c"source", input)],
            [1, 1, rows, capacity as i32],
            &source,
        )?);
    }
    let output = match parts.as_slice() {
        [only] => *only,
        _ => builder.concat(&parts, [1, 1, rows, widths.output() as i32], 3)?,
    };
    builder.finish(&[output])
}

const READ_FLOAT: &str = "value[lane] = args.source.Read(row, 0, slice)[lane];";
const READ_INT: &str = "value[lane] = ucl::Convert<float>(args.source.Read(row, 0, slice)[lane]);";
const READ_WIDE: &str = "int4 words = args.source.Read(row * (args.source.Width() / args.output.Width()) + column, 0, 0);";
const READ_WIDE_FLOAT: &str = "value[lane] = ucl::Reinterpret<uint, float>(narrowed);";

// Reduce the two-word magnitude to a 24-bit significand with ties-to-even.
const READ_WIDE_INT: &str = r#"
    bool negative = words.y < 0;
    uint low = ucl::Reinterpret<int, uint>(words.x);
    uint high = ucl::Reinterpret<int, uint>(words.y);
    if (negative) {
      low = ~low + 1u;
      high = ~high;
      if (low == 0u) high += 1u;
    }
    uint guard_bit = 0u;
    uint sticky = 0u;
    float scale = 1.0f;
    while (high != 0u || low >= 16777216u) {
      sticky |= guard_bit;
      guard_bit = low & 1u;
      low = (low >> 1u) | (high << 31u);
      high >>= 1u;
      scale *= 2.0f;
    }
    low += guard_bit & (sticky | (low & 1u));
    float magnitude = ucl::Convert<float>(low) * scale;
    value[lane] = negative ? -magnitude : magnitude;
"#;
