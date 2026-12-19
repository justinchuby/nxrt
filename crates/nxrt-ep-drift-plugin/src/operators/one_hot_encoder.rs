use std::{
    collections::BTreeMap,
    ptr,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::one_hot_encoder::{Categories, OneHotSpec};
use nxrt_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic, label_encoder,
    numeric_lookup::{self, KeyMode},
    region::builder::{Builder, ReductionPrimitive},
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "OneHotEncoder" && opset >= 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift OneHotEncoder: {reason}"))
}

fn categories(node: &Node) -> Result<(&[i64], bool)> {
    let spec = OneHotSpec::parse(node)?;
    let Categories::Numeric(values) = spec.categories else {
        return Err(failure("requires numeric cats_int64s categories"));
    };
    if values.len() >= (i32::MAX / 4) as usize {
        return Err(failure("reduce cats_int64s to a GPU-indexable length"));
    }
    Ok((values, spec.allow_unknown))
}

fn encoding(dtype: DataType) -> Option<(KeyMode, i32)> {
    match dtype {
        DataType::Float32 => Some((KeyMode::TruncateFloat, 1)),
        DataType::Int32 => Some((KeyMode::SignExtend, 1)),
        DataType::Int64 if cfg!(target_endian = "little") => Some((KeyMode::Raw, 2)),
        DataType::Float64 if cfg!(target_endian = "little") => Some((KeyMode::TruncateDouble, 2)),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, dtypes: &[DataType]) -> Result<()> {
    categories(node)?;
    if !matches!(dtypes, [dtype] if encoding(*dtype).is_some()) {
        return Err(failure(format_args!(
            "requires Float32, Int32, or little-endian Float64 or Int64 input, got {dtypes:?}"
        )));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let (values, allow_unknown) = categories(node)?;
    // Sort by unsigned word pair for the shared shader binary search. If a
    // category occurs twice, its last position selects the original column.
    let mut dictionary = BTreeMap::new();
    for (index, &category) in values.iter().enumerate() {
        dictionary.insert(category as u64, index as i32);
    }
    let mut rows: Vec<_> = dictionary
        .into_iter()
        .map(|(key, index)| {
            let [low, high] = label_encoder::words(key);
            [low, high, index, 0]
        })
        .collect();
    rows.push([0, 0, -1, 0]);
    Ok(Box::new(OneHotEncoder {
        categories: values.len(),
        allow_unknown,
        rows,
        backend,
        cached: Mutex::new(None),
    }))
}

struct OneHotEncoder {
    categories: usize,
    allow_unknown: bool,
    rows: Vec<[i32; 4]>,
    backend: Arc<Backend>,
    cached: Mutex<Option<((i32, DataType), DeviceGraph)>>,
}

impl Kernel for OneHotEncoder {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        let (mode, key_words) = encoding(input.dtype).ok_or_else(|| {
            failure(format_args!(
                "bind a supported numeric dtype, got {:?}",
                input.dtype
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || output.dtype != DataType::Float32
            || output.shape.split_last() != Some((&self.categories, input.shape))
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind dense host tensors with FP32 output shaped as input plus category count",
            ));
        }
        let elements = input.validate()?;
        output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        let packed_categories = self.categories.div_ceil(4) * 4;
        let elements = i32::try_from(elements)
            .ok()
            .filter(|&count| count as usize <= i32::MAX as usize / packed_categories)
            .ok_or_else(|| failure("output element count exceeds GPU indexing range"))?;
        let source = input.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<f32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(failure("input and output addresses must be word-aligned"));
        }
        let signature = (elements, input.dtype);
        let mut error = [0; 1024];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(key, _)| *key != signature) {
            let mut builder = Builder::new(&self.backend.builder_api)?;
            let input = builder.word_input([1, 1, elements, key_words])?;
            let indices = numeric_lookup::emit(&mut builder, input, 1, mode, &self.rows)?;
            let output = builder.named_shader(
                [(c"indices", indices)],
                [1, 1, elements, self.categories as i32],
                SHADER,
            )?;
            let handle = if self.allow_unknown {
                builder.finish(&[output])?
            } else {
                let flags = builder.named_shader(
                    [(c"indices", indices)],
                    [1, 1, elements, 1],
                    UNKNOWN_FLAG,
                )?;
                let invalid = builder.reduce(flags, ReductionPrimitive::Maximum, 1 << 2)?;
                builder.finish(&[output, invalid])?
            };
            *cached = Some((
                signature,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cached
            .as_ref()
            .ok_or_else(|| failure("compiled GPU graph is missing"))?;
        let mut unknown = 0.0f32;
        let destinations = [destination.cast(), ptr::from_mut(&mut unknown).cast()];
        let destinations = if self.allow_unknown {
            &destinations[..1]
        } else {
            &destinations[..]
        };
        // SAFETY: dense bindings span the data ports and the optional reduced
        // status port is one aligned Float32, borrowed for synchronous execution.
        let code = unsafe { graph.handle.run(&[source.cast()], destinations, &mut error) };
        if code != 0 {
            return Err(diagnostic("execute OneHotEncoder", &error));
        }
        if !self.allow_unknown && unknown != 0.0 {
            return Err(failure(
                "unknown category with zeros=0; add it to cats_int64s or set zeros=1",
            ));
        }
        Ok(())
    }
}

const UNKNOWN_FLAG: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) return;
  int4 selection = args.indices.Read(x, 0, 0, 0);
  float4 result = ucl::Init<float4>(0.0f);
  result.x = selection.x < 0 ? 1.0f : 0.0f;
  args.output.Write(result, x, 0, 0, 0);
}
"#;

const SHADER: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || slice >= args.output.Slices()) return;
  int4 selection = args.indices.Read(x, 0, 0, 0);
  float4 result = ucl::Init<float4>(0.0f);
  int lane = selection.x - 4 * slice;
  if (lane >= 0 && lane < 4) result[lane] = 1.0f;
  args.output.Write(result, x, 0, slice, 0);
}
"#;
