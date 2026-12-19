use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::label_encoder::NumericTable;
use nxrt_ir::{DataType, Node};

use super::{
    Backend, DeviceGraph, diagnostic,
    numeric_lookup::{self, KeyMode},
    region::builder::Builder,
    word_buffer::with_word_buffers,
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "LabelEncoder" && opset >= 2
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift LabelEncoder: {reason}"))
}

struct Table {
    key_type: DataType,
    value_type: DataType,
    canonical_float: bool,
    rows: Vec<[i32; 4]>,
}

pub(super) fn words(value: u64) -> [i32; 2] {
    [value as i32, (value >> 32) as i32]
}

impl Table {
    fn parse(node: &Node, opset: u64) -> Result<Self> {
        let table = NumericTable::parse(node, opset)?;
        if !cfg!(target_endian = "little")
            || [table.key_dtype, table.output_dtype]
                .iter()
                .any(|dtype| !matches!(dtype.byte_size(), 2 | 4 | 8))
            || table.rows.len() >= (i32::MAX / 4) as usize
        {
            return Err(failure(
                "use little-endian 16-, 32-, or 64-bit numeric tensors and a GPU-indexable dictionary",
            ));
        }
        let mut rows: Vec<_> = table
            .rows
            .into_iter()
            .map(|(key, value)| {
                let [key_low, key_high] = words(key);
                let [value_low, value_high] = words(value);
                [key_low, key_high, value_low, value_high]
            })
            .collect();
        let [low, high] = words(table.fallback);
        rows.push([0, 0, low, high]);
        Ok(Self {
            key_type: table.key_dtype,
            value_type: table.output_dtype,
            canonical_float: table.canonical_float,
            rows,
        })
    }
}

pub(super) fn admit(node: &Node, opset: u64, dtypes: &[DataType]) -> Result<()> {
    let table = Table::parse(node, opset)?;
    if dtypes != [table.key_type] {
        return Err(failure(format_args!(
            "keys require {:?} input, got {dtypes:?}",
            table.key_type
        )));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(LabelEncoder {
        table: Table::parse(node, opset)?,
        backend,
        cached: Mutex::new(None),
    }))
}

struct LabelEncoder {
    table: Table,
    backend: Arc<Backend>,
    cached: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for LabelEncoder {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(failure("bind one input and one output"));
        };
        if input.is_absent()
            || output.is_absent()
            || input.dtype != self.table.key_type
            || output.dtype != self.table.value_type
            || input.shape != output.shape
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "bind dense host tensors matching the dictionary types and input shape",
            ));
        }
        let elements = input.validate()?;
        output.validate()?;
        if elements == 0 {
            return Ok(());
        }
        let elements = i32::try_from(elements)
            .ok()
            .filter(|&count| count <= i32::MAX / 4)
            .ok_or_else(|| failure("input element count exceeds the GPU indexing range"))?;
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(count, _)| *count != elements) {
            let mode = match (self.table.canonical_float, self.table.key_type) {
                (true, DataType::Float64) => KeyMode::CanonicalDouble,
                (true, _) => KeyMode::CanonicalFloat,
                _ => KeyMode::Raw,
            };
            let mut builder = Builder::new(&self.backend.builder_api)?;
            let packed_keys = self.table.key_type == DataType::Int16;
            let packed_values = self.table.value_type == DataType::Int16;
            let packed_elements = (elements + 1) / 2;
            let key_words = self.table.key_type.storage_bytes(1).div_ceil(4) as i32;
            let value_words = self.table.value_type.storage_bytes(1).div_ceil(4) as i32;
            let input = builder.word_input([
                1,
                1,
                if packed_keys {
                    packed_elements
                } else {
                    elements
                },
                key_words,
            ])?;
            let keys = if packed_keys {
                builder.named_word_shader(
                    [(c"source", input)],
                    [1, 1, elements, 1],
                    None,
                    UNPACK_KEYS,
                )?
            } else {
                input
            };
            let values =
                numeric_lookup::emit(&mut builder, keys, value_words, mode, &self.table.rows)?;
            let result = if packed_values {
                builder.named_word_shader(
                    [(c"source", values)],
                    [1, 1, packed_elements, 1],
                    None,
                    PACK_VALUES,
                )?
            } else {
                values
            };
            let handle = builder.finish(&[result])?;
            *cached = Some((
                elements,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cached
            .as_ref()
            .ok_or_else(|| failure("compiled GPU graph is missing"))?;
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        let output_bytes = output.byte_size();
        super::cast::validate_disjoint_buffers(
            "LabelEncoder",
            source,
            input.byte_size(),
            destination,
            output_bytes,
        )?;
        let mut error = [0; 1024];
        // SAFETY: these are validated, nonempty dense host bindings. The adapter
        // stages partial words, and the graph finishes before the buffers are released.
        unsafe {
            let bytes = std::slice::from_raw_parts(source, input.byte_size());
            with_word_buffers(bytes, destination, output_bytes, |src, dst| {
                let code = graph.handle.run(&[src.cast()], &[dst.cast()], &mut error);
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute LabelEncoder", &error))
                }
            })
        }
    }
}

const UNPACK_KEYS: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) return;
  uint pair = ucl::Reinterpret<int, uint>(args.source.Read(x / 2, 0, 0, 0).x);
  uint bits = (pair >> ucl::Convert<uint>(16 * (x % 2))) & 0xffffu;
  int4 result = ucl::Init<int4>(0);
  result.x = ucl::Reinterpret<uint, int>(bits);
  args.output.Write(result, x, 0, 0, 0);
}
"#;

const PACK_VALUES: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) return;
  int low = 2 * x;
  int high = low + 1;
  uint pair = ucl::Reinterpret<int, uint>(args.source.Read(low, 0, 0, 0).x) & 0xffffu;
  if (high < args.source.Width()) {
    pair |= ucl::Reinterpret<int, uint>(args.source.Read(high, 0, 0, 0).x) << 16u;
  }
  int4 result = ucl::Init<int4>(0);
  result.x = ucl::Reinterpret<uint, int>(pair);
  args.output.Write(result, x, 0, 0, 0);
}
"#;
