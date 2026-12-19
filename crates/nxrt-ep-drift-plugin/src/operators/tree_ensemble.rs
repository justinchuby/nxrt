use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ep_ops::tree_ensemble::PostTransform;
use nxrt_ep_ops::tree_ensemble::device::{DeviceForest, Geometry, TRAVERSAL};
use nxrt_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Builder, word_grid},
    score_shader::{PROBIT_CLEANUP, probit_header},
};

#[path = "tree_ensemble/wide.rs"]
mod wide;

pub(super) fn matches(node: &Node) -> bool {
    node.domain() == "ai.onnx.ml" && node.op_type == "TreeEnsemble"
}

fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift TreeEnsemble: {detail}"))
}

fn parse(node: &Node, opset: u64) -> Result<(DeviceForest, bool)> {
    if opset != 5 || !node.overload.is_empty() || !cfg!(target_endian = "little") {
        return Err(error(
            "use the standard ML TreeEnsemble at opset 5 on a little-endian host",
        ));
    }
    let mut forest = DeviceForest::parse(node)?;
    if forest.geometry().dtype() == DataType::Float16 {
        return Err(error(
            "ML Drift tree traversal requires Float32 or Float64; select an EP with Float16 traversal",
        ));
    }
    let wide_average = match forest.try_prescale_exact_average() {
        Ok(()) => false,
        Err(_) if forest.geometry().dtype() == DataType::Float32 => true,
        Err(error) => return Err(error),
    };
    Ok((forest, wide_average))
}

fn extent(count: usize) -> Result<i32> {
    i32::try_from(count)
        .ok()
        .filter(|&n| n <= i32::MAX - 3)
        .ok_or_else(|| error("dense tree buffers exceed GPU indexing limits; reduce the batch or split the ensemble"))
}

fn word_count(rows: usize, columns: usize, dtype: DataType) -> Result<i32> {
    extent(
        rows.checked_mul(columns)
            .and_then(|elements| elements.checked_mul(dtype.byte_size() / 4))
            .ok_or_else(|| {
                error("tree buffer dimensions overflow; reduce the batch or split the ensemble")
            })?,
    )
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let (forest, _) = parse(node, opset)?;
    let geometry = forest.geometry();
    geometry.admit(shapes, dtypes)?;
    if let [shape] = shapes
        && let [batch, features] = shape.as_slice()
        && let Some(rows) = batch.as_static()
    {
        word_count(rows, geometry.targets(), geometry.dtype())?;
        if let Some(width) = features.as_static() {
            word_count(rows, width, geometry.dtype())?;
        }
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let (forest, wide_average) = parse(node, opset)?;
    let words = if wide_average {
        forest.encode_wide_average_words()?
    } else {
        forest.encode_words()?
    };
    let table_words = extent(words.len())?;
    Ok(Box::new(Traversal {
        geometry: forest.geometry(),
        transform: forest.post_transform(),
        wide_average,
        table_words,
        table: words.into_iter().map(|word| word as i32).collect(),
        backend,
        cached: Mutex::new(None),
    }))
}

struct Traversal {
    geometry: Geometry,
    transform: PostTransform,
    wide_average: bool,
    table_words: i32,
    table: Vec<i32>,
    backend: Arc<Backend>,
    cached: Mutex<Option<([u64; 2], DeviceGraph)>>,
}

impl Traversal {
    fn compile(
        &self,
        input_words: i32,
        output_words: i32,
        features: u64,
        targets: u64,
    ) -> Result<DeviceGraph> {
        let grid = word_grid(output_words as usize);
        let rowwise = matches!(
            self.transform,
            PostTransform::Softmax | PostTransform::SoftmaxZero
        );
        let is_wide = self.geometry.dtype() == DataType::Float64;
        let source = if is_wide {
            wide::shader(grid, output_words, features, targets, self.transform)
        } else {
            f32_shader(
                grid,
                output_words,
                features,
                targets,
                rowwise,
                self.wide_average,
            )
        };
        let mut builder = Builder::new(&self.backend.builder_api)?;
        let data = builder.word_input([1, 1, 1, input_words.max(1)])?;
        let program = builder.word_constant([1, 1, 1, self.table_words], &self.table)?;
        let inputs = [(c"data", data), (c"program", program)];
        let flat = [1, 1, 1, output_words];
        let output = if rowwise && is_wide {
            let scores = builder.named_word_shader(inputs, flat, Some(grid), &source)?;
            let width = i32::try_from(targets)
                .map_err(|_| error("target count exceeds GPU indexing limits"))?;
            super::score_shader::wide::softmax(
                &mut builder,
                scores,
                output_words / 2,
                width,
                self.transform == PostTransform::SoftmaxZero,
            )?
        } else if rowwise {
            let scores = builder.named_shader_grid(inputs, flat, Some(grid), &source)?;
            let width = i32::try_from(targets)
                .map_err(|_| error("target count exceeds GPU indexing limits"))?;
            let rows = builder.reshape(scores, [1, 1, output_words / width, width])?;
            if self.transform == PostTransform::SoftmaxZero {
                super::score_shader::softmax_zero(&mut builder, rows)?
            } else {
                builder.softmax(rows)?
            }
        } else {
            builder.named_word_shader(inputs, flat, Some(grid), &source)?
        };
        Ok(DeviceGraph {
            handle: builder.finish(&[output])?,
            backend: Arc::clone(&self.backend),
        })
    }
}

fn f32_shader(
    [gx, gy, _]: [i32; 3],
    lanes: i32,
    features: u64,
    targets: u64,
    rowwise: bool,
    wide_average: bool,
) -> String {
    let (packed_type, packed_value) = if rowwise {
        ("float4", "result")
    } else {
        ("int4", "ucl::Reinterpret<float, int>(result)")
    };
    let probit = probit_header();
    let average = if wide_average {
        wide::average_macro()
    } else {
        String::new()
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  {probit}
  #define NXRT_TREE_WORD(i) ucl::Reinterpret<int, uint>(args.program.Read(0, 0, ucl::Convert<int>((i) / 4u))[(i) % 4u])
  #define NXRT_TREE_INPUT(i) args.data.Read(0, 0, ucl::Convert<int>((i) / 4u))[(i) % 4u]
  #define NXRT_TREE_FEATURE(i) ucl::Reinterpret<int, float>(NXRT_TREE_INPUT(row * {features}u + (i)))
  #define NXRT_TREE_REAL(lo, hi) ucl::Reinterpret<uint, float>(lo)
  #define NXRT_TREE_NAN(value) ((ucl::Reinterpret<float, uint>(value) & 0x7fffffffu) > 0x7f800000u)
  #define NXRT_TREE_VALUE float
  #define NXRT_TREE_MAX 3.402823466e+38f
  #define NXRT_TREE_REAL_WORDS 1u
  #define NXRT_TREE_EXP(value) exp(value)
  {average}
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= {gx} || y >= {gy}) return;
  int slice = (ucl::GetGlobalId<2>() * {gy} + y) * {gx} + x;
  if (slice >= args.output.Slices()) return;
  {packed_type} packed = ucl::Init<{packed_type}>(0);
  for (int j = 0; j < 4; ++j) {{
    int i = slice * 4 + j;
    if (i >= {lanes}) break;
    uint row = ucl::Reinterpret<int, uint>(i) / {targets}u;
    uint target = ucl::Reinterpret<int, uint>(i) % {targets}u;
    {TRAVERSAL}
    packed[j] = {packed_value};
  }}
  args.output.Write(packed, 0, 0, slice);
  #undef NXRT_TREE_WORD
  #undef NXRT_TREE_INPUT
  #undef NXRT_TREE_FEATURE
  #undef NXRT_TREE_REAL
  #undef NXRT_TREE_NAN
  #undef NXRT_TREE_VALUE
  #undef NXRT_TREE_MAX
  #undef NXRT_TREE_REAL_WORDS
  #undef NXRT_TREE_EXP
  #undef NXRT_TREE_AVERAGE
  {PROBIT_CLEANUP}
}}
"#,
    )
}

impl Kernel for Traversal {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(error("bind one input and one output"));
        };
        if !input.device.is_host_accessible() {
            return Err(error("bind host-accessible buffers for the Drift graph"));
        }
        let [lanes, features, targets] = self.geometry.validate_io(input, output, input.device)?;
        if lanes == 0 {
            return Ok(());
        }
        let input_words = word_count(input.numel(), 1, input.dtype)?;
        let output_words = word_count(lanes as usize, 1, output.dtype)?;
        let key = [lanes, features];
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| error("compiled graph lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(shape, _)| *shape != key) {
            let graph = self.compile(input_words, output_words, features, targets)?;
            *cached = Some((key, graph));
        }
        let (_, graph) = cached
            .as_ref()
            .ok_or_else(|| error("compiled graph is missing"))?;
        let dummy = 0u32;
        let source = if input_words == 0 {
            &raw const dummy
        } else {
            input.data_ptr::<u32>()
        };
        let destination = output.data_ptr_mut::<u32>();
        let mut diagnostic_buffer = [0; 1024];
        // SAFETY: the aligned, disjoint buffers cover the exact compiled shapes.
        // With zero features, only constant trees are legal and a dummy word backs the input.
        let code = unsafe {
            graph.handle.run(
                &[source.cast()],
                &[destination.cast()],
                &mut diagnostic_buffer,
            )
        };
        if code != 0 {
            return Err(diagnostic("execute TreeEnsemble", &diagnostic_buffer));
        }
        Ok(())
    }
}
