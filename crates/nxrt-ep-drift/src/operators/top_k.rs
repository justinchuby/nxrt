use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape, squeeze::normalize_axes};

use mldrift_sys::v5 as ffi;

use super::{
    Backend, DeviceGraph, bhwc, diagnostic,
    region::builder::{Api, Builder, Value, word_grid},
    word_buffer::with_word_buffers,
};

enum KSource {
    Attribute(usize),
    Input,
}

pub(super) struct TopK {
    axis: usize,
    largest: bool,
    k: KSource,
    rank: usize,
}

// Scratch rows are vector-aligned, independently of logical K. The final
// merge masks partial value vectors and guards the second INT64 index pair.
fn split_slot_count(k: usize) -> Option<u32> {
    (4..=1024)
        .contains(&k)
        .then(|| (k as u32).next_power_of_two().max(64))
}

impl TopK {
    pub(crate) fn largest(&self) -> bool {
        self.largest
    }

    pub(crate) fn last_axis(&self) -> bool {
        self.axis + 1 == self.rank
    }

    fn direct_indices(&self, dtype: DataType, expected: &[usize], subgroups: bool) -> bool {
        cfg!(target_endian = "little")
            && dtype == DataType::Float32
            && self.last_axis()
            && nxrt_ir::checked_numel(expected).is_some_and(|n| n <= ((i32::MAX - 3) / 2) as usize)
            && subgroups
    }

    pub(super) fn parse(node: &Node, opset: u64, rank: usize) -> Option<Self> {
        if node.op_type != "TopK"
            || !node.is_default_domain()
            || opset == 0
            || !(1..=4).contains(&rank)
            || !matches!(node.outputs(), [Some(_), Some(_)])
            || !matches!(
                (opset < 10, node.inputs()),
                (true, [Some(_)]) | (false, [Some(_), Some(_)])
            )
        {
            return None;
        }
        let mut axis = -1;
        let mut largest = true;
        let mut k_attr = None;
        for (name, attr) in &node.attributes {
            let value = attr.as_int()?;
            match name.as_str() {
                "axis" => axis = value,
                "k" if opset < 10 => k_attr = usize::try_from(value).ok(),
                "largest" if opset >= 11 && matches!(value, 0 | 1) => largest = value == 1,
                "sorted" if opset >= 11 && matches!(value, 0 | 1) => {}
                _ => return None,
            }
        }
        let axis = normalize_axes(&[axis], rank).ok()?[0];
        let k = if opset < 10 {
            KSource::Attribute(k_attr.filter(|&k| k != 0)?)
        } else {
            KSource::Input
        };
        Some(Self {
            axis,
            largest,
            k,
            rank,
        })
    }

    pub(super) fn supports(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> bool {
        let ([shape, tail @ ..], [data, trailing @ ..]) = (shapes, dtypes) else {
            return false;
        };
        if shape.len() != self.rank
            || Self::storage(*data).is_none()
            || (data.is_int() && opset < 11)
            || nxrt_ir::topk::validate_bfloat16_opset(node, opset, *data).is_err()
        {
            return false;
        }
        match self.k {
            KSource::Input => {
                trailing == [DataType::Int64]
                    && matches!(tail, [k] if k.len() == 1 && k[0].as_static().is_none_or(|size| size == 1))
            }
            KSource::Attribute(k) => {
                tail.is_empty()
                    && trailing.is_empty()
                    && shape[self.axis]
                        .as_static()
                        .is_none_or(|extent| k <= extent)
            }
        }
    }

    fn storage(dtype: DataType) -> Option<i32> {
        Some(match dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            DataType::Int32 => 3,
            DataType::Uint32 => 4,
            DataType::Int64 => 5,
            DataType::Uint64 => 6,
            DataType::Int16 => 7,
            DataType::Uint16 => 8,
            DataType::Int8 => 9,
            DataType::Uint8 => 10,
            DataType::Float64 => 11,
            _ => return None,
        })
    }

    /// Re-rank one row of nonnegative, 32-bit-bounded TopK indices.
    /// The caller proves that each high word is zero.
    pub(crate) fn emit_index_row(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        channels: i32,
        k: i32,
    ) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
        use crate::drift::builder::{Scalar, Tensor};
        let output = Tensor::new([1, 1, 1, 2 * k], Scalar::I32)?;
        let invert = if self.largest { "" } else { "key = ~key;" };
        let source = format!(
            r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int idx = lane;
  uint key = 0u;
  if (lane < {channels}) {{
    key = uint(args.src.Read(0, 0, lane / 2)[2 * (lane % 2)]);
    {invert}
  }}
  {SORT_BLOCK}
  int slice = lane % 16;
  int a = simd_shuffle(idx, ushort(31 - slice * 2));
  int b = simd_shuffle(idx, ushort(30 - slice * 2));
  if (lane * 2 >= {k}) return;
  if (lane * 2 + 1 >= {k}) b = 0;
  int va = args.src.Read(0, 0, a / 2)[2 * (a % 2)];
  int vb = args.src.Read(0, 0, b / 2)[2 * (b % 2)];
  args.values.Write(int4(va, 0, vb, 0), 0, 0, lane);
  args.indices.Write(int4(a, 0, b, 0), 0, 0, lane);
}}
"#
        );
        // SAFETY: each lane writes a disjoint pair of packed INT64s.
        // Valid indices precede padding under the key/index order.
        let pair = unsafe {
            builder.shader(
                &source,
                &[(c"src", input)],
                &[(c"values", output), (c"indices", output)],
                Some([32, 1, 1]),
                Some([32, 1, 1]),
            )
        }?;
        Ok((pair[0].clone(), pair[1].clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        shape: &[usize],
        k: Option<i64>,
        expected: &[usize],
        constant_tail_start: Option<usize>,
        subgroup: bool,
    ) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
        use crate::drift::builder::{Scalar, Tensor};
        let invalid = || {
            EpError::KernelFailed("whole-graph TopK requires a positive constant K, last axis, and matching output shapes".into())
        };
        let requested = match self.k {
            KSource::Attribute(k) => Some(k),
            KSource::Input => k.and_then(|k| usize::try_from(k).ok()),
        }
        .ok_or_else(invalid)?;
        let [b, h, w, channels] = input.shape();
        if !self.last_axis()
            || shape.len() != self.rank
            || !(1..=channels as usize).contains(&requested)
            || requested > i32::MAX as usize / 2
        {
            return Err(invalid());
        }
        let mut result_shape = shape.to_vec();
        result_shape[self.axis] = requested;
        if result_shape != expected {
            return Err(invalid());
        }
        let k = requested as i32;
        let values = Tensor::new([b, h, w, k], Scalar::F32)?;
        let indices = Tensor::new([b, h, w, k * 2], Scalar::I32)?;
        if subgroup
            && [b, h, w] == [1; 3]
            && channels == 256
            && requested <= 16
            && constant_tail_start.is_none()
            && builder.supports_x_workgroup(32)?
        {
            let source = subgroup_selection_source(self.largest, k);
            // SAFETY: one 32-lane subgroup covers all 256 channels. Lane 0
            // writes each bounded slice, with the same i64 layout as below.
            let pair = unsafe {
                builder.shader(
                    &source,
                    &[(c"src", input)],
                    &[(c"values", values), (c"indices", indices)],
                    Some([32, 1, 1]),
                    Some([32, 1, 1]),
                )
            }?;
            return Ok((pair[0].clone(), pair[1].clone()));
        }
        const SORT_THREADS: u32 = 128;
        let eff_channels = constant_tail_start.map_or(channels, |start| {
            (start as i32).saturating_add(k).min(channels)
        });
        if subgroup
            && b == 1
            && h == 1
            && w <= 16
            && eff_channels >= 4096
            && let Some(slot_k) = split_slot_count(requested)
            && constant_tail_start.is_none_or(|start| start >= 64)
            && builder.supports_x_workgroup(SORT_THREADS)?
        {
            // One subgroup holds 32 ranks. Double the number of independent
            // blocks at half the old slot count so both scratch stages stay
            // within the same byte budget. Leave headroom for rounding the
            // last span to a multiple of 32 with signed shader indices.
            let short_batch = w <= 4 && slot_k == 64 && eff_channels >= 65_536;
            let lane_sort = short_batch && k <= 32 && eff_channels <= i32::MAX / 2;
            let (threads, slot_k, target_splits) = if lane_sort {
                (32, 32, 256)
            } else if w == 1 || short_batch {
                (
                    SORT_THREADS,
                    slot_k,
                    if eff_channels >= 65_536 { 128 } else { 64 },
                )
            } else {
                (SORT_THREADS, slot_k, 16)
            };
            let max_splits = (eff_channels as u32) / (slot_k * 2);
            let splits = target_splits.min(max_splits);
            // Wide blocks can use a lane per rank for the register merge
            // without increasing the number of partials or dispatches.
            const WIDE_THREADS: u32 = 512;
            let threads = if slot_k >= WIDE_THREADS && builder.supports_x_workgroup(WIDE_THREADS)? {
                WIDE_THREADS
            } else {
                threads
            };
            if splits >= 2
                && (w as u32)
                    .checked_mul(splits)
                    .is_some_and(|wg| wg <= u32::MAX / threads)
            {
                let (stage1, stage2_opt, stage_final) = if lane_sort {
                    let mid_splits = 16;
                    let (first, middle, last) =
                        subgroup_tree(self.largest, k, eff_channels, splits, mid_splits);
                    (first, Some((mid_splits, middle)), last)
                } else if splits >= 32 {
                    // 3-stage tree reduction (splits -> mid_splits -> 1) cuts
                    // single-workgroup sequential merges by ~4-6x at 768K..1M.
                    let mid_splits = 8u32;
                    let (s1, smid, sfin) = workgroup_tree_topk_sources(
                        self.largest,
                        k,
                        eff_channels,
                        slot_k,
                        splits,
                        mid_splits,
                        threads,
                    );
                    (s1, Some((mid_splits, smid)), sfin)
                } else {
                    let (s1, s2) = workgroup_split_topk_sources(
                        self.largest,
                        k,
                        eff_channels,
                        slot_k,
                        splits,
                        threads,
                    );
                    (s1, None, s2)
                };
                let part_desc = Tensor::new([1, splits as i32, w, slot_k as i32], Scalar::I32)?;
                // SAFETY: each (row, split) workgroup owns a disjoint 4-aligned slice
                // of `src` and writes sorted keys and global indices for at least the first K ranks.
                let partials = unsafe {
                    builder.shader(
                        &stage1,
                        &[(c"src", input)],
                        &[(c"part_keys", part_desc), (c"part_idx", part_desc)],
                        Some([w as u32 * splits * threads, 1, 1]),
                        Some([threads, 1, 1]),
                    )
                }?;
                let (final_keys, final_idx) = if let Some((mid_splits, smid)) = stage2_opt {
                    let mid_desc =
                        Tensor::new([1, mid_splits as i32, w, slot_k as i32], Scalar::I32)?;
                    // SAFETY: each mid-level workgroup merges a disjoint group of
                    // `splits / mid_splits` pre-sorted Stage-1 candidate blocks.
                    let mids = unsafe {
                        builder.shader(
                            &smid,
                            &[(c"part_keys", &partials[0]), (c"part_idx", &partials[1])],
                            &[(c"mid_keys", mid_desc), (c"mid_idx", mid_desc)],
                            Some([w as u32 * mid_splits * threads, 1, 1]),
                            Some([threads, 1, 1]),
                        )
                    }?;
                    (mids[0].clone(), mids[1].clone())
                } else {
                    (partials[0].clone(), partials[1].clone())
                };
                // SAFETY: one workgroup per row merges the pre-sorted candidate
                // blocks and writes exact tie-broken (values, indices).
                let pair = unsafe {
                    builder.shader(
                        &stage_final,
                        &[
                            (c"src", input),
                            (c"part_keys", &final_keys),
                            (c"part_idx", &final_idx),
                        ],
                        &[(c"values", values), (c"indices", indices)],
                        Some([w as u32 * threads, 1, 1]),
                        Some([threads, 1, 1]),
                    )
                }?;
                return Ok((pair[0].clone(), pair[1].clone()));
            }
        }
        if subgroup
            && b == 1
            && channels >= 512
            && (w as u32) <= u32::MAX / SORT_THREADS
            && requested >= 64
            && (channels <= 2048 || requested <= 1024)
            && constant_tail_start.is_none_or(|start| start >= 64)
            && builder.supports_x_workgroup(SORT_THREADS)?
        {
            let threads = if (1024..=2048).contains(&channels)
                && (w as u32) <= u32::MAX / 512
                && builder.supports_x_workgroup(512)?
            {
                512
            } else {
                SORT_THREADS
            };
            let source = if channels <= 2048 {
                workgroup_selection_source(
                    self.largest,
                    k,
                    channels,
                    threads,
                    constant_tail_start.map(Tail::Materialized),
                )
            } else {
                workgroup_rolling_selection_source(
                    self.largest,
                    k,
                    channels,
                    threads,
                    constant_tail_start,
                )
            };
            // SAFETY: a group owns one output row. Pairing makes each sort
            // stage disjoint, and barriers separate read/write stages.
            let pair = unsafe {
                builder.shader(
                    &source,
                    &[(c"src", input)],
                    &[(c"values", values), (c"indices", indices)],
                    Some([w as u32 * threads, h as u32, 1]),
                    Some([threads, 1, 1]),
                )
            }?;
            return Ok((pair[0].clone(), pair[1].clone()));
        }
        // The selection shader computes i32 indices in registers. Write each
        // pair with a zero upper word to match the graph's INT64 storage.
        let mut source = selection_source(DataType::Float32, self.largest);
        if let Some(start) = constant_tail_start {
            // A constant suffix contributes at most one contender per rank.
            // Its earliest eligible index has the same key as the remaining
            // suffix and wins every tie against those later indices.
            source = source
                .replace(
                    "in_slice < args.src.Slices()",
                    &format!("in_slice <= {start} / 4"),
                )
                .replace(
                    "if (index < args.src.Channels()) {",
                    &format!(
                        "bool eligible = index <= {start};\n\
                         if (index == {start}) index = max(index, previous_index + 1);\n\
                         if (eligible && index < args.src.Channels()) {{"
                    ),
                );
        }
        let source = source.replace(
            "args.indices.Write(indices, x, y, out_slice, b);",
            r#"int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    low.x = indices.x;
    low.z = indices.y;
    high.x = indices.z;
    high.z = indices.w;
    args.indices.Write(low, x, y, out_slice * 2, b);
    if (out_slice * 2 + 1 < args.indices.Slices()) {
      args.indices.Write(high, x, y, out_slice * 2 + 1, b);
    }"#,
        );
        // SAFETY: the selection loops are bounded by the checked input and
        // output channel counts. Every thread owns one row in both outputs.
        let pair = unsafe {
            builder.shader(
                &source,
                &[(c"src", input)],
                &[(c"values", values), (c"indices", indices)],
                Some([w as u32 * b as u32, h as u32, 1]),
                None,
            )
        }?;
        Ok((pair[0].clone(), pair[1].clone()))
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(TopKKernel {
            backend,
            spec: self,
            graph: Mutex::new(None),
        })
    }
}

enum TopKProgram {
    NativeIndices(DeviceGraph),
    NarrowIndices(DeviceGraph),
}

type CompiledTopK = ((usize, i32, [i32; 4]), TopKProgram);

struct TopKKernel {
    backend: Arc<Backend>,
    spec: TopK,
    graph: Mutex<Option<CompiledTopK>>,
}

impl TopKKernel {
    fn compile_program(
        &self,
        shape: &[usize],
        dims: [i32; 4],
        dtype: DataType,
        k: usize,
        expected: &[usize],
    ) -> Result<TopKProgram> {
        use crate::drift::builder::{Scalar, Tensor};
        let api = &self.backend.builder_api;
        let graph = |handle| DeviceGraph {
            handle,
            backend: Arc::clone(&self.backend),
        };
        // Dynamic K is concrete here. Use the graph lowering for last-axis
        // FP32 so subgroup selection and split reductions serve standalone
        // sampling too. Each INT64 index occupies two little-endian words.
        if self
            .spec
            .direct_indices(dtype, expected, api.supports_subgroup())
        {
            let device = crate::drift::Device::open_device(api.primitive().clone(), 0)?;
            let mut builder = device.builder()?;
            let input = builder.input(Tensor::new(dims, Scalar::F32)?)?;
            let (values, indices) = self.spec.emit_graph(
                &mut builder,
                &input,
                shape,
                Some(k as i64),
                expected,
                None,
                true,
            )?;
            return Ok(TopKProgram::NativeIndices(graph(
                builder.compile_host(&[values, indices])?,
            )));
        }
        let handle = compile(
            api,
            dims,
            4 - self.spec.rank + self.spec.axis,
            k as i32,
            self.spec.largest,
            dtype,
        )?;
        Ok(TopKProgram::NarrowIndices(graph(handle)))
    }
}

impl Kernel for TopKKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let malformed = || {
            EpError::KernelFailed(
                "ML Drift TopK needs matching dense host floating-point or integer data and values, INT64 indices, and a one-element INT64 K for opset 10 or newer".into()
            )
        };
        let [values, indices] = outputs else {
            return Err(malformed());
        };
        let dense = |view: &TensorView| {
            view.device.is_host_accessible() && view.is_contiguous() && !view.is_absent()
        };
        let (input, requested) = match (&self.spec.k, inputs) {
            (KSource::Attribute(k), [input]) => (input, *k as i64),
            (KSource::Input, [input, k]) => {
                if k.dtype != DataType::Int64 || k.shape != [1] || !dense(k) {
                    return Err(malformed());
                }
                k.validate()?;
                // SAFETY: the validated K view contains one live INT64 element.
                (input, unsafe { k.data_ptr::<i64>().read_unaligned() })
            }
            _ => return Err(malformed()),
        };
        let storage = TopK::storage(input.dtype).ok_or_else(malformed)?;
        if input.shape.len() != self.spec.rank || !dense(input) {
            return Err(malformed());
        }
        let extent = input.shape[self.spec.axis];
        let k = usize::try_from(requested)
            .ok()
            .filter(|&k| (1..=extent).contains(&k))
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift TopK requires K in 1..={extent}, got {requested}"
                ))
            })?;
        let mut shape = input.shape.to_vec();
        shape[self.spec.axis] = k;
        let index_ptr = indices.data_ptr_mut::<i64>();
        if values.shape != shape
            || indices.shape != shape
            || values.dtype != input.dtype
            || indices.dtype != DataType::Int64
            || !values.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !values.is_contiguous()
            || !indices.is_contiguous()
            || values.is_absent()
            || indices.is_absent()
            || !index_ptr.is_aligned()
        {
            return Err(malformed());
        }
        input.validate()?;
        values.validate()?;
        indices.validate()?;
        if shape.contains(&0) {
            return Ok(());
        }

        let dims = bhwc(input.shape).ok_or_else(malformed)?;
        let key = (k, storage, dims);
        let mut compiled = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift TopK compiled graph lock is poisoned".into())
        })?;
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == key => graph,
            _ => {
                let program = self.compile_program(input.shape, dims, input.dtype, k, &shape)?;
                &compiled.insert((key, program)).1
            }
        };

        let mut staged = Vec::new();
        let (graph, index_output) = match graph {
            TopKProgram::NativeIndices(graph) => (graph, index_ptr.cast::<std::ffi::c_void>()),
            TopKProgram::NarrowIndices(graph) => {
                staged.resize(shape.iter().product(), 0i32);
                (graph, staged.as_mut_ptr().cast())
            }
        };
        let mut error = [0; 1024];
        // SAFETY: validation established the live, disjoint dense ports and lengths.
        // Word staging pads the final odd FP16/BF16 element without changing its bits.
        unsafe {
            let source = std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size());
            with_word_buffers(
                source,
                values.data_ptr_mut::<u8>(),
                values.byte_size(),
                |src, dst| {
                    let status =
                        graph
                            .handle
                            .run(&[src.cast()], &[dst.cast(), index_output], &mut error);
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute TopK", &error))
                    }
                },
            )?;
            if !staged.is_empty() {
                let indices = std::slice::from_raw_parts_mut(index_ptr, staged.len());
                for (slot, index) in indices.iter_mut().zip(staged) {
                    *slot = i64::from(index);
                }
            }
        }
        Ok(())
    }
}

const PACK_START: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= args.grid_x || gy >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + gy) * args.grid_x + gx;
  if (slice >= args.output.Slices()) return;
  int4 result = args.output::zero_value;
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
"#;

const UNPACK: &str = r#"
    int word = index / args.per_word;
    uint bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint mask = (1u << ucl::Convert<uint>(args.value_bits)) - 1u;
    uint shift = ucl::Convert<uint>(args.value_bits * (index % args.per_word));
    result[lane] = ucl::Convert<int>((bits >> shift) & mask);
"#;

const PACK: &str = r#"
    uint bits = 0u;
    for (int part = 0; part < args.per_word; ++part) {
      int element = index * args.per_word + part;
      if (element < args.elements) {
        int payload = args.src.Read(0, 0, element / 4)[element % 4];
        bits |= ucl::Convert<uint>(payload) << ucl::Convert<uint>(args.value_bits * part);
      }
    }
    result[lane] = ucl::Reinterpret<uint, int>(bits);
"#;

const PACK_FINISH: &str = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const SELECT_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int x = linear / args.src.Batch();
  int b = linear % args.src.Batch();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  uint previous_key = 0u;
  uint previous_low = 0u;
  int previous_index = -1;
  for (int out_slice = 0; out_slice < args.values.Slices(); ++out_slice) {
    args.values::type values = args.values::zero_value;
    args.indices::type indices;
"#;

const SELECT_LANES: &str = r#"
    for (int lane = 0; lane < 4; ++lane) {
      indices[lane] = 0;
      if (out_slice * 4 + lane < args.values.Channels()) {
        uint best_key = 0u;
        uint best_low = 0u;
        int best_index = -1;
        uint best_payload = 0u;
"#;

const SELECT_READ: &str = r#"
        for (int in_slice = 0; in_slice < args.src.Slices(); ++in_slice) {
          args.src::type source_lanes = args.src.Read(x, y, in_slice, b);
"#;

const SELECT_CANDIDATE: &str = r#"
          for (int in_lane = 0; in_lane < 4; ++in_lane) {
            int index = in_slice * 4 + in_lane;
            if (index < args.src.Channels()) {
"#;

const WIDE_KEY: &str = r#"
              uint upper_payload = ucl::Reinterpret<int, uint>(source_upper[in_lane]);
              uint key = upper_payload;
              uint low = payload;
"#;

const DOUBLE_KEY: &str = r#"
              uint magnitude = upper_payload & 0x7fffffffu;
              uint infinity = ucl::Convert<uint>(args.infinity_payload);
              bool nan = magnitude > infinity || (magnitude == infinity && payload != 0u);
              bool zero = magnitude == 0u && payload == 0u;
              bool negative = !zero && (upper_payload & 0x80000000u) != 0u;
              key = negative ? ~upper_payload : magnitude ^ 0x80000000u;
              if (negative) low = ~low;
"#;

const NARROW_FLOAT_KEY: &str = r#"
              uint magnitude = payload & 32767u;
              uint order_bits = magnitude == 0u ? 0u : payload << 16u;
"#;

const FLOAT_ORDER: &str = r#"
              key = order_bits ^ 0x80000000u;
              if ((order_bits & 0x80000000u) != 0u) key = ~order_bits;
"#;

const SELECT_WINNER: &str = r#"
              bool after_previous = previous_index < 0 || key < previous_key ||
                  (key == previous_key && (low < previous_low ||
                      (low == previous_low && index > previous_index)));
              bool beats_best = best_index < 0 || key > best_key ||
                  (key == best_key && low > best_low);
              if (after_previous && beats_best) {
                best_key = key;
                best_low = low;
                best_index = index;
                best_payload = payload;
"#;

const SELECT_COMMIT: &str = r#"
              }
            }
          }
        }
        previous_key = best_key;
        previous_low = best_low;
        previous_index = best_index;
"#;

const SELECT_FINISH: &str = r#"
        indices[lane] = best_index;
      }
    }
    args.values.Write(values, x, y, out_slice, b);
    args.indices.Write(indices, x, y, out_slice, b);
"#;

fn compile(
    api: &Api,
    shape: [i32; 4],
    axis: usize,
    k: i32,
    largest: bool,
    dtype: DataType,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    let width = dtype.byte_size();
    let elements = shape.iter().product::<i32>();
    let output_elements = elements / shape[axis] * k;
    let scalar = if dtype == DataType::Float32 {
        ffi::NXRT_DRIFT_FFI_F32
    } else {
        ffi::NXRT_DRIFT_FFI_I32
    };
    let (input, upper) = match width {
        1 | 2 => {
            let words = (elements as usize * width).div_ceil(4) as i32;
            let input = builder.word_input([1, 1, 1, words])?;
            let unpacked = payloads(&mut builder, input, elements, width, true)?;
            (builder.reshape(unpacked, shape)?, None)
        }
        8 => {
            let input = builder.word_input([1, 1, 1, elements * 2])?;
            let pairs = builder.reshape(input, [1, 1, elements, 2])?;
            let mut word = |lane| {
                let half =
                    builder.slice_value(pairs, [1, 1, elements, 1], [0, 0, 0, lane, 1, 1, 1, 1])?;
                builder.reshape(half, shape)
            };
            (word(0)?, Some(word(1)?))
        }
        _ if scalar == ffi::NXRT_DRIFT_FFI_F32 => (builder.float_input(shape)?, None),
        _ => (builder.word_input(shape)?, None),
    };
    let mut perm = [0, 1, 2, 3];
    perm.swap(axis, 3);
    let transpose = |builder: &mut Builder<'_>, value: Value| {
        if axis == 3 {
            Ok(value)
        } else {
            let shape = value.shape();
            builder.transpose(value, perm, perm.map(|dim| shape[dim as usize]))
        }
    };
    let source = transpose(&mut builder, input)?;
    let [b, h, w, _] = source.shape();
    let selected = [b, h, w, k];
    let descriptor = |name: &'static std::ffi::CStr, scalar| ffi::NxrtDriftShaderOutputV1 {
        name: name.as_ptr(),
        tensor: ffi::NxrtDriftTensorDesc {
            bhwc: selected,
            scalar,
        },
    };
    let mut inputs = vec![(c"src", source)];
    let mut outputs = vec![
        descriptor(c"values", scalar),
        descriptor(c"indices", ffi::NXRT_DRIFT_FFI_I32),
    ];
    if let Some(upper) = upper {
        inputs.push((c"src_upper", transpose(&mut builder, upper)?));
        outputs.push(descriptor(c"upper", ffi::NXRT_DRIFT_FFI_I32));
    }
    let shader = selection_source(dtype, largest);
    let result = builder.shader(&inputs, &outputs, Some([w * b, h, 1]), [0; 3], &shader)?;
    let [values, indices, rest @ ..] = result.as_slice() else {
        return Err(EpError::KernelFailed(
            "ML Drift TopK shader must emit values and indices".into(),
        ));
    };
    let values = transpose(&mut builder, *values)?;
    let indices = transpose(&mut builder, *indices)?;
    let values = if width < 4 {
        let flat = builder.reshape(values, [1, 1, 1, output_elements])?;
        payloads(&mut builder, flat, output_elements, width, false)?
    } else if let [upper] = rest {
        let upper = transpose(&mut builder, *upper)?;
        let low = builder.reshape(values, [1, 1, output_elements, 1])?;
        let high = builder.reshape(upper, [1, 1, output_elements, 1])?;
        let words = builder.concat(&[low, high], [1, 1, output_elements, 2], 3)?;
        builder.reshape(words, [1, 1, 1, output_elements * 2])?
    } else {
        values
    };
    builder.finish(&[values, indices])
}

fn payloads(
    builder: &mut Builder<'_>,
    input: Value,
    elements: i32,
    bytes: usize,
    expand: bool,
) -> Result<Value> {
    let per_word = 4 / bytes;
    let lanes = if expand {
        elements
    } else {
        (elements as usize).div_ceil(per_word) as i32
    };
    let grid = word_grid(lanes as usize);
    let source = [PACK_START, if expand { UNPACK } else { PACK }, PACK_FINISH]
        .concat()
        .replace("args.grid_x", &grid[0].to_string())
        .replace("args.grid_y", &grid[1].to_string())
        .replace("args.per_word", &per_word.to_string())
        .replace("args.elements", &elements.to_string())
        .replace("args.value_bits", &(bytes * 8).to_string());
    builder.named_word_shader([(c"src", input)], [1, 1, 1, lanes], Some(grid), &source)
}

// Ascending by key, descending by index. Padding loses even to a real
// zero key because it has the largest index.
const SORT_BLOCK: &str = r#"
    for (int width = 2; width <= 32; width *= 2) {
      for (int stride = width / 2; stride > 0; stride /= 2) {
        uint other = simd_shuffle(key, ushort(lane ^ stride));
        int id = simd_shuffle(idx, ushort(lane ^ stride));
        bool prefer_max = ((lane & stride) != 0) != ((lane & width) != 0);
        if ((other > key || (other == key && id < idx)) == prefer_max) {
          key = other;
          idx = id;
        }
      }
    }
"#;

// One candidate per lane. Each block contributes an ascending sequence
// against the descending running winners, forming a bitonic merge.
fn subgroup_tree(
    largest: bool,
    k: i32,
    channels: i32,
    splits: u32,
    mid: u32,
) -> (String, String, String) {
    debug_assert!(splits.is_multiple_of(mid) && (1..=32).contains(&k));
    let invert = if largest { "" } else { "key = ~key;" };
    let span = (channels as u32).div_ceil(splits * 32) * 32;
    // Sort three candidates per lane and retain the best excluded pair.
    // If any excluded pair can enter the first k ranks, revisit the input
    // without the three already merged. No assumption about score skew.
    let read = format!(
        r#"
    idx = base + lane;
    key = 0u;
    if (idx < {channels}) {{
      float val = args.src.Read(x, 0, idx / 4)[lane % 4];
      uint order_bits = ucl::Reinterpret<float, uint>(val);
      {FLOAT_ORDER}
      {invert}
    }} else {{
      idx = {channels};
    }}"#
    );
    let first = format!(
        r#"
  int start = group * {span};
  int end = min(start + {span}, {channels});
  uint4 ranks = uint4(0u);
  int4 positions = int4({channels});
  for (int base = start; base < end; base += 32) {{
    uint key;
    int idx;
    {read}
    for (int i = 0; i < 4; ++i) {{
      if (key > ranks[i] || (key == ranks[i] && idx < positions[i])) {{
        uint prev = ranks[i];
        int old = positions[i];
        ranks[i] = key;
        positions[i] = idx;
        key = prev;
        idx = old;
      }}
    }}
  }}
  for (int pass = 0; pass < 3 + {span} / 32; ++pass) {{
    uint threshold = simd_broadcast(best, {k} - 1);
    int last = simd_broadcast(winner, {k} - 1);
    int rank = min(pass, 3);
    uint key = ranks[rank];
    int idx = positions[rank];
    // The kth threshold only improves. Later ranks cannot win if this
    // one loses everywhere, including on a tie with an earlier index.
    if (!simd_any(key > threshold || (key == threshold && idx < last))) break;
    if (pass >= 3) {{
      int base = start + (pass - 3) * 32;
      if (base >= end) break;
      {read}
      if (any(positions.xyz == int3(idx))) {{
        idx = {channels};
        key = 0u;
      }}
      if (!simd_any(key > threshold || (key == threshold && idx < last))) continue;
    }}
    {SORT_BLOCK}
"#
    );
    // Subsequent stages read the sorted runs in reverse order. The compare
    // at distance 32 discards the losing half before sorting the winners.
    let merge = |blocks: u32| {
        format!(
            r#"
  for (int sp = group * {blocks}; sp < (group + 1) * {blocks}; ++sp) {{
    int rank = 31 - lane;
    uint key = ucl::Reinterpret<int, uint>(args.part_keys.Read(x, sp, rank / 4)[rank % 4]);
    int idx = args.part_idx.Read(x, sp, rank / 4)[rank % 4];
"#
        )
    };
    let stage = |groups: u32, load: &str, write: &str| {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int wg = ucl::GetGroupId<0>();
  int x = wg / {groups};
  int group = wg % {groups};
  uint best = 0u;
  int winner = {channels};
  {load}
    if (key > best || (key == best && idx < winner)) {{
      best = key;
      winner = idx;
    }}
    for (int stride = 16; stride > 0; stride /= 2) {{
      uint other = simd_shuffle(best, ushort(lane ^ stride));
      int id = simd_shuffle(winner, ushort(lane ^ stride));
      if ((other > best || (other == best && id < winner)) == ((lane & stride) == 0)) {{
        best = other;
        winner = id;
      }}
    }}
  }}
  int slice = lane % 8;
  int4 ids, keys;
  for (int j = 0; j < 4; ++j) {{
    ids[j] = simd_shuffle(winner, ushort(slice * 4 + j));
    keys[j] = ucl::Reinterpret<uint, int>(simd_shuffle(best, ushort(slice * 4 + j)));
  }}
  if (lane >= 8) return;
  {write}
}}
"#
        )
    };
    let partial = |port: &str| {
        format!(
            r#"
  args.{port}_keys.Write(keys, x, group, slice);
  args.{port}_idx.Write(ids, x, group, slice);"#
        )
    };
    let final_write = format!(
        r#"
  if (slice * 4 >= {k}) return;
  float4 vals = float4(0.0f);
  for (int j = 0; j < 4; ++j) {{
    if (slice * 4 + j < {k}) vals[j] = args.src.Read(x, 0, ids[j] / 4)[ids[j] % 4];
    else ids[j] = 0;
  }}
  args.values.Write(vals, x, 0, slice);
  args.indices.Write(int4(ids.x, 0, ids.y, 0), x, 0, slice * 2);
  if (slice * 2 + 1 < args.indices.Slices()) {{
    args.indices.Write(int4(ids.z, 0, ids.w, 0), x, 0, slice * 2 + 1);
  }}
"#
    );
    (
        stage(splits, &first, &partial("part")),
        stage(mid, &merge(splits / mid), &partial("mid")),
        stage(1, &merge(mid), &final_write),
    )
}

fn subgroup_selection_source(largest: bool, k: i32) -> String {
    let invert = if largest { "" } else { "key = ~key;" };
    let mut reduce = String::new();
    for distance in [16, 8, 4, 2, 1] {
        reduce.push_str(&format!(
            r#"
      uint other_key_{distance} = ucl::SubGroupShuffleDown(best_key, {distance}u);
      int other_index_{distance} = ucl::SubGroupShuffleDown(best_index, {distance}u);
      if (lane + {distance} < 32 &&
          (other_key_{distance} > best_key ||
           (other_key_{distance} == best_key && other_index_{distance} < best_index))) {{
        best_key = other_key_{distance};
        best_index = other_index_{distance};
      }}
"#
        ));
    }
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  uint keys[8];
  for (int group = 0; group < 2; ++group) {{
    float4 source = args.src.Read(0, 0, lane + group * 32);
    for (int part = 0; part < 4; ++part) {{
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(source[part]);
      {FLOAT_ORDER}
      {invert}
      keys[group * 4 + part] = key;
    }}
  }}
  uint previous_key = 0u;
  int previous_index = -1;
  for (int slice = 0; slice < args.values.Slices(); ++slice) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int out_lane = 0; out_lane < 4; ++out_lane) {{
      if (slice * 4 + out_lane >= {k}) break;
      uint best_key = 0u;
      int best_index = 256;
      for (int part = 0; part < 8; ++part) {{
        uint key = keys[part];
        int index = lane * 4 + part % 4 + part / 4 * 128;
        bool after_previous = previous_index < 0 || key < previous_key ||
            (key == previous_key && index > previous_index);
        if (after_previous && (key > best_key || (key == best_key && index < best_index))) {{
          best_key = key;
          best_index = index;
        }}
      }}
      {reduce}
      previous_key = ucl::SubGroupBroadcast(best_key, 0u);
      previous_index = ucl::SubGroupBroadcast(best_index, 0u);
      if (lane == 0) {{
        values[out_lane] = args.src.Read(0, 0, previous_index / 4)[previous_index % 4];
        if (out_lane < 2) low[out_lane * 2] = previous_index;
        else high[(out_lane - 2) * 2] = previous_index;
      }}
    }}
    if (lane == 0) {{
      args.values.Write(values, 0, 0, slice);
      args.indices.Write(low, 0, 0, slice * 2);
      if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, 0, 0, slice * 2 + 1);
    }}
  }}
}}
"#
    )
}

// Stream common bitonic stages directly into the final source. The key and
// original index travel together so ties select the smaller index in every pass.
// A block is aligned to 32 ranks. Only compare partners separated by
// at least 32 lanes via shared memory. Shorter distances never leave
// the subgroup, so key/index pairs can stay in registers until the
// next cross-subgroup pass. Starting at slot_k only merges two runs.
macro_rules! sort_block {
    ($offset:literal, $direction:literal, $first:literal) => {
        sort_block!($offset, $direction, $first, "{slot_k}")
    };
    ($offset:literal, $direction:literal, $first:literal, $limit:literal) => {
        concat!(
            "    for (int width = ",
            $first,
            r#"; width <= "#,
            $limit,
            r#"; width *= 2) {{
      for (int stride = width / 2; stride >= 32; stride /= 2) {{
        for (int pair = local; pair < "#,
            $limit,
            r#" / 2; pair += {threads}) {{
          int pos = pair + (pair / stride) * stride;
          int left = "#,
            $offset,
            r#"pos;
          int right = left + stride;
          uint a = keys[left];
          uint b = keys[right];
          int ia = indices[left];
          int ib = indices[right];
          bool right_wins = b > a || (b == a && ib < ia);
          bool descending = (pos & width) "#,
            $direction,
            r#" 0;
          if (right_wins == descending) {{
            keys[left] = b;
            keys[right] = a;
            indices[left] = ib;
            indices[right] = ia;
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
      for (int pos = local; pos < "#,
            $limit,
            r#"; pos += {threads}) {{
        int slot = "#,
            $offset,
            r#"pos;
        uint mine = keys[slot];
        int idx = indices[slot];
        for (int span = width == 32 ? 2 : width; span <= width; span *= 2) {{
          for (int step = min(16, span / 2); step > 0; step /= 2) {{
            uint other = simd_shuffle_xor(mine, ushort(step));
            int peer = simd_shuffle_xor(idx, ushort(step));
            bool wins = other > mine || (other == mine && peer < idx);
            bool want_best = ((pos & span) "#,
            $direction,
            r#" 0) == ((pos & step) == 0);
            if (wins == want_best) {{
              mine = other;
              idx = peer;
            }}
          }}
        }}
        keys[slot] = mine;
        indices[slot] = idx;
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}"#
        )
    };
}

macro_rules! rank_candidates {
    () => {
        r#"        uint key;
        uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
        {FLOAT_ORDER}
        {invert}
        int dst = {slot_k} + slice * 4 + lane;
        keys[dst] = valid ? key : 0u;
        indices[dst] = valid ? index : {channels};
        if (valid && (key > thresh_k || (key == thresh_k && index < thresh_i))) hit = 1;
      }}
    }}
    int sg_h = simd_max(hit);
    if (sg_lane == 0) tg_hit[sg] = sg_h;
    ucl::SyncThreads<WorkGroup, Local>();
    if (simd_max(sg_lane < {threads} / 32 ? tg_hit[sg_lane] : 0) == 0) {{
      ucl::SyncThreads<WorkGroup, Local>();
      continue;
    }}
"#
    };
}

macro_rules! keep_winners {
    () => {
        r#"    for (int j = local; j < {slot_k}; j += {threads}) {{
      uint a = keys[j];
      uint b = keys[{slot_k} + j];
      int ia = indices[j];
      int ib = indices[{slot_k} + j];
      if (b > a || (b == a && ib < ia)) {{
        keys[j] = b;
        indices[j] = ib;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();"#
    };
}

#[test]
fn rolling_and_tree_preserve_index_ties_and_workgroup_barriers() {
    for largest in [false, true] {
        let rolling = workgroup_rolling_selection_source(largest, 65, 32769, 128, None);
        let (first, middle, last) =
            workgroup_tree_topk_sources(largest, 65, 32769, 128, 32, 4, 128);
        for stage in [&rolling, &first, &middle, &last] {
            assert!(stage.contains("b == a && ib < ia"));
            assert!(stage.contains("for (int width = 128;"));
            assert!(stage.contains("simd_shuffle_xor"));
            assert!(stage.contains("ucl::SyncThreads<WorkGroup, Local>();"));
        }
        for stage in [rolling, first] {
            assert_eq!(stage.contains("key = ~key;"), !largest);
        }
    }
}

fn workgroup_rolling_selection_source(
    largest: bool,
    k: i32,
    channels: i32,
    threads: u32,
    constant_tail_start: Option<usize>,
) -> String {
    let slot_k = (k as u32).next_power_of_two().max(64);
    let buf_slots = slot_k * 2;
    let invert = if largest { "" } else { "key = ~key;" };
    let (prefix_setup, find_tail, read_index) = if let Some(tail) = constant_tail_start {
        let setup = format!(
            r#"
  threadgroup int ends[{threads} / 32];
  uint tail_payload = ucl::Reinterpret<float, uint>(args.src.Read(x, y, {tail} / 4)[{tail} % 4]);
  int prefix_end = 0;
  for (int slice = local; slice < args.src.Slices(); slice += {threads}) {{
    float4 payload = args.src.Read(x, y, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      if (index < {channels} && ucl::Reinterpret<float, uint>(payload[lane]) != tail_payload) {{
        prefix_end = max(prefix_end, index + 1);
      }}
    }}
  }}
  int lane_max = simd_max(prefix_end);
  if ((local & 31) == 0) ends[local / 32] = lane_max;
  ucl::SyncThreads<WorkGroup, Local>();
  int sub = local & 31;
  int limit = simd_max(sub < {threads} / 32 ? ends[sub] : 0);
"#
        );
        let find = format!(
            r#"
  uint key;
  uint order_bits = tail_payload;
  {FLOAT_ORDER}
  {invert}
  int kept = min(limit, {slot_k});
  int before_tail = 0;
  int end = kept;
  while (before_tail < end) {{
    int mid = (before_tail + end) / 2;
    if (keys[mid] >= key) before_tail = mid + 1;
    else end = mid;
  }}
"#
        );
        let read = format!(
            r#"
      int index;
      if (rank < before_tail) index = indices[rank];
      else if (rank < before_tail + {channels} - limit) index = limit + rank - before_tail;
      else index = indices[rank - ({channels} - limit)];
"#
        );
        (setup, find, read)
    } else {
        (
            format!("  int limit = {channels};\n"),
            String::new(),
            "int index = indices[rank];".to_owned(),
        )
    };
    shader_template!(
        buf_slots, threads, prefix_setup, slot_k, FLOAT_ORDER, invert, channels, k, find_tail,
        read_index;
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  {prefix_setup}
  // Load chunk 0 ([0..slot_k]) and bitonic-sort descending.
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    float4 payload = (slice * 4 < limit) ? args.src.Read(x, y, slice) : ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      bool valid = index < limit;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      keys[index] = valid ? key : 0u;
      indices[index] = valid ? index : {channels};
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (limit > 1) {{
    // The rest of a short first chunk already contains padding. If
    // another chunk follows, the merge needs all slot_k ranks sorted.
    int active = 32;
    while (active < min(limit, {slot_k})) active *= 2;
"#,
        sort_block!("", "==", "32", "active"),
        r#"
  }}
  // Stream each remaining slot_k chunk: sort ascending into [slot_k..2*slot_k],
  // then bitonic-merge top slot_k back into [0..slot_k] descending.
  threadgroup int tg_hit[{threads} / 32];
  int sg = local >> 5;
  int sg_lane = local & 31;
  for (int base = {slot_k}; base < limit; base += {slot_k}) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    int hit = 0;
    int base_slice = base / 4;
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int idx0 = base + slice * 4;
      float4 payload = (idx0 < limit) ? args.src.Read(x, y, base_slice + slice) : ucl::Init<float4>(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        int index = idx0 + lane;
        bool valid = index < limit;
"#,
        rank_candidates!(),
        sort_block!("{slot_k} + ", "!=", "32"),
        r#"
    // Bitonic merge step 1 (stride = slot_k): keep winners in [0..slot_k].
"#,
        keep_winners!(),
        r#"
    // Bitonic merge step 2: restore [0..slot_k] to descending order.
"#,
        sort_block!("", "==", "{slot_k}"),
        r#"
  }}
  {find_tail}
  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      {read_index}
      values[lane] = args.src.Read(x, y, index / 4)[index % 4];
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, y, slice);
    args.indices.Write(low, x, y, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, y, slice * 2 + 1);
  }}
}}
"#
    )
}

/// Two-stage parallel Split-TopK for large channel extents (`4K..262K`):
/// Stage 1 distributes `splits` workgroups per row across GPU cores, each
/// producing its sorted top-`slot_k` ordered keys and global indices.
/// Stage 2 merges the `splits` pre-sorted blocks with O(1) whole-block
/// threshold pruning and zero inner sorts.
fn workgroup_split_topk_sources(
    largest: bool,
    k: i32,
    channels: i32,
    slot_k: u32,
    splits: u32,
    threads: u32,
) -> (String, String) {
    let buf_slots = slot_k * 2;
    let invert = if largest { "" } else { "key = ~key;" };
    let total_slices = (channels + 3) / 4;
    let slices_per_split = (total_slices + splits as i32 - 1) / splits as i32;

    let stage1 = shader_template!(
        buf_slots, threads, splits, slices_per_split, total_slices, channels, slot_k,
        FLOAT_ORDER, invert, k;
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  threadgroup int tg_hit[{threads} / 32];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int sg_lane = local & 31;
  int wg = ucl::GetGlobalId<0>() / {threads};
  int x = wg / {splits};
  int sp = wg % {splits};
  if (x >= args.src.Width()) return;

  int s_start = sp * {slices_per_split};
  int s_end = min(s_start + {slices_per_split}, {total_slices});
  int c_start = s_start * 4;
  int c_end = min(s_end * 4, {channels});
  // After FLOAT_ORDER (and inversion for smallest), -inf for largest
  // and +inf for smallest have the same key. Equal keys are already
  // in ascending index order. A worse key (e.g. a NaN) forces a full sort.
  const uint masked = 0x007fffffu;
  int prefix_end = 0;
  // Load first slot_k elements from [c_start..c_end) and bitonic-sort descending.
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int idx0 = c_start + slice * 4;
    float4 payload = (idx0 < c_end) ? args.src.Read(x, 0, s_start + slice) : ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = idx0 + lane;
      bool valid = index < c_end;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      int dst = slice * 4 + lane;
      if ({slot_k} >= 512 && valid && key != masked)
        prefix_end = max(prefix_end, key < masked ? {slot_k} : dst + 1);
      keys[dst] = valid ? key : 0u;
      indices[dst] = valid ? index : {channels};
    }}
  }}
  // Only wide blocks amortize the subgroup vote. When the first
  // subgroup contains every unmasked key, leave the suffix in place.
  if ({slot_k} >= 512) {{
    int group_end = simd_max(prefix_end);
    if (sg_lane == 0) tg_hit[sg] = group_end;
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  int prefix = {slot_k} >= 512
      ? simd_max(sg_lane < {threads} / 32 ? tg_hit[sg_lane] : 0)
      : c_end - c_start;
  if (prefix > 1) {{
    int active = {slot_k} >= 512 && prefix <= 32 ? 32 : {slot_k};
"#,
        sort_block!("", "==", "32", "active"),
        r#"
  }} else if ({slot_k} >= 512) {{
    // Finish reading tg_hit before the next chunk reuses it.
    ucl::SyncThreads<WorkGroup, Local>();
  }}

  // Stream remaining slot_k chunks within [c_start..c_end).
  for (int base = c_start + {slot_k}; base < c_end; base += {slot_k}) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    int hit = 0;
    int base_slice = base / 4;
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int idx0 = base + slice * 4;
      float4 payload = (idx0 < c_end) ? args.src.Read(x, 0, base_slice + slice) : ucl::Init<float4>(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        int index = idx0 + lane;
        bool valid = index < c_end;
"#,
        rank_candidates!(),
        sort_block!("{slot_k} + ", "!=", "32"),
        "\n",
        keep_winners!(),
        "\n",
        sort_block!("", "==", "{slot_k}"),
        r#"
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv, iv;
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      kv[lane] = ucl::Reinterpret<uint, int>(keys[rank]);
      iv[lane] = indices[rank];
    }}
    args.part_keys.Write(kv, x, sp, slice);
    args.part_idx.Write(iv, x, sp, slice);
  }}
}}
"#
    );

    let stage2 = shader_template!(
        buf_slots, threads, slot_k, splits, k, channels;
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  if (x >= args.src.Width()) return;

  // Load split 0 (already sorted descending) into [0..slot_k].
  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv = args.part_keys.Read(x, 0, slice);
    int4 iv = args.part_idx.Read(x, 0, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      keys[rank] = ucl::Reinterpret<int, uint>(kv[lane]);
      indices[rank] = iv[lane];
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  for (int sp = 1; sp < {splits}; ++sp) {{
    // O(1) whole-block threshold check: split `sp` is pre-sorted descending,
    // so if its best element (rank 0) cannot beat our k-th element, skip it!
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    uint best_k = ucl::Reinterpret<int, uint>(args.part_keys.Read(x, sp, 0).x);
    int best_i = args.part_idx.Read(x, sp, 0).x;
    if (best_i >= {channels} || !(best_k > thresh_k || (best_k == thresh_k && best_i < thresh_i))) {{
      continue;
    }}
    // Load split `sp` reversed into [slot_k..2*slot_k] so it is ascending,
    // forming a valid bitonic sequence with descending [0..slot_k].
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int4 kv = args.part_keys.Read(x, sp, slice);
      int4 iv = args.part_idx.Read(x, sp, slice);
      for (int lane = 0; lane < 4; ++lane) {{
        int rank = slice * 4 + lane;
        int dst = {slot_k} + ({slot_k} - 1 - rank);
        keys[dst] = ucl::Reinterpret<int, uint>(kv[lane]);
        indices[dst] = iv[lane];
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    // Bitonic merge step 1 (stride = slot_k): keep winners in [0..slot_k].
"#,
        keep_winners!(),
        r#"
    // Bitonic merge step 2: restore [0..slot_k] to descending order.
"#,
        sort_block!("", "==", "{slot_k}"),
        r#"
  }}

  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      int index = indices[rank];
      values[lane] = args.src.Read(x, 0, index / 4)[index % 4];
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, 0, slice);
    args.indices.Write(low, x, 0, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, 0, slice * 2 + 1);
  }}
}}
"#
    );

    (stage1, stage2)
}

/// Three-stage tree Split-TopK for wide rows. Stage 1 uses up to 128
/// parallel workgroups per row.
/// Stage 2a reduces into `mid_splits` (8) sorted blocks in parallel, and
/// Stage 2b merges only `mid_splits` blocks into the final output.
fn workgroup_tree_topk_sources(
    largest: bool,
    k: i32,
    channels: i32,
    slot_k: u32,
    splits: u32,
    mid_splits: u32,
    threads: u32,
) -> (String, String, String) {
    let (stage1, _) = workgroup_split_topk_sources(largest, k, channels, slot_k, splits, threads);
    let (_, stage_final) =
        workgroup_split_topk_sources(largest, k, channels, slot_k, mid_splits, threads);
    let buf_slots = slot_k * 2;
    let per_mid = splits.div_ceil(mid_splits);
    let stage_mid = shader_template!(
        buf_slots, threads, mid_splits, per_mid, splits, slot_k, channels, k;
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{buf_slots}];
  threadgroup int indices[{buf_slots}];
  int local = ucl::GetLocalId<0>();
  int wg = ucl::GetGlobalId<0>() / {threads};
  int x = wg / {mid_splits};
  int m = wg % {mid_splits};
  int sp_start = m * {per_mid};
  int sp_end = min(sp_start + {per_mid}, {splits});

  if (sp_start >= sp_end) {{
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      args.mid_keys.Write(ucl::Init<int4>(0), x, m, slice);
      args.mid_idx.Write(ucl::Init<int4>({channels}), x, m, slice);
    }}
    return;
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv = args.part_keys.Read(x, sp_start, slice);
    int4 iv = args.part_idx.Read(x, sp_start, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      keys[rank] = ucl::Reinterpret<int, uint>(kv[lane]);
      indices[rank] = iv[lane];
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  for (int sp = sp_start + 1; sp < sp_end; ++sp) {{
    uint thresh_k = keys[{k} - 1];
    int thresh_i = indices[{k} - 1];
    uint best_k = ucl::Reinterpret<int, uint>(args.part_keys.Read(x, sp, 0).x);
    int best_i = args.part_idx.Read(x, sp, 0).x;
    if (best_i >= {channels} || !(best_k > thresh_k || (best_k == thresh_k && best_i < thresh_i))) {{
      continue;
    }}
    for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
      int4 kv = args.part_keys.Read(x, sp, slice);
      int4 iv = args.part_idx.Read(x, sp, slice);
      for (int lane = 0; lane < 4; ++lane) {{
        int rank = slice * 4 + lane;
        int dst = {slot_k} + ({slot_k} - 1 - rank);
        keys[dst] = ucl::Reinterpret<int, uint>(kv[lane]);
        indices[dst] = iv[lane];
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
"#,
        keep_winners!(),
        "\n",
        sort_block!("", "==", "{slot_k}"),
        r#"
  }}

  for (int slice = local; slice < {slot_k} / 4; slice += {threads}) {{
    int4 kv, iv;
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      kv[lane] = ucl::Reinterpret<uint, int>(keys[rank]);
      iv[lane] = indices[rank];
    }}
    args.mid_keys.Write(kv, x, m, slice);
    args.mid_idx.Write(iv, x, m, slice);
  }}
}}
"#
    );
    (stage1, stage_mid, stage_final)
}

pub(crate) fn emit_padded(
    builder: &mut crate::drift::builder::Builder,
    input: &crate::drift::builder::Value,
    channels: i32,
    k: i32,
    largest: bool,
    fill: u32,
    threads: u32,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};
    let [b, h, w, _] = input.shape();
    let source =
        workgroup_selection_source(largest, k, channels, threads, Some(Tail::FillBits(fill)));
    let values = Tensor::new([b, h, w, k], Scalar::F32)?;
    let indices = Tensor::new([b, h, w, k * 2], Scalar::I32)?;
    // SAFETY: one group per row. Only the physical prefix is read.
    // The merge synthesizes every rank in the logical constant suffix.
    let pair = unsafe {
        builder.shader(
            &source,
            &[(c"src", input)],
            &[(c"values", values), (c"indices", indices)],
            Some([w as u32 * threads, h as u32, 1]),
            Some([threads, 1, 1]),
        )
    }?;
    Ok((pair[0].clone(), pair[1].clone()))
}

#[derive(Clone, Copy)]
enum Tail {
    Materialized(usize),
    FillBits(u32),
}

fn workgroup_selection_source(
    largest: bool,
    k: i32,
    channels: i32,
    threads: u32,
    tail: Option<Tail>,
) -> String {
    let undo = if largest { "" } else { "^ 0xffffffffu" };
    let slots = (channels as u32).next_power_of_two();
    let invert = if largest { "" } else { "key = ~key;" };
    // Padded scores have a proven constant suffix. Compare raw bits to
    // discover whether the runtime mask extends that suffix into the prefix.
    let (load_suffix, track_prefix, merge_suffix, read_index) = if let Some(source) = tail {
        let payload = match source {
            Tail::Materialized(start) => format!(
                "ucl::Reinterpret<float, uint>(args.src.Read(x, y, {start} / 4)[{start} % 4])"
            ),
            Tail::FillBits(bits) => format!("{bits}u"),
        };
        let load = format!(
            r#"
  threadgroup int ends[{threads} / 32];
  uint tail_payload = {payload};
  int prefix_end = 0;
"#
        );
        let track = "if (index < args.src.Channels() && order_bits != tail_payload) prefix_end = max(prefix_end, index + 1);";
        let merge = format!(
            r#"
  int lane_max = simd_max(prefix_end);
  if ((local & 31) == 0) ends[local / 32] = lane_max;
  ucl::SyncThreads<WorkGroup, Local>();
  int sub = local & 31;
  int prefix = simd_max(sub < {threads} / 32 ? ends[sub] : 0);
  int sort_slots = 32;
  while (sort_slots < prefix) sort_slots *= 2;
  int base = sort_slots / 2;
  int spill = prefix - base;
  bool short_run = spill > 0 && spill <= 32 && {k} <= base;
  if (short_run) sort_slots = base;
  for (int index = prefix + local; index < sort_slots; index += {threads}) {{
    keys[index] = 0u;
    indices[index] = {channels};
  }}
  ucl::SyncThreads<WorkGroup, Local>();
"#
        );
        let read = format!(
            r#"
      int tail_count = {channels} - prefix;
      bool from_tail = rank >= before_tail && rank < before_tail + tail_count;
      int slot = rank < before_tail ? rank : max(0, rank - tail_count);
      if (short_run) slot = indices[base + slot];
      int index = short_run && slot >= base ? slot : indices[slot];
      if (from_tail) index = prefix + rank - before_tail;
      uint ordered = from_tail ? key : keys[slot];
"#
        );
        (load, track, merge, read)
    } else {
        (
            String::new(),
            "",
            format!("int sort_slots = {slots};"),
            "int index = indices[rank]; uint ordered = keys[rank];".to_owned(),
        )
    };
    // Every suffix index follows every prefix index on ties. Merge the
    // constant run at the first strictly worse key in the sorted prefix.
    let find_tail = if tail.is_some() {
        format!(
            r#"
  if (short_run) {{
    // Only the first K sorted entries can remain among the K winners.
    // The unsorted scores still have their original slot as index, so
    // the upper half of indices can store the K winning slots.
    for (int pos = local; pos < {k} + spill; pos += {threads}) {{
      bool extra = pos >= {k};
      int slot = extra ? base + pos - {k} : pos;
      uint score = keys[slot];
      int dst = pos;
      if (extra) {{
        dst = 0;
        int hi = {k};
        while (dst < hi) {{
          int mid = (dst + hi) / 2;
          if (keys[mid] >= score) dst = mid + 1;
          else hi = mid;
        }}
      }}
      for (int j = 0; j < spill; ++j) {{
        uint other = keys[base + j];
        // Every sorted slot precedes every extra on ties. Extras retain their order.
        dst += int(other > score || (other == score && base + j < slot));
      }}
      if (dst < {k}) {{
        indices[base + dst] = slot;
      }}
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  uint key;
  uint order_bits = tail_payload;
  {FLOAT_ORDER}
  {invert}
  int before_tail = 0;
  int end = min(prefix, {k});
  if (end > 0 && keys[short_run ? indices[base + end - 1] : end - 1] >= key) before_tail = end;
  while (before_tail < end) {{
    int mid = (before_tail + end) / 2;
    if (keys[short_run ? indices[base + mid] : mid] >= key) before_tail = mid + 1;
    else end = mid;
  }}
"#
        )
    } else {
        String::new()
    };
    // The constant suffix can shorten this sort at runtime.
    let slot_k = "sort_slots";
    shader_template!(
        slots, threads, load_suffix, FLOAT_ORDER, invert, channels, track_prefix,
        merge_suffix, slot_k, find_tail, k, read_index, undo;
        r#"
MAIN_FUNCTION($0) {{
  threadgroup uint keys[{slots}];
  threadgroup int indices[{slots}];
  int local = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<0>() / {threads};
  int y = ucl::GetGlobalId<1>();
  if (x >= args.src.Width() || y >= args.src.Height()) return;
  {load_suffix}
  for (int slice = local; slice < {slots} / 4; slice += {threads}) {{
    float4 payload = ucl::Init<float4>(0.0f);
    if (slice < args.src.Slices()) payload = args.src.Read(x, y, slice);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      uint key;
      uint order_bits = ucl::Reinterpret<float, uint>(payload[lane]);
      {FLOAT_ORDER}
      {invert}
      bool valid = index < {channels};
      {track_prefix}
      keys[index] = valid ? key : 0u;
      indices[index] = valid ? index : {channels};
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  {merge_suffix}
"#,
        sort_block!("", "==", "32"),
        r#"
  {find_tail}
  for (int slice = local; slice < args.values.Slices(); slice += {threads}) {{
    float4 values = ucl::Init<float4>(0.0f);
    int4 low = ucl::Init<int4>(0);
    int4 high = ucl::Init<int4>(0);
    for (int lane = 0; lane < 4; ++lane) {{
      int rank = slice * 4 + lane;
      if (rank >= {k}) break;
      {read_index}
      // Undo FLOAT_ORDER on the exact key already held in threadgroup memory.
      uint asc = ordered {undo};
      uint bits = (asc & 0x80000000u) != 0u ? asc ^ 0x80000000u : ~asc;
      values[lane] = ucl::Reinterpret<uint, float>(bits);
      if (lane < 2) low[lane * 2] = index;
      else high[(lane - 2) * 2] = index;
    }}
    args.values.Write(values, x, y, slice);
    args.indices.Write(low, x, y, slice * 2);
    if (slice * 2 + 1 < args.indices.Slices()) args.indices.Write(high, x, y, slice * 2 + 1);
  }}
}}
"#
    )
}

fn selection_source(dtype: DataType, largest: bool) -> String {
    let bytes = dtype.byte_size();
    let wide = bytes == 8;
    let fp32 = dtype == DataType::Float32;
    let fp64 = dtype == DataType::Float64;
    let infinity = match dtype {
        DataType::Float16 => 0x7c00,
        DataType::BFloat16 => 0x7f80,
        DataType::Float64 => 0x7ff00000,
        _ => 0,
    };
    let signed = matches!(
        dtype,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    );
    let mut code = String::from(SELECT_START);
    let wide_part = |code: &mut String, part| {
        if wide {
            code.push_str(part);
        }
    };
    wide_part(&mut code, "int4 upper_values = args.upper::zero_value;\n");
    code.push_str(SELECT_LANES);
    wide_part(&mut code, "uint best_upper_payload = 0u;\n");
    code.push_str(SELECT_READ);
    wide_part(
        &mut code,
        "int4 source_upper = args.src_upper.Read(x, y, in_slice, b);\n",
    );
    code.push_str(SELECT_CANDIDATE);
    code.push_str(if fp32 {
        "uint payload = ucl::Reinterpret<float, uint>(source_lanes[in_lane]);\n"
    } else {
        "uint payload = ucl::Reinterpret<int, uint>(source_lanes[in_lane]);\n"
    });
    code.push_str(if wide {
        WIDE_KEY
    } else {
        "uint key = payload;\nuint low = 0u;\n"
    });
    if fp64 {
        code.push_str(DOUBLE_KEY);
    } else if infinity != 0 {
        code.push_str(NARROW_FLOAT_KEY);
    } else if fp32 {
        code.push_str("uint order_bits = payload;\n");
    }
    if !fp64 && (fp32 || infinity != 0) {
        code.push_str(FLOAT_ORDER);
    } else if signed {
        let sign_mask = 1u32 << (bytes.min(4) * 8 - 1);
        code.push_str(&format!("key ^= 0x{sign_mask:08x}u;\n"));
    }
    if !largest {
        code.push_str("key = ~key;\n");
        wide_part(&mut code, "low = ~low;\n");
    }
    if fp64 {
        code.push_str("if (nan) { key = 0u; low = 0u; }\n");
    } else if infinity != 0 {
        code.push_str("if (magnitude > ucl::Convert<uint>(args.infinity_payload)) key = 0u;\n");
    }
    code.push_str(SELECT_WINNER);
    wide_part(&mut code, "best_upper_payload = upper_payload;\n");
    code.push_str(SELECT_COMMIT);
    code.push_str(if fp32 {
        "values[lane] = ucl::Reinterpret<uint, float>(best_payload);\n"
    } else {
        "values[lane] = ucl::Reinterpret<uint, int>(best_payload);\n"
    });
    wide_part(
        &mut code,
        "upper_values[lane] = ucl::Reinterpret<uint, int>(best_upper_payload);\n",
    );
    code.push_str(SELECT_FINISH);
    wide_part(
        &mut code,
        "args.upper.Write(upper_values, x, y, out_slice, b);\n",
    );
    code.push_str("  }\n}\n");
    code.replace("args.infinity_payload", &infinity.to_string())
}

pub(crate) const FLOAT_ORDER_SNIPPET: &str = FLOAT_ORDER;

/// Evaluate the private Softmax/TopK/normalization chain with one SIMD group per row.
pub(crate) fn emit_router(
    builder: &mut crate::drift::builder::Builder,
    scores: &crate::drift::builder::Value,
    channels: usize,
    k: usize,
    floor: f32,
) -> Result<Vec<crate::drift::builder::Value>> {
    use crate::drift::builder::{Scalar, Tensor};
    let [batch, height, rows, width] = scores.shape();
    if batch != 1 || height != 1 || rows <= 0 || width != channels as i32 {
        return Err(EpError::KernelFailed(
            "Drift router requires dense FP32 rows of expert scores".into(),
        ));
    }
    let groups = channels / 128;
    let parts = groups * 4;
    let floor = floor.to_bits();
    let decode_row = if rows == 1 {
        "int row_id = 0;"
    } else {
        "int row_id = ucl::GetGlobalId<1>(); if (row_id >= args.src.Width()) return;"
    };
    let code = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  {decode_row}
  float4 probs[{groups}];
  float largest = -INFINITY;
  for (int j = 0; j < {groups}; ++j) {{
    float4 x = args.src.Read(row_id, 0, lane + 32 * j);
    probs[j] = x;
    largest = max(largest, max(max(x.x, x.y), max(x.z, x.w)));
  }}
  largest = simd_max(largest);
  float sum = 0.0f;
  for (int j = 0; j < {groups}; ++j) {{
    probs[j] = exp(probs[j] - largest);
    sum += dot(probs[j], ucl::Init<float4>(1.0f));
  }}
  float inv = 1.0f / ucl::SubGroupReduceAdd(sum);
  for (int j = 0; j < {groups}; ++j) probs[j] *= inv;
  float chosen[{k}];
  int indices[{k}];
  int previous = -1;
  uint previous_key = 0u;
  for (int rank = 0; rank < {k}; ++rank) {{
    uint best = 0u;
    int id = {channels};
    for (int part = 0; part < {parts}; ++part) {{
      int index = (part / 4 * 32 + lane) * 4 + part % 4;
      float prob = probs[part / 4][part % 4];
      uint order_bits = ucl::Reinterpret<float, uint>(prob);
      uint key;
      {FLOAT_ORDER}
      if ((previous < 0 || key < previous_key || (key == previous_key && index > previous))
          && (key > best || (key == best && index < id))) {{
        best = key;
        id = index;
      }}
    }}
    uint group_best = simd_max(best);
    int winner = simd_min(best == group_best ? id : {channels});
    previous = winner;
    previous_key = group_best;
    uint bits = (group_best & 0x80000000u) != 0u ? group_best ^ 0x80000000u : ~group_best;
    chosen[rank] = ucl::Reinterpret<uint, float>(bits);
    indices[rank] = winner;
  }}
  if (lane == 0) {{
    float total = 0.0f;
    for (int j = 0; j < {k}; j += 4) {{
      float4 row = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
      total += dot(row, ucl::Init<float4>(1.0f));
    }}
    float denom = max(total, ucl::Reinterpret<uint, float>({floor}u));
    for (int j = 0; j < {k}; j += 4) {{
      float4 row = ucl::Init<float4>(chosen[j], chosen[j + 1], chosen[j + 2], chosen[j + 3]);
      float4 weights = row / denom;
      int4 low = ucl::Init<int4>(indices[j], 0, indices[j + 1], 0);
      int4 high = ucl::Init<int4>(indices[j + 2], 0, indices[j + 3], 0);
      args.weights.Write(weights, row_id, 0, j / 4);
      args.indices.Write(low, row_id, 0, j / 2);
      args.indices.Write(high, row_id, 0, j / 2 + 1);
    }}
  }}
}}
"#
    );
    // SAFETY: each subgroup covers one checked score row and writes only
    // that row. The indices use the existing INT64 wire layout.
    unsafe {
        builder.shader(
            &code,
            &[(c"src", scores)],
            &[
                (
                    c"weights",
                    Tensor::new([1, 1, rows, k as i32], Scalar::F32)?,
                ),
                (
                    c"indices",
                    Tensor::new([1, 1, rows, k as i32 * 2], Scalar::I32)?,
                ),
            ],
            Some([32, rows as u32, 1]),
            Some([32, 1, 1]),
        )
    }
}

#[cfg(test)]
mod runtime_tests {
    use super::*;

    #[test]
    fn direct_indices_require_supported_layout_and_addressable_pairs() {
        let mut op = TopK {
            axis: 1,
            rank: 2,
            k: KSource::Input,
            largest: true,
        };
        let eligible = |shape: &[usize]| op.direct_indices(DataType::Float32, shape, true);
        assert_eq!(eligible(&[3, 100]), cfg!(target_endian = "little"));
        assert!(!eligible(&[1, i32::MAX as usize / 2]));
        assert!(!eligible(&[usize::MAX, 2]));
        assert!(!op.direct_indices(DataType::Float32, &[1, 7], false));
        assert!(!op.direct_indices(DataType::Float16, &[1, 7], true));
        op.axis = 0;
        assert!(!op.direct_indices(DataType::Float32, &[1, 7], true));
    }

    #[test]
    fn split_scratch_covers_each_partial_vector() {
        assert_eq!(split_slot_count(3), None);
        for k in 4..=1024 {
            let slots = split_slot_count(k).unwrap() as usize;
            assert_eq!(slots, k.next_power_of_two().max(64));
        }
        assert_eq!(split_slot_count(1025), None);
    }
}
