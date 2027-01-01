use super::*;
use crate::shared_shapes::{SharedShapeResult, infer_shared_node};
use nxrt_ep_api::EpError;

struct KernelSizedMock {
    calls: Arc<AtomicUsize>,
    output: KernelSizedOutput,
}

struct DeviceKernelSizedMock {
    prepares: Arc<AtomicUsize>,
    materializes: Arc<AtomicUsize>,
}

impl Kernel for DeviceKernelSizedMock {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        unreachable!("device kernel-sized mock uses split phases")
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn kernel_sized_output_policy(&self) -> KernelSizedOutputPolicy {
        KernelSizedOutputPolicy::DeviceWorkspace
    }

    fn prepare_kernel_sized_device(
        &self,
        _: &[TensorView],
        requested_outputs: &[bool],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutputMetadata>>> {
        let _ = kernel_execution_context.workspace();

        self.prepares.fetch_add(1, Ordering::Relaxed);
        Ok(requested_outputs
            .iter()
            .enumerate()
            .map(|(slot, requested)| {
                requested.then(|| KernelSizedOutputMetadata {
                    shape: vec![2],
                    dtype: if slot == 0 {
                        DataType::Float32
                    } else {
                        DataType::Int64
                    },
                })
            })
            .collect())
    }

    fn materialize_kernel_sized_device(
        &self,
        _: &[TensorView],
        _: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        let _ = kernel_execution_context.workspace();

        self.materializes.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

impl Kernel for KernelSizedMock {
    fn execute(
        &self,
        _inputs: &[TensorView],
        _outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        Err(EpError::KernelFailed(
            "ordinary execute must not run for a kernel-sized strategy".into(),
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        _inputs: &[TensorView],
        requested_outputs: &[bool],

        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutput>>> {
        let _workspace = kernel_execution_context.workspace();

        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(requested_outputs
            .iter()
            .map(|requested| requested.then(|| self.output.clone()))
            .collect())
    }
}

fn kernel_sized_info() -> ExportedComputeInfo {
    let mut info = ExportedComputeInfo::new(Vec::new(), None);
    info.set_host_accessible(true);
    info
}

/// Return the production portion of a Rust source file, normalised to LF.
///
/// Test-only top-level items may be interleaved with production code, so
/// truncating at a particular test-module spelling is both incomplete and
/// sensitive to checkout line endings.
fn production_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut skipped_item_depth: Option<i32> = None;

    for line in src.lines() {
        if let Some(depth) = skipped_item_depth.as_mut() {
            let opens = line.matches('{').count() as i32;
            let closes = line.matches('}').count() as i32;
            *depth += opens - closes;
            if *depth <= 0 && !(opens == 0 && closes == 0 && line.trim().is_empty()) {
                skipped_item_depth = None;
            }
            continue;
        }

        if line.starts_with("#[cfg(") && line.contains("test") {
            assert!(
                line.ends_with(")]"),
                "multi-line #[cfg(...test...)] attributes are not supported: {line}"
            );
            skipped_item_depth = Some(0);
            continue;
        }

        out.push_str(line);
        out.push('\n');
    }

    assert!(
        skipped_item_depth.is_none(),
        "a #[cfg(test)] item never closed"
    );
    out
}

// ── Matmul-family shape rules ─────────────────────────────────────────────
//
// These are the hardware-independent falsifiers for the two shape rules
// that decide whether `MatMulNBits` and `QLinearMatMul` can be claimed at
// all: `GetCapability` drops any claim whose strategy is `Declined`, and a
// wrong strategy is worse than none because it produces a plausible but
// incorrect output buffer.

fn u8_view<'a>(shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(std::ptr::null()),
        DataType::Uint8,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

use nxrt_ep_api::tensor::{DevicePtr, TensorView};
use nxrt_ir::{Attribute, DataType, DeviceId, Node, NodeId, ValueId};

fn routed_output_descriptor(ptr: *mut c_void) -> crate::kernel_ctx::OwnedOutput {
    crate::kernel_ctx::OwnedOutput {
        data_ptr: ptr,
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::from_slice(&[2]),
        strides: crate::dim_vec::DimVec::from_slice(&[1]),
        device: DeviceId::cpu(),
        mem_info: std::ptr::null(),
    }
}

fn view<'a>(shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    typed_view(DataType::Float32, shape, strides)
}

fn typed_view<'a>(dtype: DataType, shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(std::ptr::null()),
        dtype,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

/// Build an i64 tensor view backed by a provided slice.
fn i64_view<'a>(data: &'a [i64], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(data.as_ptr().cast()),
        DataType::Int64,
        shape,
        strides,
        DeviceId::cpu(),
    )
}

fn infer(strategy: &ShapeInference, inputs: &[TensorView<'_>]) -> Result<Vec<Vec<usize>>, String> {
    infer_shapes(strategy, inputs)
}

/// Differential oracle for the allocation-free path.
///
/// `infer_shapes_into` reimplements a handful of hot arms and delegates the
/// rest. That split is only safe while the two agree, and the arms it
/// reimplements are exactly the ones the dispatch benchmark drives -- so a
/// divergence would show up as wrong output shapes on the most common ops
/// in the suite, not on an exotic one. Asserting equality on both the `Ok`
/// shapes and the `Err` text keeps the fast path honest about failures too,
/// since a fast arm that skipped a bounds check would still "work" until it
/// indexed out of range.
#[track_caller]
fn assert_paths_agree(strategy: &ShapeInference, inputs: &[TensorView<'_>]) {
    let slow = infer_shapes(strategy, inputs);
    let mut buf = Vec::new();
    let fast = infer_shapes_into(strategy, inputs, &mut buf);
    match (&slow, &fast) {
        (Ok(want), Ok(())) => {
            let got: Vec<Vec<usize>> = buf.iter().map(|d| d.as_slice().to_vec()).collect();
            assert_eq!(&got, want, "fast path disagreed for {strategy:?}");
        }
        (Err(want), Err(got)) => {
            assert_eq!(
                got, want,
                "fast path gave a different error for {strategy:?}"
            );
        }
        _ => panic!("fast/slow disagreed on success for {strategy:?}: {slow:?} vs {fast:?}"),
    }
}

/// A `SharedNative` node that resolves natively, plus its operands.
fn resolving_shared_native() -> (ShapeInference, [TensorView<'static>; 2]) {
    static DATA: [f32; 3] = [0.0; 3];
    static WANT: [i64; 2] = [1, 4];
    static DSHAPE: [usize; 2] = [3, 1];
    static DSTRIDE: [i64; 2] = [1, 1];
    static WSHAPE: [usize; 1] = [2];
    static WSTRIDE: [i64; 1] = [1];
    let data = TensorView::new(
        DevicePtr(DATA.as_ptr().cast()),
        DataType::Float32,
        &DSHAPE,
        &DSTRIDE,
        DeviceId::cpu(),
    );
    let shape_in = TensorView::new(
        DevicePtr(WANT.as_ptr().cast()),
        DataType::Int64,
        &WSHAPE,
        &WSTRIDE,
        DeviceId::cpu(),
    );
    let mut node = Node::new(
        nxrt_ir::NodeId(0),
        "Expand",
        vec![Some(nxrt_ir::ValueId(0)), Some(nxrt_ir::ValueId(1))],
        vec![nxrt_ir::ValueId(2)],
    );
    node.version = Some(8);
    (
        ShapeInference::SharedNative {
            node: Box::new(node),
            fallback: Box::new(ShapeInference::SameAsInput(0)),
        },
        [data, shape_in],
    )
}

fn dsa_index_select_node(domain: &str, version: i64, top_k: Attribute) -> Node {
    let mut node = Node::new(
        NodeId(0),
        "DsaIndexSelect",
        (0..4).map(|index| Some(ValueId(index))).collect(),
        vec![ValueId(100)],
    );
    node.set_domain(domain);
    node.version = Some(version);
    node.attributes.insert("top_k".into(), top_k);
    node.attributes
        .insert("scale".into(), Attribute::Float(0.125));
    node
}

fn dsa_input_shapes() -> Vec<Vec<Option<usize>>> {
    vec![
        vec![Some(2), Some(3), Some(4), Some(8)],
        vec![Some(2), Some(16), Some(8)],
        vec![Some(2), Some(3), Some(4)],
        vec![Some(2), Some(1), Some(3), Some(16)],
    ]
}

// ── DFT ──────────────────────────────────────────────────────────────────

fn i64_scalar<'a>(v: &'a [i64], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(v.as_ptr() as *mut std::ffi::c_void),
        DataType::Int64,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

// ── Compress ─────────────────────────────────────────────────────────────
//
// The only rule that reads input *values*, so it gets its own tests rather
// than riding on the claimability guard: that guard only asserts the op has
// an arm, which a wrong arm satisfies just as well as a right one.

/// Build a host Bool condition view over `bits`.
fn bool_condition<'a>(bits: &'a [u8], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(bits.as_ptr() as *mut std::ffi::c_void),
        DataType::Bool,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

fn f32_data<'a>(shape: &'a [usize], strides: &'a [i64], buf: &'a [f32]) -> TensorView<'a> {
    TensorView::new(
        DevicePtr(buf.as_ptr() as *mut std::ffi::c_void),
        DataType::Float32,
        shape,
        strides,
        nxrt_ir::DeviceId::cpu(),
    )
}

/// The CSR index must retire exactly what the per-node scan retired.
///
/// This is the property the rewrite trades on, so it is checked against the
/// scan itself rather than against hand-written expectations: for every
/// node, the buffers the index yields are the buffers whose last reader is
/// that node, in the same ascending order the scan visited them.
fn scan_retirements(sources: &[Vec<NodeInputSource>], buffers: usize) -> Vec<Vec<usize>> {
    let last = super::last_reader_per_buffer(sources, buffers);
    (0..sources.len())
        .map(|node| {
            last.iter()
                .enumerate()
                .filter(|(_, l)| **l == Some(node))
                .map(|(buffer, _)| buffer)
                .collect()
        })
        .collect()
}

fn index_retirements(sources: &[Vec<NodeInputSource>], buffers: usize) -> Vec<Vec<usize>> {
    let (starts, items) = super::retirements_per_node(sources, buffers);
    (0..sources.len())
        .map(|node| items[starts[node]..starts[node + 1]].to_vec())
        .collect()
}

/// Build the reusable shape storage `absent_slot_strides` now reads.
fn dim_shapes(shapes: &[&[usize]]) -> Vec<crate::dim_vec::DimVec<usize>> {
    shapes
        .iter()
        .map(|s| crate::dim_vec::DimVec::from_slice(s))
        .collect()
}

// ── for_node coverage ─────────────────────────────────────────────────────

/// Build a bare node (no attributes) for the op/domain, to check the rule
/// `for_node` resolves from the op alone.
fn bare_node(op: &str) -> nxrt_ir::Node {
    nxrt_ir::Node::new(nxrt_ir::NodeId(0), op, Vec::new(), Vec::new())
}

// ── B1: Canary tests for scratch buffer sizing with f16/bf16 ──────────────

/// Canary helper: allocate a buffer using the **production** sizing formula
/// (`absent_output_scratch_bytes`), write `numel` elements at `write_byte_size`
/// bytes each, and assert the canary padding is intact.
/// Returns `true` if canaries survived.
fn canary_check(numel: usize, declared_dtype: DataType, write_byte_size: usize) -> bool {
    const CANARY: u8 = 0xCD;
    const CANARY_LEN: usize = 64;
    let data_len = absent_output_scratch_bytes(&[numel], declared_dtype).unwrap();
    let total_len = CANARY_LEN + data_len + CANARY_LEN;
    let mut buf = vec![CANARY; total_len];
    buf[CANARY_LEN..CANARY_LEN + data_len].fill(0);
    // Simulate kernel writing numel elements at write_byte_size each.
    let write_len = numel * write_byte_size;
    if write_len > data_len {
        // Would overwrite canaries — that's a detected overflow.
        return false;
    }
    let data_slice = &mut buf[CANARY_LEN..CANARY_LEN + write_len];
    for i in 0..numel {
        let start = i * write_byte_size;
        let end = start + write_byte_size;
        if end <= data_slice.len() {
            data_slice[start..end].fill(0xAB);
        }
    }
    // Check canaries.
    buf[..CANARY_LEN].iter().all(|&b| b == CANARY)
        && buf[CANARY_LEN + data_len..].iter().all(|&b| b == CANARY)
}

/// An `OwnedOutput` is inert data -- raw pointers plus shape/strides -- so
/// these tests never dereference one.
fn dummy_owned_output() -> crate::kernel_ctx::OwnedOutput {
    crate::kernel_ctx::OwnedOutput {
        data_ptr: std::ptr::null_mut(),
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::zeroed(1),
        strides: crate::dim_vec::DimVec::zeroed(1),
        device: DeviceId::cpu(),
        mem_info: std::ptr::null(),
    }
}

fn dummy_owned_input() -> crate::kernel_ctx::OwnedInput {
    crate::kernel_ctx::OwnedInput {
        data_ptr: std::ptr::null(),
        dtype: DataType::Float32,
        shape: crate::dim_vec::DimVec::zeroed(1),
        strides: crate::dim_vec::DimVec::zeroed(1),
        device: DeviceId::cpu(),
    }
}

mod ffi;
mod gather;
mod outputs;
mod ownership;
mod reduction;
mod resolution;
mod scratch;
mod transforms;
