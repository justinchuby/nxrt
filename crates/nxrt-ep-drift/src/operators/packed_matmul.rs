//! Dense GGUF and half-weight projections with bounded GPU tile imports.

use std::ffi::c_void;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node, Shape,
    dequantize_packed::{Format, Metadata},
    packed_matmul::{HALF_OP, OP, half_metadata},
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic, packed_codecs, packed_shader,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

const WEIGHT_TILE_BYTES: usize = 32 << 20;
const Q8_DECODE_TILE_BYTES: usize = 512 << 20;
// Bound retained copies for one tiled projection, including the final tile.
const MAX_RESIDENT_DECODE_TILES: usize = 24;
const ROW_TILE: usize = 16;
pub(super) const BLOCKS_PER_PARTIAL: usize = 8;
pub(super) const MAX_PARTIALS: usize = 32;
pub(crate) const HALF_VALUES_PER_PARTIAL: usize = 128;

static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

/// Number of completed packed or half-weight projections.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_matmul_runs() -> usize {
    EXECUTIONS.load(Ordering::Relaxed)
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PackedMatMul: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    matches_at(node, 0)
}

/// Serialized nodes usually inherit the graph import. A locally generated
/// projection can instead have a version independent of its source domain.
pub(super) fn matches_at(node: &Node, imported: u64) -> bool {
    matches!(node.op_type.as_str(), OP | HALF_OP) && crate::registry::runtime_v1(node, imported)
}

pub(crate) struct Matrix {
    n: usize,
    k: usize,
    row_bytes: usize,
    weights: DataType,
    format: Option<Format>,
}

impl Matrix {
    /// The logical call determines the descriptor for all of its banks.
    /// Require exact byte lengths before the shader reads packed words.
    pub(crate) fn packed_banks<const N: usize>(
        n: usize,
        k: usize,
        format: Format,
        lengths: [usize; N],
    ) -> Option<Self> {
        let matrix = Self::with_format(n, k, DataType::Uint8, Some(format)).ok()?;
        let bytes = matrix.row_bytes * n;
        (matches!(format, Format::Q4_0 | Format::Q8_0)
            && N > 0
            && lengths == [bytes; N]
            && bytes.is_multiple_of(4)
            && bytes <= (i32::MAX - 48) as usize)
            .then_some(matrix)
    }

    fn from_node(node: &Node) -> Result<Self> {
        if node.op_type == HALF_OP {
            let ([n, k], dtype) = half_metadata(node).map_err(invalid)?;
            if nxrt_ir::packed_matmul::half_output_dtype(node).map_err(invalid)?
                != DataType::Float32
            {
                return Err(invalid(
                    "expected FLOAT output for TransposedHalfMatMul on ML Drift",
                ));
            }
            return Self::new(n, k, dtype);
        }
        use nxrt_ir::packed_arithmetic::ActivationArithmetic;
        if ActivationArithmetic::from_node(node).map_err(invalid)? != ActivationArithmetic::Float32
        {
            return Err(invalid(
                "Drift PackedMatMul requires float32 activation arithmetic. Select a provider that supports integer activations",
            ));
        }
        let metadata = Metadata::from_node(node).map_err(invalid)?;
        let [n, k] = *metadata.shape() else {
            return Err(invalid("packed weights require shape [N,K]"));
        };
        let format = metadata.format();
        if metadata.dtype() != DataType::Float32 || !packed_codecs::supports_format(format) {
            return Err(invalid(
                "expected FLOAT output and a supported GGUF projection format",
            ));
        }
        Self::with_format(n, k, DataType::Uint8, Some(format))
    }

    pub(crate) fn new(n: usize, k: usize, weights: DataType) -> Result<Self> {
        let format = (weights == DataType::Uint8).then_some(Format::Q8_0);
        Self::with_format(n, k, weights, format)
    }

    fn with_format(n: usize, k: usize, weights: DataType, format: Option<Format>) -> Result<Self> {
        let row_bytes = if let Some(format) = format {
            let (block, bytes) = format.block();
            if !k.is_multiple_of(block) {
                return Err(invalid(format!(
                    "{} weights require a block-aligned K",
                    format.name()
                )));
            }
            (k / block).checked_mul(bytes)
        } else {
            k.checked_mul(if weights == DataType::Float32 { 4 } else { 2 })
        };
        let row_bytes = row_bytes
            .filter(|&bytes| bytes != 0 && bytes <= WEIGHT_TILE_BYTES)
            .ok_or_else(|| invalid("a nonempty weight row must fit the 32 MiB tile limit"))?;
        if !cfg!(target_endian = "little")
            || n == 0
            || k == 0
            || row_bytes.checked_mul(n).is_none()
            || checked_dims(&[k, ROW_TILE]).is_none()
        {
            return Err(invalid("unsupported matrix dimensions or byte order"));
        }
        Ok(Self {
            n,
            k,
            row_bytes,
            weights,
            format,
        })
    }

    // Reuse the exact emission geometry before committing to direct replay.
    fn graph_rows(
        &self,
        input_shape: &[usize],
        weight_dtype: DataType,
        weight_shape: &[usize],
        output_shape: &[usize],
    ) -> Result<usize> {
        let Some((&depth, prefix)) = input_shape.split_last() else {
            return Err(invalid(
                "whole-graph projection needs an activation channel axis",
            ));
        };
        let rows = nxrt_ir::checked_numel(prefix)
            .ok_or_else(|| invalid("activation row count overflows"))?;
        let Some((&columns, output_prefix)) = output_shape.split_last() else {
            return Err(invalid(
                "whole-graph projection needs an output channel axis",
            ));
        };
        if self.weights != weight_dtype
            || !self.weight_shape_matches(weight_shape, |&dim| Some(dim))
            || depth != self.k
            || columns != self.n
            || prefix != output_prefix
            || rows == 0
        {
            return Err(invalid(
                "whole-graph projection weight metadata, input and output shapes must agree",
            ));
        }
        let weight_bytes = self.row_bytes * self.n;
        if weight_bytes > (i32::MAX - 48) as usize {
            return Err(invalid(
                "packed weight byte offsets exceed shader indexing capacity",
            ));
        }
        Ok(rows)
    }

    fn weight_shape_matches<T>(&self, shape: &[T], extent: impl Fn(&T) -> Option<usize>) -> bool {
        match (self.weights, shape) {
            (DataType::Uint8, [bytes]) => extent(bytes) == Some(self.n * self.row_bytes),
            (DataType::Float16 | DataType::BFloat16 | DataType::Float32, [n, k]) => {
                extent(n) == Some(self.n) && extent(k) == Some(self.k)
            }
            (DataType::Float32, [k]) => self.n == 1 && extent(k) == Some(self.k),
            _ => false,
        }
    }
}

pub(super) fn accepts(node: &Node) -> bool {
    matches(node) && Matrix::from_node(node).is_ok()
}

pub(super) fn accepts_dtypes(node: &Node, dtypes: &[DataType]) -> bool {
    let Ok(matrix) = Matrix::from_node(node) else {
        return false;
    };
    matches(node)
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && dtypes == [DataType::Float32, matrix.weights]
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let matrix = Matrix::from_node(node)?;
    if !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
        || dtypes != [DataType::Float32, matrix.weights]
        || !matches!(shapes, [activation, weights]
            if activation.last().and_then(|dim| dim.as_static()) == Some(matrix.k)
                && matrix.weight_shape_matches(weights, |dim| dim.as_static()))
    {
        return Err(invalid(
            "bind FP32 activation [...,K], the declared weight matrix, and one FP32 output",
        ));
    }
    Ok(())
}

/// Emit a compressed projection into its caller's whole-device graph.
/// The weight port retains its original GGUF bytes, viewed as little-endian words.
pub(crate) fn accepts_graph(node: &Node) -> bool {
    accepts_graph_at(node, 0)
}
pub(crate) fn accepts_graph_at(node: &Node, version: u64) -> bool {
    graph_matrix(node, version).is_some()
}

fn graph_matrix(node: &Node, version: u64) -> Option<Matrix> {
    if !matches_at(node, version) {
        return None;
    }
    let m = Matrix::from_node(node).ok()?;
    (m.weights != DataType::Float32 && (m.n * m.row_bytes).is_multiple_of(4)).then_some(m)
}

pub(crate) fn admits_replay(g: &nxrt_ir::Graph, node: &Node, version: u64) -> Option<()> {
    let matrix = graph_matrix(node, version)?;
    let ([Some(x), Some(w)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    let (x, w, y) = (g.try_value(*x)?, g.try_value(*w)?, g.try_value(*y)?);
    if x.tensor_dtype()? != DataType::Float32 || y.tensor_dtype()? != DataType::Float32 {
        return None;
    }
    matrix
        .graph_rows(
            &nxrt_ir::as_static_shape(x.tensor_shape()?)?,
            w.tensor_dtype()?,
            &nxrt_ir::as_static_shape(w.tensor_shape()?)?,
            &nxrt_ir::as_static_shape(y.tensor_shape()?)?,
        )
        .ok()?;
    Some(())
}

#[path = "packed_matmul/matrix.rs"]
mod matrix;
pub(crate) use matrix::*;

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedMatMul {
        matrix: Matrix::from_node(node)?,
        backend,
        compiled: Mutex::new(CompiledTiles::default()),
        immutable_weights: false,
    }))
}

struct PackedMatMul {
    matrix: Matrix,
    backend: Arc<Backend>,
    compiled: Mutex<CompiledTiles>,
    immutable_weights: bool,
}

#[derive(Default)]
struct CompiledTiles {
    transient: [Option<CompiledTile>; 2],
    decode: Vec<Option<CompiledTile>>,
}

struct CompiledTile {
    dimensions: [usize; 2],
    graph: DeviceGraph,
    resident_weights: Option<usize>,
}

/// The same column width can be used for decode, verification and a prefill
/// tail. Keep both recent geometries in the existing two slots. A dedicated
/// resident bank uses a one-slot slice so it never shares a filled weight port.
fn cached_tile<T>(
    slots: &mut [Option<T>],
    matches: impl Fn(&T) -> bool,
    compile: impl FnOnce() -> Result<T>,
) -> Result<&mut T> {
    if let Some(index) = slots
        .iter()
        .position(|slot| slot.as_ref().is_some_and(&matches))
    {
        slots.swap(0, index);
    } else {
        let tile = compile()?;
        slots.rotate_right(1);
        slots[0] = Some(tile);
    }
    Ok(slots[0]
        .as_mut()
        .expect("selected or compiled a projection tile"))
}

#[test]
fn cached_tiles_keep_alternating_shapes_and_retry_failed_builds() {
    let mut slots = [None, None];
    let mut builds = 0;
    for key in [[1, 64], [8, 64], [1, 64], [8, 64], [1, 64], [1, 3], [1, 64]] {
        let tile = cached_tile(
            &mut slots,
            |v| *v == key,
            || {
                builds += 1;
                Ok(key)
            },
        )
        .unwrap();
        assert_eq!(*tile, key);
    }
    assert_eq!(builds, 3);
    let before = slots;
    assert!(
        cached_tile(
            &mut slots,
            |_| false,
            || Err(invalid("test compile failure"))
        )
        .is_err()
    );
    assert_eq!(slots, before);
    for rows in [16, 3, 16, 3] {
        let key = [rows, 64];
        cached_tile(
            &mut slots,
            |v| *v == key,
            || {
                builds += 1;
                Ok(key)
            },
        )
        .unwrap();
    }
    assert_eq!(builds, 5);
}

struct FillWeights<'a> {
    banks: &'a [&'a [u8]],
    resident: Option<usize>,
}

// The callback runs before submission. Only a successful synchronous
// return certifies the bytes for the next call. A decline can be followed
// by an ordinary run on the same port, so it invalidates the claim too.
pub(super) fn with_weight_fill(
    banks: &[&[u8]],
    retain: bool,
    previous: &mut Option<usize>,
    run: impl FnOnce(*mut c_void) -> i32,
) -> i32 {
    let mut fill = FillWeights {
        banks,
        resident: previous.take().filter(|_| retain),
    };
    let status = run(std::ptr::from_mut(&mut fill).cast());
    if status == 0 && retain {
        *previous = fill.resident;
    }
    status
}

pub(super) unsafe extern "C" fn fill_weights(
    context: *mut c_void,
    destination: *mut c_void,
    bytes: usize,
) -> i32 {
    // SAFETY: RunFilled borrows the context and provides exclusive writable storage
    // for this graph port throughout the callback.
    let fill = unsafe { &mut *context.cast::<FillWeights<'_>>() };
    let len: usize = fill.banks.iter().map(|bank| bank.len()).sum();
    if destination.is_null() || bytes < len || bytes - len >= 4 {
        return 1;
    }
    let address = destination as usize;
    if fill.resident != Some(address) {
        // SAFETY: the callback provides a writable span disjoint from the bank sources.
        let output = unsafe { std::slice::from_raw_parts_mut(destination.cast::<u8>(), bytes) };
        copy_banks(fill.banks, output);
        fill.resident = Some(address);
    }
    0
}

pub(super) fn copy_banks(banks: &[&[u8]], mut destination: &mut [u8]) {
    for bank in banks {
        let (target, rest) = destination.split_at_mut(bank.len());
        target.copy_from_slice(bank);
        destination = rest;
    }
    destination.fill(0);
}

#[test]
fn weight_fill_reuse_requires_success_and_preserved_storage() {
    let mut previous = None;
    let mut port = [0u8; 4];
    let bank = [1, 2, 3];
    let mut invoke = |retain, port: &mut [u8; 4], status| {
        with_weight_fill(&[&bank], retain, &mut previous, |context| {
            // SAFETY: the stack port is exclusive and includes one padding byte.
            assert_eq!(
                unsafe { fill_weights(context, port.as_mut_ptr().cast(), port.len()) },
                0
            );
            status
        });
    };
    invoke(true, &mut port, 0);
    assert_eq!(port, [1, 2, 3, 0]);
    // Poison the test span to observe whether the callback actually copies.
    port.fill(17);
    invoke(true, &mut port, 0);
    assert_eq!(port, [17; 4]);
    let mut replacement = [9; 4];
    invoke(true, &mut replacement, 0);
    assert_eq!(replacement, [1, 2, 3, 0]);
    for status in [1, 2] {
        invoke(true, &mut replacement, status);
        replacement.fill(11);
        invoke(true, &mut replacement, 0);
        assert_eq!(replacement, [1, 2, 3, 0]);
    }
    for _ in 0..2 {
        replacement.fill(11);
        invoke(false, &mut replacement, 0);
        assert_eq!(replacement, [1, 2, 3, 0]);
    }
}

#[test]
#[ignore = "requires a built Drift v5 Metal backend"]
fn metal_retained_weight_fill() -> anyhow::Result<()> {
    let path = std::env::var_os(crate::BACKEND_PATH).expect("set NXRT_ML_DRIFT_BACKEND_LIBRARY");
    let backend = Backend::load(std::path::Path::new(&path))?;
    let api = &backend.builder_api;
    let retain = api.supports_retained_fill();
    let graph = builder::transposed_half_matrix(
        api,
        [1, 1, 1, 256],
        [1, 1, 1, 32768],
        [1, 1, 1, 256],
        &half_transpose(DataType::Float16, 256),
    )?;
    let mut previous = None;
    let mut error = [0; 1024];
    let mut output = [0.0f32; 256];
    let weights = half::f16::ONE.to_bits().to_ne_bytes().repeat(256 * 256);
    for factor in [1.0f32, 2.0, -3.0] {
        let activation = [factor; 256];
        let before = previous;
        let status = with_weight_fill(&[&weights], retain, &mut previous, |context| {
            // SAFETY: the compiled input and output sizes match the stack arrays.
            unsafe {
                graph.run_filled(
                    &[activation.as_ptr().cast(), std::ptr::null()],
                    &[output.as_mut_ptr().cast()],
                    1,
                    Some(fill_weights),
                    context,
                    &mut error,
                )
            }
        });
        if status != 0 {
            return Err(diagnostic("execute filled FP16 projection", &error).into());
        }
        assert_eq!(output, [factor * 256.0; 256]);
        assert_eq!(previous.is_some(), retain);
        if before.is_some() {
            assert_eq!(previous, before);
        }
    }
    eprintln!("Metal retained fill capability = {retain}");
    Ok(())
}

impl Kernel for PackedMatMul {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_weights = constants.get(1) == Some(&true);
    }

    fn mapped_input_slots(&self) -> &[usize] {
        if self.backend.supports_mapped_run() {
            &[1]
        } else {
            &[]
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, packed], [y]) = (inputs, outputs) else {
            return Err(invalid("expected two inputs and one output"));
        };
        let Matrix {
            n,
            k,
            row_bytes,
            weights,
            format,
        } = self.matrix;
        let Some((&depth, batch)) = x.shape.split_last() else {
            return Err(invalid("activation requires a final K dimension"));
        };
        if x.dtype != DataType::Float32
            || y.dtype != DataType::Float32
            || depth != k
            || !matches!(y.shape.split_last(), Some((&columns, leading)) if columns == n && leading == batch)
            || !inputs
                .iter()
                .all(|input| input.is_contiguous() && input.device.is_host_accessible())
            || !y.is_contiguous()
            || !y.device.is_host_accessible()
        {
            return Err(invalid(
                "require matching dense Host activation, packed weights and output",
            ));
        }
        if packed.dtype != weights || !self.matrix.weight_shape_matches(packed.shape, |&d| Some(d))
        {
            return Err(invalid(
                "weight dtype or extent differs from projection metadata",
            ));
        }
        x.validate()?;
        packed.validate()?;
        y.validate()?;
        let rows = nxrt_ir::checked_numel(batch)
            .ok_or_else(|| invalid("activation row count overflows"))?;
        if rows == 0 {
            return Ok(());
        }
        if [x.byte_size(), packed.byte_size(), y.byte_size()]
            .iter()
            .any(|&size| size > isize::MAX as usize)
        {
            return Err(invalid("tensor exceeds the addressable Host span"));
        }
        let (block, bytes) = format.unwrap_or(Format::Q8_0).block();
        let blocks_per_partial = (32 * BLOCKS_PER_PARTIAL / block).max(1);
        let partials = (k / block).div_ceil(blocks_per_partial).min(MAX_PARTIALS);
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| invalid("shader cache poisoned; recreate the session"))?;
        let mapping = packed.mapped_source();
        let fill =
            self.immutable_weights && mapping.is_none() && self.backend.supports_filled_run();
        let standard_tile = WEIGHT_TILE_BYTES / row_bytes;
        let resident_decode = fill
            && self.backend.builder_api.supports_retained_fill()
            && rows == 1
            && n.div_ceil(standard_tile) <= MAX_RESIDENT_DECODE_TILES;
        // Use wider mapped tiles only for one-dispatch decode. Keep each
        // tile aligned to the Metal input vector so it can borrow the mapping.
        let mapped_decode = self.immutable_weights
            && mapping.is_some()
            && rows == 1
            && partials > 1
            && self.backend.builder_api.supports_subgroup()
            && row_bytes.is_multiple_of(16)
            && packed.data_ptr::<u8>().addr().is_multiple_of(16);
        let column_tile = if (resident_decode || mapped_decode) && format == Some(Format::Q8_0) {
            Q8_DECODE_TILE_BYTES / row_bytes
        } else {
            standard_tile
        };
        let tile_count = n.div_ceil(column_tile);
        // A single-row graph can preserve each immutable column tile while
        // prefill continues to reuse its two transient graph slots.
        let keep_decode_tiles = resident_decode;
        if keep_decode_tiles {
            compiled.decode.resize_with(tile_count, || None);
        }
        // SAFETY: the checked dense Host tensor includes the complete packed bank.
        let bank =
            unsafe { std::slice::from_raw_parts(packed.data_ptr::<u8>(), packed.byte_size()) };
        for start_row in (0..rows).step_by(ROW_TILE) {
            let row_count = ROW_TILE.min(rows - start_row);
            // SAFETY: this row interval lies in the validated Host activation.
            let activation = unsafe {
                std::slice::from_raw_parts(
                    x.data_ptr::<u8>().add(start_row * k * 4),
                    row_count * k * 4,
                )
            };
            let activation = WordInput::new(activation);
            for (column_index, start_col) in (0..n).step_by(column_tile).enumerate() {
                let columns = column_tile.min(n - start_col);
                let weights = &bank[start_col * row_bytes..(start_col + columns) * row_bytes];
                let key = [row_count, columns];
                let slots = if keep_decode_tiles {
                    std::slice::from_mut(&mut compiled.decode[column_index])
                } else {
                    &mut compiled.transient[..]
                };
                let compile = || {
                    let activation = [1, 1, row_count as i32, k as i32];
                    let words = [1, 1, 1, weights.len().div_ceil(4) as i32];
                    let output = [1, 1, row_count as i32, columns as i32];
                    let api = &self.backend.builder_api;
                    let handle = if let Some(
                        codec @ (Format::Q1_0 | Format::Q4K | Format::Q5K | Format::Q6K),
                    ) = format
                        && api.supports_subgroup()
                    {
                        let (source, groups) =
                            metal_k_projection(codec, row_count, columns, k / block, 1);
                        builder::tiled_subgroup_projection(
                            api,
                            activation,
                            words,
                            output,
                            groups as i32,
                            &source,
                        )?
                    } else if let Some(format) = format {
                        let subgroup = row_count == 1 && partials > 1 && api.supports_subgroup();
                        let source = if format == Format::Q8_0 {
                            shader(columns, k / block, bytes, row_bytes, partials, subgroup)
                        } else {
                            projection_shader(
                                columns,
                                k / block,
                                partials,
                                subgroup,
                                &codec_dot(format, row_bytes),
                            )
                        };
                        builder::codec_matrix(
                            api,
                            activation,
                            words,
                            output,
                            if subgroup { 0 } else { partials as i32 },
                            &source,
                            packed_codecs::iq::needs_grid(format),
                        )?
                    } else if row_count == 1 && k >= HALF_VALUES_PER_PARTIAL && k.is_multiple_of(4)
                    {
                        let half_partials = k.div_ceil(HALF_VALUES_PER_PARTIAL).min(MAX_PARTIALS);
                        builder::packed_matrix(
                            &self.backend.builder_api,
                            activation,
                            words,
                            output,
                            half_partials as i32,
                            &half_dot(self.matrix.weights, columns, k, half_partials, false, false),
                        )?
                    } else {
                        builder::transposed_half_matrix(
                            &self.backend.builder_api,
                            activation,
                            words,
                            output,
                            &half_transpose(self.matrix.weights, k),
                        )?
                    };
                    Ok(CompiledTile {
                        dimensions: key,
                        graph: DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                        resident_weights: None,
                    })
                };
                let tile = cached_tile(slots, |tile| tile.dimensions == key, compile)?;
                let graph = &tile.graph;
                let mut run = |destination: *mut u32| {
                    let mut error = [0; 1024];
                    let outputs = [destination.cast()];
                    // Each resident tile owns its graph and stable weight port.
                    if fill
                        && (columns == n || keep_decode_tiles)
                        && graph.backend.supports_filled_run()
                    {
                        let status = with_weight_fill(
                            std::slice::from_ref(&weights),
                            graph.backend.builder_api.supports_retained_fill(),
                            &mut tile.resident_weights,
                            |context| {
                                // SAFETY: the callback and all bindings live through the synchronous run.
                                unsafe {
                                    graph.handle.run_filled(
                                        &[activation.as_ptr().cast(), std::ptr::null()],
                                        &outputs,
                                        1,
                                        Some(fill_weights),
                                        context,
                                        &mut error,
                                    )
                                }
                            },
                        );
                        match status {
                            0 => return Ok(()),
                            2 => {}
                            _ => return Err(diagnostic("execute resident packed MatMul", &error)),
                        }
                    }
                    tile.resident_weights = None;
                    let weight_words = WordInput::new(weights);
                    let pointers = [activation.as_ptr().cast(), weight_words.as_ptr().cast()];
                    // SAFETY: the two source tiles and destination have compiled extents.
                    // The optional immutable mapping lives through synchronous Run.
                    let status = unsafe {
                        match mapping {
                            Some(backing)
                                if graph.backend.supports_mapped_run()
                                    && weights.as_ptr().cast() == pointers[1] =>
                            {
                                graph.handle.run_mapped(
                                    &pointers,
                                    &outputs,
                                    &super::InputMapping {
                                        input_index: 1,
                                        base: backing.as_ptr().cast(),
                                        bytes: backing.len(),
                                    },
                                    &mut error,
                                )
                            }
                            _ => graph.handle.run(&pointers, &outputs, &mut error),
                        }
                    };
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute packed tiled MatMul", &error))
                    }
                };
                if columns == n || row_count == 1 {
                    // SAFETY: this interval is contiguous and in the validated exclusive output.
                    unsafe {
                        with_word_output(
                            y.data_ptr_mut::<u8>().add((start_row * n + start_col) * 4),
                            row_count * columns * 4,
                            run,
                        )?;
                    }
                } else {
                    let mut output = vec![0u32; row_count * columns];
                    run(output.as_mut_ptr())?;
                    for (row, tile) in output.chunks_exact(columns).enumerate() {
                        let offset = ((start_row + row) * n + start_col) * 4;
                        // SAFETY: the source tile and destination row interval are valid and disjoint.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tile.as_ptr().cast::<u8>(),
                                y.data_ptr_mut::<u8>().add(offset),
                                columns * 4,
                            );
                        }
                    }
                }
            }
        }
        EXECUTIONS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[path = "packed_matmul/codecs.rs"]
mod codecs;
pub(super) use codecs::*;

macro_rules! q8_weight_rows {
    () => {
        r#"  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + c0 * {blocks};
  device const Q8Block* w1 = weights + c1 * {blocks};
  device const Q8Block* w2 = weights + c2 * {blocks};
  device const Q8Block* w3 = weights + c3 * {blocks};"#
    };
}

macro_rules! q8_four_dots {
 () => {r#"    {read_x_pair}
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);"#};
}

#[path = "packed_matmul/half_prefill.rs"]
mod half_prefill;
use half_prefill::*;

#[path = "packed_matmul/q8_prefill.rs"]
mod q8_prefill;
use q8_prefill::*;

/// Only a single row tile reads the head permutation without repeating
/// address calculations across tiles or displacing a larger prefill GEMM.
pub(crate) fn supports_projection_view(rows: usize) -> bool {
    rows > 0 && projection_rows(rows).1 == 1
}

fn metal_half_gemv_4col(dtype: DataType, columns: usize, depth: usize, sg_per_wg: usize) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int i = part; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(0, 0, idx2);
    float4 x1 = args.x.Read(0, 0, idx2 + 1);
    t0 += dot(x0, {w_a0}) + dot(x1, {w_b0});
    t1 += dot(x0, {w_a1}) + dot(x1, {w_b1});
    t2 += dot(x0, {w_a2}) + dot(x1, {w_b2});
    t3 += dot(x0, {w_a3}) + dot(x1, {w_b3});
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(
        r0,
        base_col + 1 < {columns} ? r1 : 0.0f,
        base_col + 2 < {columns} ? r2 : 0.0f,
        base_col + 3 < {columns} ? r3 : 0.0f);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
    )
}

fn metal_half_gemv_4col_split(
    dtype: DataType,
    columns: usize,
    depth: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let stride = sg_per_slice * 32;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int i = local; i < {vec8}; i += {stride}) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(0, 0, idx2);
    float4 x1 = args.x.Read(0, 0, idx2 + 1);
    t0 += dot(x0, {w_a0}) + dot(x1, {w_b0});
    t1 += dot(x0, {w_a1}) + dot(x1, {w_b1});
    t2 += dot(x0, {w_a2}) + dot(x1, {w_b2});
    t3 += dot(x0, {w_a3}) + dot(x1, {w_b3});
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
    )
}

#[path = "packed_matmul/projection_pairs.rs"]
mod projection_pairs;
pub(crate) use projection_pairs::*;

#[path = "packed_matmul/swiglu.rs"]
mod swiglu;
pub(crate) use swiglu::*;

pub(crate) fn metal_q8_dot(blocks: usize) -> String {
    format!(
        r#"
    struct Q8Block {{ half scale; packed_char4 values[8]; }};
    device const Q8Block* weights =
        reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
    for (int block = first_block; block < last_block; block += step) {{
      device const Q8Block& packed = weights[column * {blocks} + block];
      float d = 0.0f;
      for (int word = 0; word < 8; ++word) {{
        float4 x = args.x.Read(row, 0, block * 8 + word);
        d += dot(x, float4(packed.values[word]));
      }}
      total = fma(float(packed.scale), d, total);
    }}
"#
    )
}

pub(super) fn q8_bank(block_bytes: usize, row_bytes: usize, bank: usize, column: &str) -> String {
    let delta = packed_shader::widen_half(
        "delta",
        "(ucl::Reinterpret<int, uint>(head[word_offset]) >> shift) & 65535u",
    );
    format!(
        r#"
    for (int block = first_block; block < last_block; block += step) {{
      int base = {bank} + {column} * {row_bytes} + block * {block_bytes};
      // Every 34-byte Q8_0 block spans exactly three 16-byte vectors.
      int vector = base / 16;
      int word_offset = (base / 4) % 4;
      uint shift = ucl::Convert<uint>(8 * (base % 4));
      int4 head = args.weights.Read(0, 0, vector);
      int4 body = args.weights.Read(0, 0, vector + 1);
      int4 tail = args.weights.Read(0, 0, vector + 2);
      {delta}
      float dot = 0.0f;
      for (int word = 0; word < 8; ++word) {{
        int low_index = word_offset + word;
        int high_index = low_index + 1;
        int low_lane = low_index % 4;
        int high_lane = high_index % 4;
        int high_word = high_index < 4 ? head[high_lane] : (high_index < 8 ? body[high_lane] : tail[high_lane]);
        uint high = ucl::Reinterpret<int, uint>(high_word);
        uint digits = high;
        if (shift == 0u) {{
          int low_word = low_index < 4 ? head[low_lane] : (low_index < 8 ? body[low_lane] : tail[low_lane]);
          uint low = ucl::Reinterpret<int, uint>(low_word);
          digits = (low >> 16u) | (high << 16u);
        }}
        float4 x = args.x.Read(row, 0, block * 8 + word);
        float4 q;
        q.x = ucl::Convert<float>(ucl::Convert<int>((digits & 255u) ^ 128u) - 128);
        q.y = ucl::Convert<float>(ucl::Convert<int>(((digits >> 8u) & 255u) ^ 128u) - 128);
        q.z = ucl::Convert<float>(ucl::Convert<int>(((digits >> 16u) & 255u) ^ 128u) - 128);
        q.w = ucl::Convert<float>(ucl::Convert<int>((digits >> 24u) ^ 128u) - 128);
        float4 product = x * q;
        dot += product.x + product.y + product.z + product.w;
      }}
      total += delta * dot;
    }}
"#
    )
}

fn float_bank(depth: usize, bank: usize, column: &str) -> String {
    let vectors = depth / 4;
    let slice = bank / 16;
    // The packed banks preceding this one guarantee eight-byte alignment.
    let read = if bank.is_multiple_of(16) {
        "int4 packed_word = args.weights.Read(0, 0, slice);"
    } else {
        "int4 lo = args.weights.Read(0, 0, slice);
        int4 hi = args.weights.Read(0, 0, slice + 1);
        int4 packed_word;
        packed_word.x = lo.z; packed_word.y = lo.w; packed_word.z = hi.x; packed_word.w = hi.y;"
    };
    format!(
        r#"
    float4 accum = ucl::Init<float4>(0.0f);
    for (int block = first_block; block < last_block; block += step) {{
      for (int i = 0; i < 8; ++i) {{
        int index = block * 8 + i;
        int slice = {slice} + {column} * {vectors} + index;
        {read}
        float4 weight;
        weight.x = ucl::Reinterpret<int, float>(packed_word.x);
        weight.y = ucl::Reinterpret<int, float>(packed_word.y);
        weight.z = ucl::Reinterpret<int, float>(packed_word.z);
        weight.w = ucl::Reinterpret<int, float>(packed_word.w);
        accum += args.x.Read(row, 0, index) * weight;
      }}
    }}
    total = accum.x + accum.y + accum.z + accum.w;
"#
    )
}

pub(super) fn half_bank(dtype: DataType, depth: usize, bank: usize, column: &str) -> String {
    let vectors = depth / 4;
    let words = bank / 4;
    let decode = [
        ("w0", "lo & 65535u"),
        ("w1", "lo >> 16u"),
        ("w2", "hi & 65535u"),
        ("w3", "hi >> 16u"),
    ]
    .map(|(name, bits)| widen_weight(dtype, name, bits))
    .join("\n");
    format!(
        r#"
    float4 accum = ucl::Init<float4>(0.0f);
    for (int block = first_block; block < last_block; block += step) {{
      for (int i = 0; i < 8; ++i) {{
        int index = block * 8 + i;
        int word = {words} + 2 * ({column} * {vectors} + index);
        int4 packed_word = args.weights.Read(0, 0, word / 4);
        uint lo = ucl::Reinterpret<int, uint>(packed_word[word % 4]);
        uint hi = ucl::Reinterpret<int, uint>(packed_word[word % 4 + 1]);
        {decode}
        float4 weight;
        weight.x = w0;
        weight.y = w1;
        weight.z = w2;
        weight.w = w3;
        accum += args.x.Read(row, 0, index) * weight;
      }}
    }}
    total = accum.x + accum.y + accum.z + accum.w;
"#
    )
}

fn half_short_prefill(dtype: DataType, columns: usize, depth: usize, rows: usize) -> String {
    let vectors = depth / 4;
    let read_weight = read_half_weight_vector(dtype, &format!("column * {vectors} + k"), true);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int slice = ucl::GetGlobalId<2>() * 8 + lane / 4;
  int column = slice * 4 + lane % 4;
  float sums[{rows}];
  for (int row = 0; row < {rows}; ++row) sums[row] = 0.0f;
  if (column < {columns}) {{
    for (int k = 0; k < {vectors}; ++k) {{
      {read_weight}
      for (int row = 0; row < {rows}; ++row) {{
        sums[row] += dot(weight, args.x.Read(row, 0, k));
      }}
    }}
  }}
  for (int row = 0; row < {rows}; ++row) {{
    float sum = sums[row];
    float4 result = ucl::Init<float4>(sum, ucl::SubGroupShuffleDown(sum, 1u),
      ucl::SubGroupShuffleDown(sum, 2u), ucl::SubGroupShuffleDown(sum, 3u));
    if (lane % 4 == 0 && slice < args.output.Slices()) args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

fn half_transpose(dtype: DataType, k: usize) -> String {
    let decode = widen_weight(dtype, "value", "(word >> shift) & 65535u");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int depth = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (depth >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= args.output.Channels()) continue;
    int index = column * {k} + depth;
    int i = index / 2;
    uint word = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, i / 4)[i % 4]);
    uint shift = ucl::Convert<uint>(16 * (index % 2));
    {decode}
    result[lane] = value;
  }}
  args.output.Write(result, depth, 0, slice);
}}
"#
    )
}

fn widen_weight(dtype: DataType, name: &str, bits: &str) -> String {
    if dtype == DataType::BFloat16 {
        format!("float {name} = ucl::Reinterpret<uint, float>(({bits}) << 16u);")
    } else {
        packed_shader::widen_half(name, bits)
    }
}

pub(crate) fn read_half_weight_vector(dtype: DataType, vector: &str, direct: bool) -> String {
    if direct {
        // Metal exposes the original word-aligned buffer. Packed vectors
        // keep its alignment requirement at two bytes.
        let weight = if dtype == DataType::BFloat16 {
            "as_type<float4>(uint4(bits) << 16u)"
        } else {
            "float4(as_type<half4>(bits))"
        };
        return format!(
            "ushort4 bits = ushort4(reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle())[{vector}]);\n      float4 weight = {weight};"
        );
    }
    let decode = [
        ("w0", "lo & 65535u"),
        ("w1", "lo >> 16u"),
        ("w2", "hi & 65535u"),
        ("w3", "hi >> 16u"),
    ]
    .map(|(name, bits)| widen_weight(dtype, name, bits))
    .join("\n");
    format!(
        r#"
      int word = 2 * ({vector});
      int4 packed_word = args.weights.Read(0, 0, word / 4);
      uint lo = ucl::Reinterpret<int, uint>(packed_word[word % 4]);
      uint hi = ucl::Reinterpret<int, uint>(packed_word[word % 4 + 1]);
      {decode}
      float4 weight = ucl::Init<float4>(w0, w1, w2, w3);
"#
    )
}

// Decode reuses each packed weight once. Read four consecutive FP16/BF16
// values together and accumulate directly, avoiding a widened RHS tensor.
fn half_dot(
    dtype: DataType,
    columns: usize,
    k: usize,
    partials: usize,
    fused: bool,
    direct: bool,
) -> String {
    let vectors = k / 4;
    let vectors_per_partial = vectors.div_ceil(partials);
    let read_weight =
        read_half_weight_vector(dtype, &format!("column * {vectors} + index"), direct);
    let (geometry, write) = if fused {
        (
            "__local float4 sums[16]; int part = ucl::GetLocalId<0>(); int slice = ucl::GetGroupId<2>();",
            r#"sums[part] = result;
  ucl::SyncThreads<WorkGroup, Local>();
  if (part == 0) {
    float4 total = ucl::Init<float4>(0.0f);
    for (int p = 0; p < 16; ++p) total += sums[p];
    args.output.Write(total, 0, 0, slice);
  }"#,
        )
    } else {
        (
            r#"int part = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<0>() >= args.output.Width() ||
      part >= args.output.Height() || slice >= args.output.Slices()) return;"#,
            "args.output.Write(result, 0, part, slice);",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  {geometry}
  int first = part * {vectors_per_partial};
  int last = min(first + {vectors_per_partial}, {vectors});
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float4 accum = ucl::Init<float4>(0.0f);
    for (int index = first; index < last; ++index) {{
      {read_weight}
      accum += args.x.Read(0, 0, index) * weight;
    }}
    result[lane] = accum.x + accum.y + accum.z + accum.w;
  }}
  {write}
}}
"#
    )
}
#[path = "packed_matmul/parallel.rs"]
pub(super) mod parallel;
