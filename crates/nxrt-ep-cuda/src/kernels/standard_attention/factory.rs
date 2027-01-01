use super::*;

/// Factory for [`StandardAttentionKernel`], reading the standard-`Attention`
/// attributes. `since_version` selects the opset semantics.
pub struct StandardAttentionFactory {
    pub runtime: Arc<CudaRuntime>,
    pub since_version: u32,
}

pub(super) fn validate_attention_attributes(
    node: &Node,
    opset: u64,
    q_rank: Option<usize>,
) -> Result<()> {
    nxrt_ir::storage_attention::validate_f32_softmax(node).map_err(EpError::KernelFailed)?;
    validate_attention_head_attributes(
        opset,
        q_rank,
        node.attr("q_num_heads").is_some(),
        node.attr("kv_num_heads").is_some(),
    )
}

impl KernelFactory for StandardAttentionFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        self.create_attention(node, input_shapes, false)
    }
}

pub(super) fn is_narrow_kv_storage(query: DataType, kv: DataType) -> bool {
    query == DataType::Float32 && matches!(kv, DataType::Float16 | DataType::BFloat16)
}

pub struct StorageAttentionFactory {
    pub runtime: Arc<CudaRuntime>,
}

pub(super) fn logical_storage_opset(node: &Node) -> std::result::Result<u32, String> {
    let metadata = nxrt_ir::storage_attention::Metadata::from_node(node)?;
    let has_input = |index: usize| node.inputs().get(index).is_some_and(Option::is_some);
    let outputs = std_attention_output_slots(node).map_err(|error| error.to_string())?;
    // Either an in-op cache (paired past -> present) or an external cache
    // read in place through `nonpad_kv_seqlen` (a KV-shared layer).
    let in_op_cache =
        [4, 5].into_iter().all(has_input) && !has_input(6) && outputs == [true, true, true, false];
    let external_cache = ![4, 5].into_iter().any(has_input)
        && has_input(6)
        && outputs == [true, false, false, false];
    if metadata.compute != nxrt_ir::storage_attention::KvComputePrecision::Storage
        || !(in_op_cache || external_cache)
    {
        return Err(
            "CUDA StorageAttention requires paired past/present K/V, or external K/V with nonpad_kv_seqlen and only Y, without compute rounding; retain the unfused Attention otherwise"
                .into(),
        );
    }
    AttentionWindow::from_node(node, u64::from(metadata.source_opset))
        .map_err(|error| error.to_string())?;
    Ok(metadata.source_opset)
}

pub(crate) fn validate_logical_storage_attention(
    node: &Node,
    q_rank: Option<usize>,
    input_dtypes: &[DataType],
) -> std::result::Result<(), String> {
    let opset = logical_storage_opset(node)?;
    validate_attention_attributes(node, u64::from(opset), q_rank)
        .map_err(|error| error.to_string())?;
    nxrt_ir::storage_attention::validate_input_types(node, |index| {
        input_dtypes.get(index).copied()
    })?;
    if !matches!(input_dtypes, [q, k, v, mask, ..]
        if k == v && is_narrow_kv_storage(*q, *k)
            && matches!(mask, DataType::Undefined | DataType::Bool | DataType::Float32 | DataType::Float16 | DataType::BFloat16))
    {
        return Err("CUDA StorageAttention requires Float32 queries, one Float16/BFloat16 type for K/V, and an optional bool/float mask; preserve the original Attention dtypes otherwise".into());
    }
    Ok(())
}

impl KernelFactory for StorageAttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        validate_logical_storage_attention(node, shapes.first().map(Vec::len), input_dtypes).err()
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let since_version = logical_storage_opset(node).map_err(EpError::KernelFailed)?;
        StandardAttentionFactory {
            runtime: self.runtime.clone(),
            since_version,
        }
        .create_attention(node, input_shapes, true)
    }
}

impl StandardAttentionFactory {
    pub(super) fn create_attention(
        &self,
        node: &Node,
        input_shapes: &[Vec<usize>],
        narrow_kv_storage: bool,
    ) -> Result<Box<dyn Kernel>> {
        validate_attention_attributes(
            node,
            u64::from(self.since_version),
            input_shapes.first().map(Vec::len),
        )?;
        let scale = node.attr("scale").and_then(|a| a.as_float());
        let is_causal = node.attr("is_causal").and_then(|a| a.as_int()).unwrap_or(0) != 0;
        let q_num_heads = node
            .attr("q_num_heads")
            .and_then(|a| a.as_int())
            .map(|v| v as usize);
        let kv_num_heads = node
            .attr("kv_num_heads")
            .and_then(|a| a.as_int())
            .map(|v| v as usize);
        let qk_matmul_output_mode = node
            .attr("qk_matmul_output_mode")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        let softcap = node
            .attr("softcap")
            .and_then(|a| a.as_float())
            .unwrap_or(0.0);
        if !(0..=3).contains(&qk_matmul_output_mode) {
            return Err(EpError::KernelFailed(format!(
                "Attention: qk_matmul_output_mode {qk_matmul_output_mode} is not supported \
                 (only 0, 1, 2, 3 are implemented)"
            )));
        }
        Ok(Box::new(StandardAttentionKernel {
            runtime: self.runtime.clone(),
            narrow_kv_storage,
            recorded_singleton_flash: false,
            scale,
            is_causal,
            window: AttentionWindow::from_node(node, u64::from(self.since_version))?,
            q_num_heads,
            kv_num_heads,
            qk_matmul_output_mode,
            softcap,
            output_slots: std_attention_output_slots(node)?,
            since_version: self.since_version,
            warm_state: Mutex::new(None),
        }))
    }
}

pub(super) fn check_arity(
    name: &str,
    inputs: &[TensorView],
    outputs: &[TensorMut],
    min: usize,
    max: usize,
    min_outputs: usize,
) -> Result<()> {
    if !(min..=max).contains(&inputs.len()) || outputs.len() < min_outputs {
        return Err(EpError::KernelFailed(format!(
            "{name}: expected {min}..={max} inputs and at least {min_outputs} outputs"
        )));
    }
    Ok(())
}

/// Resolved `[batch, heads, seq, dim]` view of a Q/K/V input, keeping the input
/// on the device (no host copy). A 3D `(batch, seq, heads·dim)` input records
/// `is_3d` so the on-device gather can reshape it into heads.
pub(super) struct BhsdDims {
    pub(super) batch: usize,
    pub(super) heads: usize,
    pub(super) seq: usize,
    pub(super) dim: usize,
    pub(super) is_3d: bool,
}

/// Resolve a Q/K/V input's `[batch, heads, seq, dim]` dims without copying data.
///
/// A 4D input `(batch, heads, seq, dim)` is read as-is. A 3D input
/// `(batch, seq, heads·dim)` reshapes to heads via `num_heads` (from the
/// `q_num_heads`/`kv_num_heads` attributes), which is required and must divide
/// the hidden size. Non-contiguous inputs are rejected (the kernel requests
/// contiguous inputs).
pub(super) fn resolve_bhsd(
    view: &TensorView,
    name: &str,
    num_heads: Option<usize>,
) -> Result<BhsdDims> {
    if !view.is_contiguous() {
        return Err(EpError::KernelFailed(
            "Attention: non-contiguous inputs are not supported".into(),
        ));
    }
    if !matches!(
        view.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Err(EpError::KernelFailed(format!(
            "Attention: expected f32, f16, or bf16 input, got {:?}",
            view.dtype
        )));
    }
    let shape = view.shape;
    match shape.len() {
        4 => Ok(BhsdDims {
            batch: shape[0],
            heads: shape[1],
            seq: shape[2],
            dim: shape[3],
            is_3d: false,
        }),
        3 => {
            let heads = num_heads.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Attention: 3D {name} input requires the corresponding \
                     q_num_heads/kv_num_heads attribute"
                ))
            })?;
            if heads == 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: {name} num_heads must be > 0"
                )));
            }
            let (batch, seq, hidden) = (shape[0], shape[1], shape[2]);
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: 3D {name} hidden size {hidden} is not divisible by num_heads \
                     {heads}"
                )));
            }
            Ok(BhsdDims {
                batch,
                heads,
                seq,
                dim: hidden / heads,
                is_3d: true,
            })
        }
        other => Err(EpError::KernelFailed(format!(
            "Attention: {name} must be rank 3 or 4, got rank {other}"
        ))),
    }
}

/// Resolve a Q/K/V input's `[batch, heads, seq, dim]` dims from static shape
/// metadata (no device access), mirroring [`resolve_bhsd`] for prepare-only
/// workspace planning. Returns `None` when the shape is not a resolvable
/// rank-3/4 attention operand, in which case the caller charges no workspace and
/// lets execution raise the precise error.
pub(super) fn bhsd_from_meta(
    shape: &[usize],
    num_heads: Option<usize>,
) -> Option<(usize, usize, usize, usize)> {
    match shape.len() {
        4 => Some((shape[0], shape[1], shape[2], shape[3])),
        3 => {
            let heads = num_heads?;
            if heads == 0 || shape[2] == 0 || !shape[2].is_multiple_of(heads) {
                return None;
            }
            Some((shape[0], heads, shape[1], shape[2] / heads))
        }
        _ => None,
    }
}

/// Validate an output slot (contiguous requested dtype with the expected element count) and
/// return its device pointer.
pub(super) fn output_ptr(
    output: &mut TensorMut,
    dtype: DataType,
    expected: usize,
) -> Result<CUdeviceptr> {
    if output.dtype != dtype || !output.is_contiguous() || output.numel() != expected {
        return Err(EpError::KernelFailed(
            "Attention: output must be contiguous and use the input dtype with the expected shape"
                .into(),
        ));
    }
    Ok(cuptr(output.data_ptr_mut::<u8>() as *const c_void))
}

/// Mask kind + right-aligned broadcast dims passed to the device kernel.
pub(super) struct MaskMeta {
    pub(super) ptr: CUdeviceptr,
    pub(super) kind: i32,
    pub(super) rank: i32,
    pub(super) dims: [u64; 4],
}
