use super::*;

pub(super) type StdAttentionWorkspaceLayout = WorkspaceLayout<9>;

/// Byte size of the governed default-domain `Attention` f32 score matrix for one
/// concrete geometry: `batch·q_heads·q_seq·total_seq` fp32 scores. Prepare-only
/// planning (`Kernel::workspace_requirement`) and execution (`run`) size the
/// reservation through this identical helper so the reserved and consumed byte
/// counts cannot drift; a degenerate geometry still reserves one element,
/// matching the kernel's historical `qk_expected * 4` under `bytes.max(1)`.
pub(super) fn std_attention_scores_bytes(
    batch: usize,
    q_heads: usize,
    q_seq: usize,
    total_seq: usize,
) -> Result<usize> {
    let rows = batch
        .checked_mul(q_heads)
        .and_then(|value| value.checked_mul(q_seq))
        .ok_or_else(|| EpError::KernelFailed("Attention: attention row count overflow".into()))?;
    let elements = rows
        .checked_mul(total_seq)
        .ok_or_else(|| EpError::KernelFailed("Attention: score scratch size overflow".into()))?;
    elements
        .max(1)
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| EpError::KernelFailed("Attention: score scratch byte count overflow".into()))
}

pub(super) fn std_attention_elements(factors: &[usize], region: &str) -> Result<usize> {
    factors.iter().try_fold(1usize, |product, factor| {
        product.checked_mul(*factor).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Attention: {region} element count overflows for {factors:?}; reduce the shape"
            ))
        })
    })
}

pub(super) fn std_attention_stage_bytes(elements: usize, element_bytes: usize) -> Result<usize> {
    elements
        .checked_mul(element_bytes)
        .map(|bytes| bytes.max(1))
        .ok_or_else(|| EpError::KernelFailed("Attention: staged KV byte count overflow".into()))
}

pub(super) fn reads_external_fp16_cache(
    query_dtype: DataType,
    key: TensorMetadata<'_>,
    value: TensorMetadata<'_>,
    mask: Option<TensorMetadata<'_>>,
    has_past: bool,
    has_nonpad: bool,
    outputs: [bool; 4],
) -> bool {
    !has_past
        && has_nonpad
        && outputs == [true, false, false, false]
        && query_dtype == DataType::Float32
        && key.dtype == DataType::Float16
        && value.dtype == DataType::Float16
        && key.shape.len() == 4
        && value.shape.len() == 4
        && mask.is_some_and(|m| m.present && m.dtype == DataType::Bool)
}

pub(super) fn check_external_fp16_mask(
    mask: &[usize],
    [batch, heads, rows, capacity]: [usize; 4],
) -> Result<()> {
    let fail = || {
        EpError::KernelFailed(format!(
            "CUDA StorageAttention: Bool mask {mask:?} cannot address [{batch}, {heads}, {rows}, {capacity}]; use broadcast-compatible axes and a nonempty key mask within the physical KV capacity"
        ))
    };
    if mask.len() > 4 {
        return Err(fail());
    }
    let mut dims = [1; 4];
    dims[4 - mask.len()..].copy_from_slice(mask);
    if capacity == 0
        || dims[3] == 0
        || dims[3] > capacity
        || dims[..3]
            .iter()
            .zip([batch, heads, rows])
            .any(|(&actual, expected)| actual != 1 && actual != expected)
    {
        return Err(fail());
    }
    Ok(())
}

/// Shared layout for the default-domain `Attention` governed composite:
/// always-materialized fp32 scores followed by only the dense aliased K/V
/// staging regions this route can use. Planning and execution both call this
/// helper, so their byte formulas and offsets cannot drift.
/// Single predicate governing FlashAttention-2 tiled online-softmax prefill
/// (`attention_flash_prefill_d128` / `attention_flash_prefill_d256`, or the
/// register-tiled `attention_tiled_prefill_*` kernels).
///
/// Both `std_attention_workspace_requirement` (which sets `SCORES` to 0 bytes)
/// and `StandardAttentionKernel::run` (which dispatches the tiled kernel) read
/// this exact function so planning and execution can never disagree.
/// `tiled_budget` is the device's opt-in shared memory per block.
pub(super) fn use_flash_prefill(
    batch: usize,
    q_heads: usize,
    q_seq: usize,
    head_size: usize,
    v_head_size: usize,
    want_qk: bool,
    tiled_budget: u32,
) -> bool {
    q_seq >= 2
        && !want_qk
        && ((head_size <= 256 && v_head_size <= 256)
            || tiled_prefill(head_size, v_head_size, tiled_budget).is_some())
        && batch
            .checked_mul(q_heads)
            .is_some_and(|bh| bh <= u16::MAX as usize)
}

/// Launch shape of a register-tiled prefill attention entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TiledPrefill {
    pub(super) entry: &'static str,
    /// Queries covered by one CTA.
    pub(super) queries: usize,
    /// Dynamic shared memory per CTA (the kernel declares no static shared
    /// memory).
    pub(super) shared_bytes: u32,
}

pub(super) const TILED_PREFILL_THREADS: u32 = 256;

/// The register-tiled prefill entry for these head sizes, if its shared memory
/// fits `budget`. Mirrors the `TP_*` constants and entry list of the kernel.
pub(super) fn tiled_prefill(
    head_size: usize,
    v_head_size: usize,
    budget: u32,
) -> Option<TiledPrefill> {
    const KEYS: usize = 64;
    const K_CHUNK: usize = 64;
    let (entry, dim, rows_per_warp) = match head_size.max(v_head_size) {
        1..=64 => ("attention_tiled_prefill_d64", 64, 8),
        65..=128 => ("attention_tiled_prefill_d128", 128, 8),
        129..=256 => ("attention_tiled_prefill_d256", 256, 4),
        257..=512 => ("attention_tiled_prefill_d512", 512, 2),
        _ => return None,
    };
    let queries = 8 * rows_per_warp;
    let floats = queries * (dim + 4) + KEYS * (K_CHUNK + 4) + queries * (KEYS + 4);
    let shared_bytes = (floats * 4 + (2 * queries + 2) * 8) as u32;
    (shared_bytes <= budget).then_some(TiledPrefill {
        entry,
        queries,
        shared_bytes,
    })
}

/// The tiled kernel for a flash-eligible prefill: always for head sizes the
/// warp-per-row kernel cannot hold, otherwise once the prompt fills half a CTA.
pub(super) fn select_tiled_prefill(
    q_seq: usize,
    head_size: usize,
    v_head_size: usize,
    budget: u32,
) -> Option<TiledPrefill> {
    tiled_prefill(head_size, v_head_size, budget)
        .filter(|tiled| head_size > 256 || v_head_size > 256 || 2 * q_seq >= tiled.queries)
}

pub(super) fn flash_prefill_entry(
    tiled: Option<TiledPrefill>,
    head_size: usize,
    v_head_size: usize,
) -> &'static str {
    match tiled {
        Some(tiled) => tiled.entry,
        None if head_size <= 128 && v_head_size <= 128 => "attention_flash_prefill_d128",
        None => "attention_flash_prefill_d256",
    }
}

/// This retained profile records only the warp-tiled prefill variants. The
/// selection must not depend on device opt-in dynamic shared memory.
pub(crate) fn supports_recorded_external_prefill(
    q_heads: usize,
    q_rows: usize,
    width: usize,
) -> bool {
    use_flash_prefill(1, q_heads, q_rows, width, width, false, 0)
        && select_tiled_prefill(q_rows, width, width, u32::MAX).is_none()
}

pub(crate) fn supports_recorded_external_singleton_flash(q_heads: usize, width: usize) -> bool {
    (1..=u16::MAX as usize).contains(&q_heads) && (1..=256).contains(&width)
}

#[derive(Clone, Copy)]
pub(super) struct FlashLaunch {
    pub(super) entry: &'static str,
    pub(super) tiled: Option<TiledPrefill>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select_flash_launch(
    batch: usize,
    q_heads: usize,
    q_seq: usize,
    head_size: usize,
    v_head_size: usize,
    want_qk: bool,
    tiled_budget: u32,
    read_external: bool,
    recorded_singleton_flash: bool,
) -> Result<Option<FlashLaunch>> {
    let tiled = if recorded_singleton_flash {
        if !read_external
            || batch != 1
            || q_seq != 1
            || head_size != v_head_size
            || want_qk
            || !supports_recorded_external_singleton_flash(q_heads, head_size)
        {
            return Err(EpError::KernelFailed(
                "CUDA retained singleton Flash requires one masked FP32 query over an external FP16 K/V pair with equal head widths at most 256 and only Y; compile the supported fixed-pair geometry".into(),
            ));
        }
        return Ok(Some(FlashLaunch {
            entry: if head_size <= 128 {
                "attention_flash_singleton_d128"
            } else {
                "attention_flash_singleton_d256"
            },
            tiled: None,
        }));
    } else if use_flash_prefill(
        batch,
        q_heads,
        q_seq,
        head_size,
        v_head_size,
        want_qk,
        tiled_budget,
    ) {
        select_tiled_prefill(q_seq, head_size, v_head_size, tiled_budget)
    } else {
        return Ok(None);
    };
    Ok(Some(FlashLaunch {
        entry: flash_prefill_entry(tiled, head_size, v_head_size),
        tiled,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn std_attention_workspace_layout(
    batch: usize,
    q_heads: usize,
    q_seq: usize,
    total_seq: usize,
    kv_heads: usize,
    key_seq: usize,
    head_size: usize,
    value_seq: usize,
    value_head_size: usize,
    element_bytes: usize,
    stage_scores: bool,
    stage_key: bool,
    stage_value: bool,
    present_key_scratch: bool,
    present_value_scratch: bool,
    control_batch: usize,
    device_length: bool,
    split_bytes: usize,
) -> Result<StdAttentionWorkspaceLayout> {
    let scores = if stage_scores {
        std_attention_scores_bytes(batch, q_heads, q_seq, total_seq)?
    } else {
        0
    };
    let key = std_attention_elements(&[batch, kv_heads, key_seq, head_size], "key workspace")?;
    let value = std_attention_elements(
        &[batch, kv_heads, value_seq, value_head_size],
        "value workspace",
    )?;
    let key_bytes = std_attention_stage_bytes(key, element_bytes)?;
    let value_bytes = std_attention_stage_bytes(value, element_bytes)?;
    let controls = control_batch.max(1).checked_mul(8).ok_or_else(|| {
        EpError::KernelFailed("Attention: control workspace size overflow; reduce the batch".into())
    })?;
    let dev_len_bytes = if device_length {
        batch.max(1).checked_mul(4).ok_or_else(|| {
            EpError::KernelFailed(
                "Attention: device-length workspace size overflow; reduce the batch".into(),
            )
        })?
    } else {
        0
    };
    let sizes = [
        scores,
        dev_len_bytes,
        controls,
        controls,
        if stage_key { key_bytes } else { 0 },
        if stage_value { value_bytes } else { 0 },
        if present_key_scratch { key_bytes } else { 0 },
        if present_value_scratch {
            value_bytes
        } else {
            0
        },
        split_bytes,
    ];
    let mut regions = [std::alloc::Layout::new::<()>(); 9];
    for (index, bytes) in sizes.into_iter().enumerate() {
        regions[index] = std::alloc::Layout::from_size_align(bytes, STD_SCORES_ALIGN).map_err(|_| EpError::KernelFailed(format!("Attention: workspace region {index} exceeds addressable capacity ({bytes} bytes); reduce the geometry")))?;
    }
    WorkspaceLayout::new(regions)
}

/// Report the exact governed composite scratch a default-domain `Attention`
/// dispatch can materialize (#736), for prepare-only planning. When
/// Flash is selected, tiled online softmax stages zero
/// global score bytes; otherwise `attention_row` stages the
/// `batch·q_heads·q_seq·total_seq` fp32 scores in device memory. Dense aliased
/// K/V growth adds disjoint `present_*_expected·element_bytes` regions;
/// fixed-capacity append, no-past, and absent-present-output routes add zero
/// staging bytes. Only unresolvable or non-float input metadata returns NONE,
/// letting `run` raise the precise error.
///
/// One SessionPersistent lane retains the peak across fitting calls, including
/// deferred execution. Regions are disjoint byte ranges, not separate grants.
#[allow(clippy::too_many_arguments)]
pub(super) fn std_attention_workspace_requirement(
    inputs: &[TensorMetadata<'_>],
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    mask_can_supply_length: bool,
    is_causal: bool,
    output_slots: [bool; 4],
    outputs: &[OutputMetadata<'_>],
    tiled_budget: u32,
    recorded_singleton_flash: bool,
) -> Result<WorkspaceRequirement> {
    let (Some(q), Some(k), Some(v)) = (inputs.first(), inputs.get(1), inputs.get(2)) else {
        return Ok(WorkspaceRequirement::NONE);
    };
    if !matches!(
        q.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || !q.present
        || !k.present
        || !v.present
        || k.dtype != v.dtype
        || !(k.dtype == q.dtype || is_narrow_kv_storage(q.dtype, k.dtype))
    {
        return Ok(WorkspaceRequirement::NONE);
    }
    let Some((batch, q_heads, q_seq, head_size)) = bhsd_from_meta(q.shape, q_num_heads) else {
        return Ok(WorkspaceRequirement::NONE);
    };
    let Some((k_batch, kv_heads, k_seq, k_head_size)) = bhsd_from_meta(k.shape, kv_num_heads)
    else {
        return Ok(WorkspaceRequirement::NONE);
    };
    let Some((v_batch, v_heads, v_seq, value_head_size)) = bhsd_from_meta(v.shape, kv_num_heads)
    else {
        return Ok(WorkspaceRequirement::NONE);
    };
    if k_batch != batch || v_batch != batch || v_heads != kv_heads || k_head_size != head_size {
        return Ok(WorkspaceRequirement::NONE);
    }
    // Total attended length = past-cache length + current key length. The past
    // key (input 4) is optional; when a frozen fixed-capacity cache binds it at
    // physical capacity this over-estimates the valid length by the padding
    // rows, which is safe (reserve ≥ consume) — execution re-derives the exact
    // size through the same helper and refuses on any shortfall, so it never
    // silently under-allocates.
    let past_key = inputs
        .get(4)
        .filter(|past| past.present)
        .and_then(|past| bhsd_from_meta(past.shape, kv_num_heads));
    let past_value = inputs
        .get(5)
        .filter(|past| past.present)
        .and_then(|past| bhsd_from_meta(past.shape, kv_num_heads));
    if inputs.get(4).is_some_and(|past| past.present) != past_key.is_some()
        || inputs.get(5).is_some_and(|past| past.present) != past_value.is_some()
        || past_key.is_some() != past_value.is_some()
    {
        return Ok(WorkspaceRequirement::NONE);
    }
    let key_past_seq = past_key.map(|(_, _, seq, _)| seq).unwrap_or(0);
    let value_past_seq = past_value.map(|(_, _, seq, _)| seq).unwrap_or(0);
    let total_seq = key_past_seq
        .checked_add(k_seq)
        .ok_or_else(|| EpError::KernelFailed("Attention: total attended length overflow".into()))?;
    let value_total_seq = value_past_seq.checked_add(v_seq).ok_or_else(|| {
        EpError::KernelFailed("Attention: total value-cache length overflow".into())
    })?;
    if total_seq != value_total_seq {
        return Ok(WorkspaceRequirement::NONE);
    }
    validate_std_attention_outputs(output_slots, outputs, (q.dtype, k.dtype))?;
    let read_external = reads_external_fp16_cache(
        q.dtype,
        *k,
        *v,
        inputs.get(3).copied(),
        past_key.is_some(),
        inputs.get(6).is_some_and(|length| length.present),
        output_slots,
    );
    if read_external {
        check_external_fp16_mask(inputs[3].shape, [batch, q_heads, q_seq, total_seq])?;
    }
    let output_capacity = |index: usize| match outputs.get(index) {
        Some(OutputMetadata::Tensor { shape, .. }) if shape.len() == 4 => Some(shape[2]),
        _ => None,
    };
    let key_capacity = output_capacity(1);
    let value_capacity = output_capacity(2);
    let frozen = mask_can_supply_length
        && past_key.is_some()
        && past_value.is_some()
        && key_capacity.is_some_and(|cap| cap > 0 && cap <= key_past_seq)
        && value_capacity.is_some_and(|cap| cap > 0 && cap <= value_past_seq);
    let key_cap = key_capacity
        .or(value_capacity)
        .unwrap_or(total_seq)
        .max(if frozen { 0 } else { total_seq });
    let value_cap = value_capacity
        .or(key_capacity)
        .unwrap_or(value_total_seq)
        .max(if frozen { 0 } else { value_total_seq });
    if key_cap != value_cap {
        return Err(EpError::KernelFailed(format!(
            "Attention: key/value physical capacities {key_cap}/{value_cap} differ; this kernel requires the same per-head sequence capacity for both caches"
        )));
    }
    let attended = if frozen { key_cap } else { total_seq };
    // A mask matching the past extent cannot prove an unresolved output is
    // frozen. Each declared output may still alias a growing dense cache.
    let stage_key = output_slots[1]
        && past_key.is_some()
        && !frozen
        && key_capacity.is_none_or(|cap| cap <= total_seq);
    let stage_value = output_slots[2]
        && past_value.is_some()
        && !frozen
        && value_capacity.is_none_or(|cap| cap <= value_total_seq);
    let mask_present = inputs.get(3).is_some_and(|mask| mask.present);
    // Pointer aliasing is unavailable to planning. Fund the selected split
    // whenever fixed-stride append could use it; execution may consume less.
    let device_length = mask_can_supply_length
        && past_key.is_some()
        && past_value.is_some()
        && mask_present
        && output_slots[1]
        && output_slots[2];
    let rows = batch
        .checked_mul(q_heads)
        .and_then(|rows| rows.checked_mul(q_seq))
        .ok_or_else(|| {
            EpError::KernelFailed(
                "Attention: planned row count overflow; reduce the geometry".into(),
            )
        })?;
    let split = attention_split_config(
        q_seq == 1 && q.dtype == k.dtype,
        device_length,
        is_causal,
        output_slots[3],
        key_cap as u64,
        rows as u64,
        value_head_size as u64,
    );
    let split_bytes = split
        .map(|(splits, _)| {
            attention_split_scratch_bytes(splits, rows as u64, value_head_size as u64)
        })
        .transpose()?
        .unwrap_or(0);
    let present_key_scratch = !output_slots[1] && !read_external;
    let present_value_scratch = !output_slots[2] && !read_external;
    let stage_scores = select_flash_launch(
        batch,
        q_heads,
        q_seq,
        head_size,
        value_head_size,
        output_slots[3],
        tiled_budget,
        read_external,
        recorded_singleton_flash,
    )?
    .is_none();
    let layout = std_attention_workspace_layout(
        batch,
        q_heads,
        q_seq,
        attended,
        kv_heads,
        key_cap,
        head_size,
        value_cap,
        value_head_size,
        k.dtype.byte_size(),
        stage_scores,
        stage_key,
        stage_value,
        present_key_scratch,
        present_value_scratch,
        batch,
        device_length,
        split_bytes,
    )?;
    Ok(WorkspaceRequirement {
        capacity: nxrt_ep_api::CapacityRange::exact(u64::try_from(layout.bytes()).map_err(
            |_| EpError::KernelFailed("Attention: composite workspace does not fit u64".into()),
        )?),
        alignment: STD_SCORES_ALIGN,
        lifetime: WorkspaceLifetime::SessionPersistent,
    })
}

pub(super) fn std_attention_output_slots(node: &Node) -> Result<[bool; 4]> {
    if !(1..=4).contains(&node.outputs().len()) || node.outputs()[0].is_none() {
        return Err(EpError::KernelFailed(
            "Attention: declare required Y and at most three positional optional output slots"
                .into(),
        ));
    }
    Ok(std::array::from_fn(|index| {
        node.outputs().get(index).is_some_and(Option::is_some)
    }))
}

pub(super) fn validate_std_attention_outputs(
    slots: [bool; 4],
    outputs: &[OutputMetadata<'_>],
    (query_dtype, kv_dtype): (DataType, DataType),
) -> Result<()> {
    let actual = std::array::from_fn(|index| {
        outputs
            .get(index)
            .is_some_and(|output| !matches!(output, OutputMetadata::Absent))
    });
    if outputs.len() > 4 || actual != slots {
        return Err(EpError::KernelFailed(format!(
            "Attention: runtime output slots {actual:?} differ from declared {slots:?}; pass the declared positional Y/present-key/present-value/QK outputs"
        )));
    }
    for (index, output) in outputs.iter().enumerate() {
        let actual_dtype = match output {
            OutputMetadata::Absent => continue,
            OutputMetadata::Unresolved { dtype } | OutputMetadata::Tensor { dtype, .. } => *dtype,
        };
        let expected = if matches!(index, 1 | 2) {
            kv_dtype
        } else {
            query_dtype
        };
        if actual_dtype != expected {
            return Err(EpError::KernelFailed(format!(
                "Attention: output slot {index} dtype {actual_dtype:?} differs from required {expected:?}; match the query dtype for Y/QK and cache dtype for present K/V"
            )));
        }
    }
    Ok(())
}
