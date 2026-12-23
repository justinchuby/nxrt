use std::ffi::c_char;

use nxrt_ep_api::abi::extensions::write_c_error;
use nxrt_ep_api::abi::semantic_state::{STATE_UNKNOWN, STATELESS, SemanticStateApiV1};
use nxrt_ep_api::device_recording::{
    PairedRecurrentRouteV1, REPLAY_INDEX_LIMIT, RecurrentReplaceRouteV1, ReplayIndexSeal,
    ReplayIndexSpec, ReplayScratchSpec, ReplayStatePair,
};
use nxrt_ep_plugin::{compute::ExportedComputeInfo, nxrt_api::OrtNodeComputeInfo};

static API: SemanticStateApiV1 = SemanticStateApiV1::new(query);

/// # Safety
/// `info` must be live from this image; `route` is writable for exactly one
/// v1 descriptor. This query does not allocate or submit Device work.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_recurrent_ffn_device_v1(
    info: *const OrtNodeComputeInfo,
    route: *mut nxrt_ep_api::device_recording::RecurrentFfnRouteV1,
) -> u8 {
    std::panic::catch_unwind(|| {
        if route.is_null() {
            return 0;
        }
        let Some(info) = (unsafe { ExportedComputeInfo::from_callback(info) }) else {
            return 0;
        };
        let Some(proof) = info.recurrent_ffn_route() else {
            return 0;
        };
        // SAFETY: Native supplies an exact writable descriptor for this symbol.
        unsafe { route.write(proof) };
        1
    })
    .unwrap_or(0)
}

/// # Safety
/// `info` must be live from this image and `route` writable for one descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_paired_recurrent_device_v1(
    info: *const OrtNodeComputeInfo,
    route: *mut PairedRecurrentRouteV1,
) -> u8 {
    std::panic::catch_unwind(|| {
        if route.is_null() {
            return 0;
        }
        let Some(info) = (unsafe { ExportedComputeInfo::from_callback(info) }) else {
            return 0;
        };
        let [entry] = info.entries.as_slice() else {
            return 0;
        };
        if !entry
            .kernel
            .as_any()
            .is::<crate::recurrent_region::paired_q8::Compiled>()
        {
            return 0;
        }
        let Some(proof) = info.paired_recurrent_route() else {
            return 0;
        };
        // SAFETY: Native supplies one writable descriptor for this version.
        unsafe { route.write(proof) };
        1
    })
    .unwrap_or(0)
}

/// # Safety
/// `info` must be a live compiled info from this image and `route` must be
/// writable for one exact v1 descriptor. No Device work is submitted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_recurrent_replace_device_v1(
    info: *const OrtNodeComputeInfo,
    route: *mut RecurrentReplaceRouteV1,
) -> u8 {
    std::panic::catch_unwind(|| {
        if route.is_null() {
            return 0;
        }
        let Some(compiled) = (unsafe { ExportedComputeInfo::from_callback(info) }) else {
            return 0;
        };
        let Some(proof) = recurrent_replace_route(compiled) else {
            return 0;
        };
        // SAFETY: Native supplies one writable descriptor for this version.
        unsafe { route.write(proof) };
        1
    })
    .unwrap_or(0)
}

fn recurrent_replace_route(compiled: &ExportedComputeInfo) -> Option<RecurrentReplaceRouteV1> {
    use crate::recurrent_region::{Spec, Writer};
    let [conv, readout] = compiled.entries.as_slice() else {
        return None;
    };
    let writer = |kernel: &dyn nxrt_ep_api::Kernel| {
        let writer = kernel.as_any().downcast_ref::<Writer>()?;
        writer.kernel.replay_supported().then_some(writer.spec)
    };
    let Spec::Conv {
        channels, history, ..
    } = writer(conv.kernel.as_ref())?
    else {
        return None;
    };
    let Spec::Readout {
        value_heads,
        d_k,
        d_v,
        ..
    } = writer(readout.kernel.as_ref())?
    else {
        return None;
    };
    let (convolution, recurrent, context_output, convolution_scratch) =
        compiled.replay_recurrent_replace_ports()?;
    Some(RecurrentReplaceRouteV1 {
        convolution,
        recurrent,
        context_output,
        convolution_scratch,
        convolution_geometry: [channels, history],
        recurrent_geometry: [value_heads, d_k, d_v],
    })
}

/// # Safety
/// `info` must identify a live ComputeInfo compiled by this image, and both
/// `requested` must contain `requested_count` pairs and the output addresses
/// must be writable for the supplied capacity. The query performs no device work.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_retained_device_v3(
    info: *const OrtNodeComputeInfo,
    requested: *const ReplayStatePair,
    requested_count: usize,
    scratch: *mut ReplayScratchSpec,
    scratch_count: *mut usize,
    index_seal: *mut ReplayIndexSeal,
) -> u8 {
    // SAFETY: v3's one fixed proof and the complete route use the supplied capacities.
    unsafe {
        query_retained(
            info,
            requested,
            requested_count,
            scratch,
            scratch_count,
            IndexTarget::Fixed(index_seal),
        )
    }
}

/// # Safety
/// As v3, with a second independent descriptor array of capacity `*index_count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_retained_device_v4(
    info: *const OrtNodeComputeInfo,
    requested: *const ReplayStatePair,
    requested_count: usize,
    scratch: *mut ReplayScratchSpec,
    scratch_count: *mut usize,
    indices: *mut ReplayIndexSpec,
    index_count: *mut usize,
) -> u8 {
    // SAFETY: the Native v4 query supplies both writable arrays and their capacities.
    unsafe {
        query_retained(
            info,
            requested,
            requested_count,
            scratch,
            scratch_count,
            IndexTarget::Route {
                indices,
                count: index_count,
            },
        )
    }
}

#[derive(Clone, Copy)]
enum IndexTarget {
    Fixed(*mut ReplayIndexSeal),
    Route {
        indices: *mut ReplayIndexSpec,
        count: *mut usize,
    },
}

unsafe fn query_retained(
    info: *const OrtNodeComputeInfo,
    requested: *const ReplayStatePair,
    requested_count: usize,
    scratch: *mut ReplayScratchSpec,
    scratch_count: *mut usize,
    target: IndexTarget,
) -> u8 {
    std::panic::catch_unwind(|| {
        if info.is_null() || requested.is_null() || scratch.is_null() || scratch_count.is_null() {
            return 0;
        }
        let index_capacity = match target {
            IndexTarget::Fixed(out) if !out.is_null() => 1,
            IndexTarget::Route { indices, count } if !indices.is_null() && !count.is_null() => {
                unsafe { count.read() }.min(REPLAY_INDEX_LIMIT)
            }
            _ => return 0,
        };
        // SAFETY: The Native host calls this on the exact compiled info from
        // this image, not a factory or another provider's artifact.
        let compiled = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let capacity = unsafe { scratch_count.read() };
        let Some(count) = compiled
            .replay_scratch_count()
            .filter(|&count| count != 0 && count <= capacity)
        else {
            return 0;
        };
        if requested_count == 0 || requested_count > compiled.entries.len().saturating_mul(2) {
            return 0;
        }
        // SAFETY: The Native caller supplies exactly this many initialized pairs.
        let requested_pairs = unsafe { std::slice::from_raw_parts(requested, requested_count) };
        let mut requested: std::collections::HashSet<_> = requested_pairs.iter().copied().collect();
        if requested.len() != requested_count {
            return 0;
        }
        let mut scratch_specs = Vec::with_capacity(count);
        let mut phases = std::collections::HashMap::new();
        let mut flash_contexts = std::collections::HashSet::new();
        let mut sealed = Vec::<ReplayIndexSpec>::new();
        let mut observable_rms = std::collections::HashSet::new();
        let mut gathered = None;
        for (index, entry) in compiled.entries.iter().enumerate() {
            if let Some(dtype) = crate::retained_mask_dtype(entry.kernel.as_ref()) {
                let Some(spec) = compiled.replay_scratch_source(index) else {
                    return 0;
                };
                if spec.slot != scratch_specs.len() || spec.onnx_dtype != dtype.to_onnx() {
                    return 0;
                }
                scratch_specs.push(spec);
                continue;
            }
            if let Some(width) = crate::retained_get_rows_width(entry.kernel.as_ref()) {
                let (Some(seal), Some(spec)) = (
                    compiled.replay_index_seal(index),
                    compiled.replay_scratch_from_input(index, 1, width),
                ) else {
                    return 0;
                };
                if spec.slot != scratch_specs.len()
                    || sealed.len() == index_capacity
                    || sealed
                        .iter()
                        .any(|other| other.input == seal.input || other.fixed_seal().is_some())
                {
                    return 0;
                }
                sealed.push(ReplayIndexSpec::fixed(seal));
                scratch_specs.push(spec);
                continue;
            }
            if let Some(gather) = entry
                .kernel
                .as_any()
                .downcast_ref::<crate::gather::RetainedGather>()
            {
                if !matches!(target, IndexTarget::Route { .. }) || !gather.kernel.replay_supported()
                {
                    return 0;
                }
                let Some((seal, spec)) = compiled.replay_scratch_from_observable_index(
                    index,
                    scratch_specs.len(),
                    gather.width,
                ) else {
                    return 0;
                };
                if sealed.len() == index_capacity
                    || sealed
                        .iter()
                        .any(|other| other.input == seal.input || other.output_axis().is_some())
                    || !seal
                        .output_axis()
                        .is_some_and(|(slot, axis)| axis == 1 && observable_rms.contains(&slot))
                {
                    return 0;
                }
                sealed.push(seal);
                gathered = Some(spec.slot);
                scratch_specs.push(spec);
                continue;
            }
            if let Some(add) = crate::retained_add_spec(entry.kernel.as_ref()) {
                use crate::pointwise::RetainedAdd;
                let spec = match add {
                    RetainedAdd::Bias(width) => compiled.replay_scratch_from_prior(
                        index,
                        &scratch_specs,
                        Some((width, width)),
                    ),
                    RetainedAdd::Dense(width) => {
                        compiled.replay_scratch_from_equal_prior_pair(index, &scratch_specs, width)
                    }
                };
                let Some(spec) = spec else {
                    return 0;
                };
                scratch_specs.push(spec);
                continue;
            }
            let widths = crate::retained_projection_widths(entry.kernel.as_ref());
            if let Some((terminal, depth)) =
                crate::retained_terminal_projection(entry.kernel.as_ref())
            {
                use crate::packed_projection::TerminalSource;
                let source = match terminal {
                    TerminalSource::FlashContext => compiled
                        .replay_boundary_source_for_weighted_result(index, &scratch_specs)
                        .filter(|source| flash_contexts.contains(&source.slot)),
                    TerminalSource::SealedGather => compiled
                        .replay_terminal_weighted_result(index, &scratch_specs)
                        .filter(|(source, output)| {
                            gathered == Some(source.slot)
                                && !requested_pairs.iter().any(|pair| pair.present == *output)
                        })
                        .map(|(source, _)| source),
                };
                if source.is_none_or(|source| source.trailing_width != depth) {
                    return 0;
                }
                continue;
            }
            let rms = crate::is_retained_rms_norm(entry.kernel.as_ref());
            if widths.is_some() || rms {
                if let Some(spec) =
                    compiled.replay_scratch_from_prior(index, &scratch_specs, widths)
                {
                    scratch_specs.push(spec);
                } else if rms {
                    let Some(output) =
                        compiled.replay_observable_result_from_prior(index, &scratch_specs)
                    else {
                        return 0;
                    };
                    if requested_pairs.iter().any(|pair| pair.present == output)
                        || !observable_rms.insert(output)
                    {
                        return 0;
                    }
                } else {
                    return 0;
                }
                continue;
            }
            if let Some(width) = crate::retained_residual_rms_width(entry.kernel.as_ref()) {
                let Some(pair) = compiled.replay_scratch_pair_from_two_prior_and_weight(
                    index,
                    &scratch_specs,
                    width,
                ) else {
                    return 0;
                };
                scratch_specs.extend(pair);
                continue;
            }
            if let Some(width) = crate::retained_swiglu_width(entry.kernel.as_ref()) {
                let Some(spec) =
                    compiled.replay_scratch_from_equal_prior_pair(index, &scratch_specs, width)
                else {
                    return 0;
                };
                scratch_specs.push(spec);
                continue;
            }
            if let Some((dtype, width)) = crate::retained_rotary_phase_spec(entry.kernel.as_ref()) {
                let Some([cosine, sine]) =
                    compiled.replay_scratch_pair_from_weighted_input(index, width)
                else {
                    return 0;
                };
                if cosine.slot != scratch_specs.len()
                    || cosine.onnx_dtype != dtype.to_onnx()
                    || phases.insert((cosine.slot, sine.slot), false).is_some()
                {
                    return 0;
                }
                scratch_specs.extend([cosine, sine]);
                continue;
            }
            if let Some(widths) = crate::retained_rotary_embedding_widths(entry.kernel.as_ref()) {
                let Some((sources, spec)) =
                    compiled.replay_scratch_from_three_prior(index, &scratch_specs)
                else {
                    return 0;
                };
                let [_, cosine, sine] = sources;
                let Some(used) = phases.get_mut(&(cosine.slot, sine.slot)) else {
                    return 0;
                };
                if sources.map(|slot| slot.trailing_width) != widths {
                    return 0;
                }
                *used = true;
                scratch_specs.push(spec);
                continue;
            }
            let Some(ports) = crate::retained_flash_ports(entry.kernel.as_ref()) else {
                return 0;
            };
            for (input, output) in ports.carry_pairs {
                let Some((past, present)) = compiled.replay_boundary_pair(index, input, output)
                else {
                    return 0;
                };
                if !requested.remove(&ReplayStatePair { past, present }) {
                    return 0;
                }
            }
            if let Some(width) = ports.context_width {
                let Some(spec) = compiled.replay_scratch_before_carries(index, &scratch_specs)
                else {
                    return 0;
                };
                if spec.trailing_width != width || !flash_contexts.insert(spec.slot) {
                    return 0;
                }
                scratch_specs.push(spec);
            }
        }
        if scratch_specs.len() != count
            || !requested.is_empty()
            || phases.values().any(|used| !used)
        {
            return 0;
        }
        unsafe {
            match target {
                IndexTarget::Fixed(out) => {
                    let seal = match sealed.as_slice() {
                        [] => ReplayIndexSeal::default(),
                        [spec] => match spec.fixed_seal() {
                            Some(seal) => seal,
                            None => return 0,
                        },
                        _ => return 0,
                    };
                    out.write(seal);
                }
                IndexTarget::Route { indices, count } => {
                    std::ptr::copy_nonoverlapping(sealed.as_ptr(), indices, sealed.len());
                    count.write(sealed.len());
                }
            }
            std::ptr::copy_nonoverlapping(scratch_specs.as_ptr(), scratch, count);
            scratch_count.write(count);
        }
        1
    })
    .unwrap_or(0)
}

unsafe extern "C" fn query(
    info: *const OrtNodeComputeInfo,
    kind: *mut u32,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    let outcome = std::panic::catch_unwind(|| {
        if info.is_null() || kind.is_null() {
            return Err(
                "AMD GPU semantic-state query needs a live compute-info and a writable kind",
            );
        }
        // SAFETY: The host passes a live ComputeInfo returned by this image's
        // shared adapter. This is a read of the actual compiled kernels.
        let info = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let stateless = !info.entries.is_empty()
            && info
                .entries
                .iter()
                .all(|entry| crate::is_stateless_kernel(entry.kernel.as_ref()));
        unsafe { kind.write(if stateless { STATELESS } else { STATE_UNKNOWN }) };
        Ok(())
    });
    let message = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(message)) => message,
        Err(_) => "AMD GPU semantic-state query panicked",
    };
    unsafe { write_c_error(error, capacity, message) };
    -1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_semantic_state_api(
    version: u32,
    out: *mut *const SemanticStateApiV1,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    // SAFETY: The caller provides writable slots according to the ABI.
    unsafe { API.respond(version, out, error, capacity) }
}
