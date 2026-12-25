//! Native capability reports for lowered Device region work.

use std::{ffi::c_void, panic::catch_unwind, ptr, slice};

use nxrt_api as ort;

use super::host::{add_graph_support_claim, status_error};
use crate::KernelStructure;

pub(super) const API_NAME: &[u8] = b"nxrt.device_region_work";
pub const API_VERSION: u32 = 1;
const MAX_KERNEL_RECORDS: usize = 4096;

/// One dispatch entry in the complete lowered region. The wire dtype is an
/// ONNX tensor element type; zero is allowed for work with zero FLOPs.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NxrtDeviceKernelWorkV1 {
    pub bytes_moved: u64,
    pub flops: u64,
    pub compute_onnx_type: i32,
    pub launch_count: u32,
}

#[repr(C)]
pub struct NxrtDeviceRegionWorkApiV1 {
    pub struct_size: u32,
    pub version: u32,
    pub add_nodes_with_work: Option<AddNodesWithWork>,
}

pub type AddNodesWithWork = unsafe extern "C" fn(
    *mut ort::OrtEpGraphSupportInfo,
    *const *const ort::OrtNode,
    usize,
    *const ort::OrtNodeFusionOptions,
    *const NxrtDeviceKernelWorkV1,
    usize,
) -> ort::OrtStatusPtr;

static API: NxrtDeviceRegionWorkApiV1 = NxrtDeviceRegionWorkApiV1 {
    struct_size: size_of::<NxrtDeviceRegionWorkApiV1>() as u32,
    version: API_VERSION,
    add_nodes_with_work: Some(add_nodes_with_work),
};

pub(super) fn api_ptr() -> *const c_void {
    ptr::from_ref(&API).cast()
}

/// Publish a priced Native claim. `Ok(None)` leaves the ordinary claim callback
/// to the caller, either because the host does not negotiate this API or the
/// work cannot be expressed as a complete V1 report.
///
/// # Safety
/// The host API must be live. `support`, `nodes`, and nonnull `options` must be
/// valid for the current host callback, with exclusive access to `support`.
pub unsafe fn try_publish(
    api: &ort::OrtApi,
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: &[*const ort::OrtNode],
    options: *const ort::OrtNodeFusionOptions,
    work: &[KernelStructure],
) -> Result<Option<ort::OrtStatusPtr>, String> {
    let (Some(query), Some(release)) = (api.GetExecutionProviderApi, api.ReleaseStatus) else {
        return Ok(None);
    };
    if !(1..=MAX_KERNEL_RECORDS).contains(&work.len()) {
        return Ok(None);
    }
    let Some(records) = work
        .iter()
        .map(|entry| {
            let flops = entry.flops?;
            let compute_onnx_type = entry.compute_dtype.map_or(0, nxrt_ir::DataType::to_onnx);
            if flops != 0 && compute_onnx_type == 0 {
                return None;
            }
            Some(NxrtDeviceKernelWorkV1 {
                bytes_moved: entry.bytes_moved,
                flops,
                compute_onnx_type,
                launch_count: entry.launch_count,
            })
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let mut table = ptr::null();
    let status = unsafe { query(c"nxrt.device_region_work".as_ptr(), API_VERSION, &mut table) };
    if !status.is_null() {
        unsafe { release(status) };
        return Ok(None);
    }
    if table.is_null() {
        return Err(
            "Device region work API returned a null table; use a compatible Native host".into(),
        );
    }
    let size = unsafe { table.cast::<u32>().read() } as usize;
    if size < size_of::<NxrtDeviceRegionWorkApiV1>() {
        return Err(
            "Device region work API returned a truncated table; use a compatible Native host"
                .into(),
        );
    }
    let table = table.cast::<NxrtDeviceRegionWorkApiV1>();
    if unsafe { ptr::addr_of!((*table).version).read() } != API_VERSION {
        return Err(
            "Device region work API returned an incompatible table; use a compatible Native host"
                .into(),
        );
    }
    let add = unsafe { ptr::addr_of!((*table).add_nodes_with_work).read() }
        .ok_or("Device region work API omitted its claim callback; use a compatible Native host")?;
    // SAFETY: All claim handles and the copied wire array are live through this call.
    Ok(Some(unsafe {
        add(
            support,
            nodes.as_ptr(),
            nodes.len(),
            options,
            records.as_ptr(),
            records.len(),
        )
    }))
}

#[cfg(test)]
#[test]
fn publisher_declines_missing_or_unrepresentable_work_but_rejects_a_truncated_table() {
    use std::{
        ffi::c_char,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::host::{HostSupportInfo, release_status};

    static RELEASES: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn short_table(
        _: *const c_char,
        _: u32,
        out: *mut *const c_void,
    ) -> ort::OrtStatusPtr {
        static SHORT_SIZE: u32 = size_of::<u32>() as u32;
        // SAFETY: the query caller supplies a writable pointer slot.
        unsafe { *out = ptr::from_ref(&SHORT_SIZE).cast() };
        ptr::null_mut()
    }

    unsafe extern "C" fn unavailable(
        _: *const c_char,
        _: u32,
        _: *mut *const c_void,
    ) -> ort::OrtStatusPtr {
        status_error("older fixture host has no Device work API")
    }

    unsafe extern "C" fn track_release(status: ort::OrtStatusPtr) {
        RELEASES.fetch_add(1, Ordering::SeqCst);
        release_status(status);
    }

    let publish = |api: &ort::OrtApi, work: &[KernelStructure]| {
        let mut support = HostSupportInfo::default();
        // SAFETY: The test queries only hosts which cannot publish a claim.
        unsafe {
            try_publish(
                api,
                ptr::from_mut(&mut support).cast(),
                &[],
                ptr::null(),
                work,
            )
        }
    };
    let work = KernelStructure::from_bytes(8).with_flops(0);
    let mut api = ort::OrtApi {
        GetExecutionProviderApi: Some(unavailable),
        ReleaseStatus: Some(track_release),
        ..Default::default()
    };
    assert!(
        publish(&api, std::slice::from_ref(&work))
            .unwrap()
            .is_none()
    );
    assert_eq!(RELEASES.load(Ordering::SeqCst), 1);
    api.GetExecutionProviderApi = Some(short_table);
    let unknown = work
        .clone()
        .with_flops(1)
        .with_compute_dtype(nxrt_ir::DataType::Undefined);
    assert!(publish(&api, &[unknown]).unwrap().is_none());
    assert!(
        publish(&api, &[work])
            .unwrap_err()
            .contains("truncated table")
    );
}

unsafe extern "C" fn add_nodes_with_work(
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: *const *const ort::OrtNode,
    num_nodes: usize,
    options: *const ort::OrtNodeFusionOptions,
    work: *const NxrtDeviceKernelWorkV1,
    num_records: usize,
) -> ort::OrtStatusPtr {
    match catch_unwind(|| {
        // SAFETY: The negotiated callback requires live claim handles and a
        // readable work array from the current GetCapability call.
        unsafe { add_reported_claim(support, nodes, num_nodes, options, work, num_records) }
    }) {
        Ok(status) => status,
        Err(_) => {
            status_error("Device region work publication panicked; discard this capability result")
        }
    }
}

unsafe fn add_reported_claim(
    support: *mut ort::OrtEpGraphSupportInfo,
    nodes: *const *const ort::OrtNode,
    num_nodes: usize,
    options: *const ort::OrtNodeFusionOptions,
    work: *const NxrtDeviceKernelWorkV1,
    num_records: usize,
) -> ort::OrtStatusPtr {
    if support.is_null() || nodes.is_null() || num_nodes == 0 {
        return status_error("Device region work needs live support info and a nonempty claim");
    }
    if work.is_null() || !(1..=MAX_KERNEL_RECORDS).contains(&num_records) {
        return status_error(&format!(
            "Device region work needs 1..={MAX_KERNEL_RECORDS} complete records; use AddNodesToFuse if work is unknown"
        ));
    }
    // SAFETY: The negotiated callback requires a readable array of num_records
    // entries valid for this call. Copy the work before handing it to the host.
    let records = unsafe { slice::from_raw_parts(work, num_records) };
    let mut lowered = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let dtype = nxrt_ir::DataType::from_onnx(record.compute_onnx_type);
        if dtype.is_none() && (record.compute_onnx_type != 0 || record.flops != 0) {
            return status_error(&format!(
                "Device region work record #{index} reports {} FLOPs with invalid ONNX compute type {}; use a known type or omit the work report",
                record.flops, record.compute_onnx_type
            ));
        }
        lowered.push(KernelStructure {
            bytes_moved: record.bytes_moved,
            flops: Some(record.flops),
            compute_dtype: dtype,
            launch_count: record.launch_count,
            ..Default::default()
        });
    }
    // SAFETY: Support, nodes and options are live handles from this capability
    // invocation by contract, just as for the standard AddNodesToFuse call.
    unsafe { add_graph_support_claim(support, nodes, num_nodes, options, Some(lowered.into())) }
}
