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
    pub add_nodes_with_work: unsafe extern "C" fn(
        *mut ort::OrtEpGraphSupportInfo,
        *const *const ort::OrtNode,
        usize,
        *const ort::OrtNodeFusionOptions,
        *const NxrtDeviceKernelWorkV1,
        usize,
    ) -> ort::OrtStatusPtr,
}

static API: NxrtDeviceRegionWorkApiV1 = NxrtDeviceRegionWorkApiV1 {
    struct_size: size_of::<NxrtDeviceRegionWorkApiV1>() as u32,
    version: API_VERSION,
    add_nodes_with_work,
};

pub(super) fn api_ptr() -> *const c_void {
    ptr::from_ref(&API).cast()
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
