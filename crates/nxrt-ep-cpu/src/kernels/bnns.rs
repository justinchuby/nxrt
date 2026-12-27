//! Common Accelerate ABI. Layer parameters and filter caches stay with each op.
use std::ffi::c_void;
pub(super) const BNNS_DATA_TYPE_FLOAT32: u32 = 0x10020;
pub(super) type BNNSFilter = *mut c_void;
#[repr(C)]
pub(super) struct BNNSFilterParameters {
    _opaque: [u8; 0],
}
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    #[cfg(feature = "ops-cnn")]
    pub(super) fn BNNSFilterApply(
        filter: BNNSFilter,
        input: *const c_void,
        output: *mut c_void,
    ) -> i32;
    pub(super) fn BNNSFilterDestroy(filter: BNNSFilter);
}
#[repr(C)]
pub(super) struct BNNSNDArrayDescriptor {
    flags: u32,
    layout: u32,
    size: [usize; 8],
    stride: [usize; 8],
    data: *mut c_void,
    data_type: u32,
    _pad0: u32,
    table_data: *mut c_void,
    table_data_type: u32,
    data_scale: f32,
    data_bias: f32,
    _pad1: u32,
}
pub(super) fn descriptor(
    data_type: u32,
    layout: u32,
    sz: &[usize],
    st: &[usize],
    data: *mut c_void,
) -> BNNSNDArrayDescriptor {
    debug_assert_eq!(sz.len(), st.len());
    let mut size = [0usize; 8];
    let mut stride = [0usize; 8];
    for (i, (&s, &t)) in sz.iter().zip(st.iter()).enumerate() {
        size[i] = s;
        stride[i] = t;
    }
    BNNSNDArrayDescriptor {
        flags: 0,
        layout,
        size,
        stride,
        data,
        data_type,
        _pad0: 0,
        table_data: std::ptr::null_mut(),
        table_data_type: 0,
        data_scale: 0.0,
        data_bias: 0.0,
        _pad1: 0,
    }
}

#[cfg(feature = "ops-cnn")]
pub(super) mod image {
    use super::*;
    pub(in crate::kernels) const BNNS_DATA_LAYOUT_IMAGE_CHW: u32 = 0x30000;
    #[repr(C)]
    #[derive(Default)]
    pub(in crate::kernels) struct BNNSActivation {
        function: u32,
        alpha: f32,
        beta: f32,
        iscale: i32,
        ioffset: i32,
        ishift: i32,
        iscale_per_channel: *const i32,
        ioffset_per_channel: *const i32,
        ishift_per_channel: *const i32,
    }

    impl BNNSActivation {
        pub(in crate::kernels) fn new(relu: bool) -> Self {
            Self {
                function: u32::from(relu),
                ..Self::default()
            }
        }
    }
    pub(in crate::kernels) fn make_nd(
        layout: u32,
        sz: &[usize],
        st: &[usize],
        data: *mut c_void,
    ) -> BNNSNDArrayDescriptor {
        descriptor(BNNS_DATA_TYPE_FLOAT32, layout, sz, st, data)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptors_preserve_strides_and_zero_unused_axes() {
        let mut input = [0f32; 24];
        let data = input.as_mut_ptr().cast();
        let d = descriptor(
            BNNS_DATA_TYPE_FLOAT32,
            0x30000,
            &[4, 3, 2],
            &[1, 4, 12],
            data,
        );
        assert_eq!(d.size, [4, 3, 2, 0, 0, 0, 0, 0]);
        assert_eq!(d.stride, [1, 4, 12, 0, 0, 0, 0, 0]);
        assert_eq!(d.data, data);
        assert_eq!(d.data_type, BNNS_DATA_TYPE_FLOAT32);
        assert!(d.table_data.is_null());
    }
}
