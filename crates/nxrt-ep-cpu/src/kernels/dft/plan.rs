//! Precision-matched Fourier plans shared by DFT and STFT.

use std::marker::PhantomData;
use std::sync::atomic::Ordering;

use num_traits::{Float, FloatConst};

#[cfg(any(target_os = "macos", target_os = "ios"))]
use super::DFT_VDSP_TEST_HITS;
use super::{DFT_FFT_TEST_HITS, fft_radix2_in_place, naive_dft_into, record_fast_path_hit};

#[cfg(test)]
thread_local! {
    pub(super) static LOCAL_PLAN_CREATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scalar precision determines both the setup and the matching Accelerate ABI.
pub(in crate::kernels) trait DftScalar: Float + FloatConst {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn create_setup(n: usize, inverse: bool) -> VdspDftSetup;

    /// # Safety
    /// `setup` must be a live setup created for this scalar type and slice length.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    unsafe fn execute_setup(
        setup: VdspDftSetup,
        real_in: &[Self],
        imag_in: &[Self],
        real_out: &mut [Self],
        imag_out: &mut [Self],
    );

    /// # Safety
    /// `setup` must be uniquely owned and created for this scalar type.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    unsafe fn destroy_setup(setup: VdspDftSetup);
}

macro_rules! impl_dft_scalar {
    ($scalar:ty, $create:ident, $execute:ident, $destroy:ident) => {
        impl DftScalar for $scalar {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            fn create_setup(n: usize, inverse: bool) -> VdspDftSetup {
                let direction = if inverse { -1 } else { 1 };
                // SAFETY: the caller admits positive power-of-two lengths. A null
                // predecessor requests an independently owned precision-matched plan.
                unsafe { $create(std::ptr::null(), n as u64, direction) }
            }

            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe fn execute_setup(
                setup: VdspDftSetup,
                real_in: &[Self],
                imag_in: &[Self],
                real_out: &mut [Self],
                imag_out: &mut [Self],
            ) {
                // SAFETY: the owner supplies its live matching-precision setup and
                // four non-overlapping buffers, each covering the transform length.
                unsafe {
                    $execute(
                        setup,
                        real_in.as_ptr(),
                        imag_in.as_ptr(),
                        real_out.as_mut_ptr(),
                        imag_out.as_mut_ptr(),
                    );
                }
            }

            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe fn destroy_setup(setup: VdspDftSetup) {
                // SAFETY: only the owning plan drops this precision-matched handle.
                unsafe { $destroy(setup) };
            }
        }
    };
}

impl_dft_scalar!(
    f32,
    vDSP_DFT_zop_CreateSetup,
    vDSP_DFT_Execute,
    vDSP_DFT_DestroySetup
);
impl_dft_scalar!(
    f64,
    vDSP_DFT_zop_CreateSetupD,
    vDSP_DFT_ExecuteD,
    vDSP_DFT_DestroySetupD
);

/// One precision-matched plan reused across every frame of an execution.
pub(in crate::kernels) struct DftPlan<T: DftScalar = f32> {
    n: usize,
    inverse: bool,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    vdsp_setup: VdspDftSetup,
    scalar: PhantomData<T>,
}

impl<T: DftScalar> DftPlan<T> {
    pub(in crate::kernels) fn new(n: usize, inverse: bool) -> Self {
        #[cfg(test)]
        LOCAL_PLAN_CREATES.with(|count| count.set(count.get() + 1));
        Self {
            n,
            inverse,
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            vdsp_setup: if n.is_power_of_two() && n >= 4 {
                T::create_setup(n, inverse)
            } else {
                std::ptr::null()
            },
            scalar: PhantomData,
        }
    }

    pub(in crate::kernels) fn transform(
        &self,
        real_in: &[T],
        imag_in: &[T],
        real_out: &mut [T],
        imag_out: &mut [T],
    ) {
        // These checks guard FFI lengths as well as the portable implementations.
        assert_eq!(real_in.len(), self.n);
        assert_eq!(imag_in.len(), self.n);
        assert_eq!(real_out.len(), self.n);
        assert_eq!(imag_out.len(), self.n);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if !self.vdsp_setup.is_null() {
            // SAFETY: this plan owns the setup created by T for exactly n elements;
            // the checked slices borrow distinct input/output buffers for this call.
            unsafe { T::execute_setup(self.vdsp_setup, real_in, imag_in, real_out, imag_out) };
            if self.inverse {
                let scale = T::one() / T::from(self.n).unwrap();
                for value in real_out.iter_mut().chain(imag_out.iter_mut()) {
                    *value = *value * scale;
                }
            }
            DFT_VDSP_TEST_HITS.fetch_add(1, Ordering::Relaxed);
            record_fast_path_hit();
            return;
        }
        if self.n.is_power_of_two() && self.n > 1 {
            DFT_FFT_TEST_HITS.fetch_add(1, Ordering::Relaxed);
            record_fast_path_hit();
            real_out.copy_from_slice(real_in);
            imag_out.copy_from_slice(imag_in);
            fft_radix2_in_place(real_out, imag_out, self.inverse);
        } else {
            naive_dft_into(real_in, imag_in, real_out, imag_out, self.inverse);
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
impl<T: DftScalar> Drop for DftPlan<T> {
    fn drop(&mut self) {
        if !self.vdsp_setup.is_null() {
            // SAFETY: the handle is uniquely owned, has never been destroyed and
            // was created through the same scalar implementation T.
            unsafe { T::destroy_setup(self.vdsp_setup) };
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
type VdspDftSetup = *const std::ffi::c_void;

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_DFT_zop_CreateSetup(
        previous: VdspDftSetup,
        length: u64,
        direction: i32,
    ) -> VdspDftSetup;
    fn vDSP_DFT_Execute(
        setup: VdspDftSetup,
        ir: *const f32,
        ii: *const f32,
        or_: *mut f32,
        oi: *mut f32,
    );
    fn vDSP_DFT_DestroySetup(setup: VdspDftSetup);
    fn vDSP_DFT_zop_CreateSetupD(
        previous: VdspDftSetup,
        length: u64,
        direction: i32,
    ) -> VdspDftSetup;
    fn vDSP_DFT_ExecuteD(
        setup: VdspDftSetup,
        ir: *const f64,
        ii: *const f64,
        or_: *mut f64,
        oi: *mut f64,
    );
    fn vDSP_DFT_DestroySetupD(setup: VdspDftSetup);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_f64(plan: &DftPlan<f64>) {
        let delta = 2f64.powi(-40);
        let real: Vec<_> = (0..plan.n)
            .map(|i| 1. + (i as f64 * 0.17).sin() + delta)
            .collect();
        let imag: Vec<_> = (0..plan.n).map(|i| (i as f64 * 0.31).cos()).collect();
        let mut actual_r = vec![f64::NAN; plan.n];
        let mut actual_i = vec![f64::NAN; plan.n];
        let mut expected_r = vec![f64::NAN; plan.n];
        let mut expected_i = vec![f64::NAN; plan.n];
        naive_dft_into(&real, &imag, &mut expected_r, &mut expected_i, plan.inverse);
        plan.transform(&real, &imag, &mut actual_r, &mut actual_i);
        for ((actual, expected), index) in actual_r
            .iter()
            .chain(&actual_i)
            .zip(expected_r.iter().chain(&expected_i))
            .zip(0..)
        {
            assert!(
                (actual - expected).abs() < 2e-12,
                "n={}, inverse={}, component {index}: {actual} vs {expected}",
                plan.n,
                plan.inverse
            );
        }
    }

    #[test]
    fn float64_forward_and_inverse_match_independent_dft() {
        // n=2 exercises radix-2 below the vDSP minimum; odd n uses direct DFT.
        for n in [1, 2, 3, 4, 8, 32] {
            for inverse in [false, true] {
                check_f64(&DftPlan::new(n, inverse));
            }
        }
    }

    #[test]
    fn float64_plan_preserves_sub_float32_signal_and_initializes_all_outputs() {
        let n = 8;
        let delta = 2f64.powi(-40);
        let mut real = vec![1.; n];
        real[0] += delta;
        for inverse in [false, true] {
            let plan = DftPlan::new(n, inverse);
            let mut out_r = vec![f64::NAN; n];
            let mut out_i = vec![f64::NAN; n];
            plan.transform(&real, &vec![0.; n], &mut out_r, &mut out_i);
            let scale = if inverse { 1. / n as f64 } else { 1. };
            for k in 0..n {
                let expected = if k == 0 { n as f64 + delta } else { delta } * scale;
                assert!((out_r[k] - expected).abs() < delta / 64.);
                assert!(out_i[k].abs() < delta / 64.);
            }
        }
    }

    #[test]
    fn float64_plan_without_accelerate_uses_portable_fallback() {
        for n in [2, 3, 8] {
            for inverse in [false, true] {
                // Model a null CreateSetup result without leaking an owned setup.
                let plan = DftPlan::<f64> {
                    n,
                    inverse,
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    vdsp_setup: std::ptr::null(),
                    scalar: PhantomData,
                };
                check_f64(&plan);
            }
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn float64_plan_executes_matching_accelerate_setup() {
        let n = 32;
        let plan = DftPlan::<f64>::new(n, false);
        assert!(
            !plan.vdsp_setup.is_null(),
            "Accelerate must accept a 32-point double DFT"
        );
        let real: Vec<_> = (0..n).map(|i| (i as f64 * 0.17).sin()).collect();
        let imag: Vec<_> = (0..n).map(|i| (i as f64 * 0.31).cos()).collect();
        let mut expected_r = vec![f64::NAN; n];
        let mut expected_i = vec![f64::NAN; n];
        // SAFETY: the plan owns a matching f64 setup for n; all buffers are disjoint.
        unsafe {
            f64::execute_setup(
                plan.vdsp_setup,
                &real,
                &imag,
                &mut expected_r,
                &mut expected_i,
            )
        };
        let mut portable_r = real.clone();
        let mut portable_i = imag.clone();
        fft_radix2_in_place(&mut portable_r, &mut portable_i, false);
        let bits = |a: &[f64]| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_ne!(
            (bits(&portable_r), bits(&portable_i)),
            (bits(&expected_r), bits(&expected_i)),
            "input must distinguish Accelerate from the portable path"
        );
        let mut actual_r = vec![f64::NAN; n];
        let mut actual_i = vec![f64::NAN; n];
        plan.transform(&real, &imag, &mut actual_r, &mut actual_i);
        assert_eq!(
            (bits(&actual_r), bits(&actual_i)),
            (bits(&expected_r), bits(&expected_i))
        );
    }
}
