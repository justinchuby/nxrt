//! Synchronous transfers between live host buffers and Drift-owned storage.
#[cfg(any(target_vendor = "apple", test))]
const MIN_PARALLEL_BYTES: usize = 4 << 20;

pub(super) struct HostCopy {
    pub(super) src: *const u8,
    pub(super) dst: *mut u8,
    pub(super) rows: usize,
    pub(super) bytes: usize,
    pub(super) src_stride: usize,
    pub(super) dst_stride: usize,
    pub(super) tail: Option<*const u8>,
}

impl HostCopy {
    // SAFETY: each source row and optional delta must be readable and
    // disjoint from its exclusively writable destination.
    unsafe fn run(&self) {
        for i in 0..self.rows {
            // SAFETY: the caller checked both row layouts and the delta extent.
            unsafe {
                let dst = self.dst.add(i * self.dst_stride);
                std::ptr::copy_nonoverlapping(self.src.add(i * self.src_stride), dst, self.bytes);
                if let Some(tail) = self.tail {
                    let n = self.dst_stride - self.bytes;
                    std::ptr::copy_nonoverlapping(tail.add(i * n), dst.add(self.bytes), n);
                }
            }
        }
    }
}

// The overlap check is quadratic, so keep very wide graphs on the ordered
// path. Below 4 MiB the scheduling cost can dominate a copy.
#[cfg(any(target_vendor = "apple", test))]
fn independent_transfers(copies: &[HostCopy]) -> bool {
    const MAX_CHECKED_PORTS: usize = 128;
    (2..=MAX_CHECKED_PORTS).contains(&copies.len())
        && copies
            .iter()
            .map(|r| (r.bytes * r.rows) as u64)
            .sum::<u64>()
            >= MIN_PARALLEL_BYTES as u64
        && copies.iter().enumerate().all(|(i, job)| {
            copies[..i].iter().all(|prev| {
                let (a, b) = (prev.dst.addr(), job.dst.addr());
                a + prev.rows * prev.dst_stride <= b || b + job.rows * job.dst_stride <= a
            })
        })
}

// SAFETY: source and destination rows and optional tails must have their
// declared extents and stay live until return. All reads must be disjoint
// from all writes. Overlapping destinations preserve submission order.
pub(super) unsafe fn copy_host(copies: &mut [HostCopy]) {
    #[cfg(target_vendor = "apple")]
    if independent_transfers(copies) {
        use std::ffi::c_void;
        unsafe extern "C-unwind" fn copy(ctx: *mut c_void, index: usize) {
            // SAFETY: dispatch_apply_f invokes every in-bounds index once.
            let job = unsafe { &*ctx.cast::<HostCopy>().add(index) };
            // SAFETY: the caller guarantees live regions and we checked
            // that no two workers write to the same bytes.
            unsafe { job.run() };
        }
        // SAFETY: synchronous dispatch joins all copies before returning.
        // Only the descriptors and disjoint host ranges cross threads.
        unsafe {
            dispatch2::DispatchQueue::apply_f(copies.len(), None, copies.as_mut_ptr().cast(), copy)
        };
        return;
    }
    for job in copies {
        // SAFETY: guaranteed by the caller.
        unsafe { job.run() };
    }
}

/// Only the initial staging of a large resident weight needs this path.
/// Imported weights and subsequent bindings bypass it entirely.
pub(super) fn stage_weight(dst: &mut [u8], src: &[u8]) {
    #[cfg(target_vendor = "apple")]
    if dst.len() >= MIN_PARALLEL_BYTES && dst.len() == src.len() {
        // Amortize dispatch overhead and bound the number of descriptors
        // even for multi-gigabyte weight banks.
        let stripe = dst.len().div_ceil(32).max(256 << 10);
        let mut copies: Vec<_> = dst
            .chunks_mut(stripe)
            .zip(src.chunks(stripe))
            .map(|(d, s)| HostCopy {
                src: s.as_ptr(),
                dst: d.as_mut_ptr(),
                rows: 1,
                bytes: d.len(),
                src_stride: d.len(),
                dst_stride: d.len(),
                tail: None,
            })
            .collect();
        // SAFETY: both slices stay live during the synchronous call. The
        // chunks are disjoint and the equal lengths give matching tails.
        unsafe { copy_host(&mut copies) };
        return;
    }
    dst.copy_from_slice(src);
}

#[test]
fn weight_staging_preserves_unaligned_ranges_and_partial_stripes() {
    for len in [
        0,
        31,
        MIN_PARALLEL_BYTES - 1,
        MIN_PARALLEL_BYTES,
        (9 << 20) + 17,
    ] {
        let src: Vec<_> = (0..len + 1).map(|i| (i % 251) as u8).collect();
        let mut dst = vec![0xff; len + 6];
        stage_weight(&mut dst[3..3 + len], &src[1..]);
        assert_eq!(&dst[..3], &[0xff; 3]);
        assert_eq!(&dst[3..3 + len], &src[1..]);
        assert_eq!(&dst[3 + len..], &[0xff; 3]);
    }
}

#[test]
fn history_transfers_preserve_padding_and_append_per_head() {
    for width in [8, 1024 * 1024] {
        let stride = width + 12;
        let input: Vec<_> = (0..4 * width).map(|i| (i % 251) as u8).collect();
        let mut padded = vec![0xff; 4 * stride];
        let mut output = vec![0; 4 * (width + 4)];
        let tail = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let mut copies = Vec::new();
        for (src, dst) in input
            .chunks_exact(2 * width)
            .zip(padded.chunks_exact_mut(2 * stride))
        {
            copies.push(HostCopy {
                src: src.as_ptr(),
                dst: dst.as_mut_ptr(),
                rows: 2,
                bytes: width,
                src_stride: width,
                dst_stride: stride,
                tail: None,
            });
        }
        assert_eq!(independent_transfers(&copies), width == 1024 * 1024);
        // SAFETY: each pair of rows has its own chunk of padded storage.
        unsafe { copy_host(&mut copies) };
        copies.clear();
        for ((src, dst), delta) in padded
            .chunks_exact(2 * stride)
            .zip(output.chunks_exact_mut(2 * (width + 4)))
            .zip(tail.chunks_exact(8))
        {
            copies.push(HostCopy {
                src: src.as_ptr(),
                dst: dst.as_mut_ptr(),
                rows: 2,
                bytes: width,
                src_stride: stride,
                dst_stride: width + 4,
                tail: Some(delta.as_ptr()),
            });
        }
        assert_eq!(independent_transfers(&copies), width == 1024 * 1024);
        // SAFETY: four readable rows, each with a separate four-byte delta.
        unsafe { copy_host(&mut copies) };
        // A second transfer beginning inside the first transfer's final
        // delta must also be treated as an alias.
        copies[1].dst = copies[0].dst.wrapping_add(2 * (width + 4) - 1);
        assert!(!independent_transfers(&copies));
        for i in 0..4 {
            let row = &output[i * (width + 4)..(i + 1) * (width + 4)];
            assert_eq!(&row[..width], &input[i * width..(i + 1) * width]);
            assert_eq!(&row[width..], &tail[i * 4..(i + 1) * 4]);
            assert_eq!(&padded[i * stride + width..(i + 1) * stride], &[0xff; 12]);
        }
    }
}
