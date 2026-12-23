//! Synchronous transfers between live host buffers and Drift-owned storage.
#[cfg(any(target_vendor = "apple", test))]
const MIN_PARALLEL_BYTES: usize = 4 << 20;

#[derive(Clone, Copy)]
pub(super) enum Tail {
    Contiguous(*const u8),
    // BSH source. Each destination row holds one batch/head pair.
    Packed {
        data: *const u8,
        heads: usize,
        tokens: usize,
    },
}

pub(super) struct HostCopy {
    pub(super) src: *const u8,
    pub(super) dst: *mut u8,
    pub(super) rows: usize,
    pub(super) bytes: usize,
    pub(super) src_stride: usize,
    pub(super) dst_stride: usize,
    pub(super) prefix: Prefix,
    pub(super) tail: Option<Tail>,
}

pub(super) enum Prefix {
    Copy,
    // Validate the initialized prefix without publishing a dense present.
    Refresh {
        populated: usize,
    },
    // Write the dense present while validating the padded device buffer.
    Mirror {
        output: *mut u8,
        stride: usize,
        populated: usize,
    },
    // The dense prefix is complete. Append only the newly computed tail.
    Published,
}

// A fork or speculative correction can replace just the end of a long
// history. Bound redundant writes to one block per change.
// The address alone never proves that a prefix is still valid.
const HISTORY_BLOCK: usize = 4096;

// SAFETY: output must be writable for src.len() bytes and disjoint from
// both slices. The destination is initialized device-shared storage.
unsafe fn mirror_row(dst: &mut [u8], src: &[u8], output: *mut u8, populated: usize) -> usize {
    // Fold bytewise differences into the same pass as the mandatory
    // dense output write. Compare bits to preserve signed zeros and NaNs.
    let checked = populated / 8 * 8;
    let mut written = 0;
    for (i, (input, history)) in src[..checked]
        .chunks(HISTORY_BLOCK)
        .zip(dst[..checked].chunks_mut(HISTORY_BLOCK))
        .enumerate()
    {
        let mut diff = 0u64;
        let (a, _) = input.as_chunks::<8>();
        let (b, _) = history.as_chunks::<8>();
        // SAFETY: this block lies within the supplied dense output row.
        let out = unsafe { output.add(i * HISTORY_BLOCK).cast::<[u8; 8]>() };
        for (j, (&x, &y)) in a.iter().zip(b).enumerate() {
            // SAFETY: each chunk covers eight bytes within this block.
            unsafe { out.add(j).write(x) };
            diff |= u64::from_ne_bytes(x) ^ u64::from_ne_bytes(y);
        }
        if diff != 0 {
            history.copy_from_slice(input);
            written += input.len();
        }
    }
    // SAFETY: disjoint suffix within the same output row.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.as_ptr().add(checked),
            output.add(checked),
            src.len() - checked,
        )
    };
    if dst[checked..populated] != src[checked..populated] {
        dst[checked..populated].copy_from_slice(&src[checked..populated]);
        written += populated - checked;
    }
    dst[populated..].copy_from_slice(&src[populated..]);
    written + (src.len() - populated)
}

fn refresh_row(dst: &mut [u8], src: &[u8], populated: usize) -> usize {
    let mut written = 0;
    for (input, history) in src[..populated]
        .chunks(HISTORY_BLOCK)
        .zip(dst[..populated].chunks_mut(HISTORY_BLOCK))
    {
        if input != history {
            history.copy_from_slice(input);
            written += input.len();
        }
    }
    dst[populated..].copy_from_slice(&src[populated..]);
    written + (src.len() - populated)
}

impl HostCopy {
    // SAFETY: each source row and optional delta must be readable and
    // disjoint from its exclusively writable destination. The requested
    // range must be a subset of 0..self.rows. Refresh and Mirror require
    // initialized destination rows and populated <= bytes. Packed tails
    // require positive heads and tokens dividing rows and the per-row
    // tail size respectively.
    unsafe fn run(&self, rows: std::ops::Range<usize>) {
        for i in rows {
            // SAFETY: the caller checked both row layouts and the delta extent.
            unsafe {
                let dst = self.dst.add(i * self.dst_stride);
                let src = self.src.add(i * self.src_stride);
                match self.prefix {
                    Prefix::Copy => std::ptr::copy_nonoverlapping(src, dst, self.bytes),
                    Prefix::Refresh { populated } => {
                        refresh_row(
                            std::slice::from_raw_parts_mut(dst, self.bytes),
                            std::slice::from_raw_parts(src, self.bytes),
                            populated,
                        );
                    }
                    Prefix::Published => (),
                    Prefix::Mirror {
                        output,
                        stride,
                        populated,
                    } => {
                        mirror_row(
                            std::slice::from_raw_parts_mut(dst, self.bytes),
                            std::slice::from_raw_parts(src, self.bytes),
                            output.add(i * stride),
                            populated,
                        );
                    }
                }
                if let Some(tail) = self.tail {
                    let n = self.dst_stride - self.bytes;
                    let end = dst.add(self.bytes);
                    match tail {
                        Tail::Contiguous(data) => {
                            std::ptr::copy_nonoverlapping(data.add(i * n), end, n)
                        }
                        Tail::Packed {
                            data,
                            heads,
                            tokens,
                        } => {
                            let depth = n / tokens;
                            let first = i / heads * tokens * heads + i % heads;
                            for t in 0..tokens {
                                let src = data.add((first + t * heads) * depth);
                                std::ptr::copy_nonoverlapping(src, end.add(t * depth), depth);
                            }
                        }
                    }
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
            .filter(|r| !matches!(r.prefix, Prefix::Published))
            .map(|r| (r.bytes * r.rows) as u64)
            .sum::<u64>()
            >= MIN_PARALLEL_BYTES as u64
        && copies.iter().all(|job| job.dst_stride >= job.bytes)
        && copies.iter().enumerate().all(|(i, job)| {
            copies[..i].iter().all(|prev| {
                let (a, b) = (prev.dst.addr(), job.dst.addr());
                a + prev.rows * prev.dst_stride <= b || b + job.rows * job.dst_stride <= a
            })
        })
}

// Spread large multi-row ports across workers without splitting a row
// away from its appended token. Small transfers retain one job per port.
#[cfg(any(target_vendor = "apple", test))]
fn parts_per_port(copies: &[HostCopy]) -> usize {
    const MAX_JOBS: usize = 32;
    const MIN_ROW_BYTES: usize = 2 << 20;
    let budget = MAX_JOBS / copies.len().max(1);
    copies
        .iter()
        .fold(budget, |parts, job| {
            if job.bytes < MIN_ROW_BYTES {
                1
            } else {
                parts.min(job.rows)
            }
        })
        .max(1)
}

#[cfg(any(target_vendor = "apple", test))]
fn row_range(rows: usize, parts: usize, part: usize) -> std::ops::Range<usize> {
    let width = rows / parts;
    let extra = rows % parts;
    let start = width * part + part.min(extra);
    start..start + width + usize::from(part < extra)
}

// SAFETY: source and destination rows and optional tails must have their
// declared extents and stay live until return. For Refresh and Mirror the
// destination must be initialized, populated <= bytes, and each mirrored
// output row must be writable and disjoint from every other read or write.
// All reads must be disjoint from all writes. Overlapping destinations preserve submission order.
pub(super) unsafe fn copy_host(copies: &mut [HostCopy]) {
    #[cfg(target_vendor = "apple")]
    if independent_transfers(copies) {
        use std::ffi::c_void;
        struct Batch<'a> {
            copies: &'a [HostCopy],
            parts: usize,
        }
        unsafe extern "C-unwind" fn copy(ctx: *mut c_void, index: usize) {
            // SAFETY: the batch is immutable until synchronous apply returns.
            let batch = unsafe { &*ctx.cast::<Batch<'_>>() };
            let job = &batch.copies[index / batch.parts];
            let part = index % batch.parts;
            let rows = row_range(job.rows, batch.parts, part);
            // SAFETY: ports are disjoint and each partition owns whole
            // rows, including their tails, with no overlapping writes.
            unsafe { job.run(rows) };
        }
        let mut batch = Batch {
            copies,
            parts: parts_per_port(copies),
        };
        // SAFETY: synchronous dispatch joins all copies before returning.
        // Only the descriptors and disjoint host ranges cross threads.
        unsafe {
            dispatch2::DispatchQueue::apply_f(
                copies.len() * batch.parts,
                None,
                std::ptr::from_mut(&mut batch).cast(),
                copy,
            )
        };
        return;
    }
    for job in copies {
        // SAFETY: guaranteed by the caller.
        unsafe { job.run(0..job.rows) };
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
                prefix: Prefix::Copy,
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
fn large_ports_share_a_bounded_partition_count_and_cover_each_row_once() {
    let descriptor = |rows| HostCopy {
        src: std::ptr::null(),
        dst: std::ptr::null_mut(),
        rows,
        bytes: 2 << 20,
        src_stride: 2 << 20,
        dst_stride: (2 << 20) + 4,
        prefix: Prefix::Copy,
        tail: None,
    };
    let mut copies = [descriptor(2), descriptor(5)];
    let parts = parts_per_port(&copies);
    assert_eq!(parts, 2);
    for copy in &copies {
        let rows = (0..parts).flat_map(|i| row_range(copy.rows, parts, i));
        assert!(rows.eq(0..copy.rows));
    }
    copies[0].bytes -= 1;
    assert_eq!(parts_per_port(&copies), 1);
    let many = [descriptor(32), descriptor(33), descriptor(34)];
    assert!(parts_per_port(&many) * many.len() <= 32);
}

#[test]
fn history_transfers_preserve_padding_and_append_per_head() {
    for width in [8, 1024 * 1024, 2 * 1024 * 1024 + 3] {
        let stride = width + 12;
        let input: Vec<_> = (0..4 * width).map(|i| (i % 251) as u8).collect();
        let mut padded = vec![0xff; 4 * stride];
        // One unchanged row and one substituted row per port. Exercise
        // both the serial and partitioned paths with an uncached suffix.
        for row in [0, 2] {
            padded[row * stride..row * stride + width / 2]
                .copy_from_slice(&input[row * width..row * width + width / 2]);
        }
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
                prefix: Prefix::Copy,
                tail: None,
            });
        }
        assert_eq!(independent_transfers(&copies), width >= 1024 * 1024);
        assert_eq!(
            parts_per_port(&copies),
            if width >= 2 << 20 { 2 } else { 1 }
        );
        copies[0].dst_stride = width - 1;
        assert!(!independent_transfers(&copies));
        copies[0].dst_stride = stride;
        for (copy, chunk) in copies
            .iter_mut()
            .zip(output.chunks_exact_mut(2 * (width + 4)))
        {
            copy.prefix = Prefix::Mirror {
                output: chunk.as_mut_ptr(),
                stride: width + 4,
                populated: width / 2,
            };
        }
        // SAFETY: each pair owns separate padded and dense output rows.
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
                prefix: Prefix::Published,
                tail: Some(Tail::Contiguous(delta.as_ptr())),
            });
        }
        assert!(!independent_transfers(&copies));
        // SAFETY: four readable rows, each with a separate four-byte delta.
        unsafe { copy_host(&mut copies) };
        for copy in &mut copies {
            copy.prefix = Prefix::Copy;
        }
        assert_eq!(independent_transfers(&copies), width >= 1024 * 1024);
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

#[test]
fn packed_append_interleaves_tokens_directly_into_each_batch_head() {
    let history = [1u8, 2, 3, 4];
    let data: Vec<u8> = (10..34).collect();
    let mut dst = [0u8; 28];
    let mut copy = HostCopy {
        src: history.as_ptr(),
        dst: dst.as_mut_ptr(),
        rows: 4,
        bytes: 1,
        src_stride: 1,
        dst_stride: 7,
        prefix: Prefix::Copy,
        tail: Some(Tail::Packed {
            data: data.as_ptr(),
            heads: 2,
            tokens: 3,
        }),
    };
    // SAFETY: four disjoint rows each hold one history byte and three two-byte tokens.
    unsafe { copy_host(std::slice::from_mut(&mut copy)) };
    assert_eq!(
        dst,
        [
            1, 10, 11, 14, 15, 18, 19, 2, 12, 13, 16, 17, 20, 21, 3, 22, 23, 26, 27, 30, 31, 4, 24,
            25, 28, 29, 32, 33
        ]
    );
}

#[test]
fn resident_history_stages_only_growth_and_revalidates_changed_rows() {
    for element_bytes in [2, 4] {
        let token = 8 * element_bytes;
        let mut history = vec![0u8; 11 * token];
        let mut input = (0..history.len()).map(|i| i as u8).collect::<Vec<_>>();
        let stage_row = |dst: &mut [u8], src: &[u8], prefix| {
            let mut output = vec![0xff; src.len()];
            // SAFETY: freshly allocated output is disjoint and sized to src.
            let written = unsafe { mirror_row(dst, src, output.as_mut_ptr(), prefix) };
            assert_eq!(output, src);
            written
        };
        let mut read_only = history.clone();
        let mut previous = 0;
        for length in [4, 5, 8, 8, 3, 6, 11] {
            let end = length * token;
            let prefix = previous.min(end);
            assert_eq!(
                stage_row(&mut history[..end], &input[..end], prefix),
                end - prefix
            );
            assert_eq!(
                refresh_row(&mut read_only[..end], &input[..end], prefix),
                end - prefix
            );
            assert_eq!(read_only[..end], input[..end]);
            assert_eq!(history[..end], input[..end]);
            previous = end;
        }
        // Same pointer, same shape, different prefix (including sign bit).
        input[token - 1] ^= 0x80;
        assert_eq!(stage_row(&mut history, &input, previous), previous);
        assert_eq!(history, input);
        assert_eq!(stage_row(&mut history, &input, previous), 0);
        assert_eq!(refresh_row(&mut read_only, &input, previous), previous);
        assert_eq!(read_only, input);
        assert_eq!(refresh_row(&mut read_only, &input, previous), 0);
    }
}

#[test]
fn forked_history_only_rewrites_changed_blocks_and_growth() {
    let block = HISTORY_BLOCK;
    let mut input = vec![0x55; 5 * block + 23];
    let mut history = input.clone();
    let mut read_only = input.clone();
    let mut output = vec![0; input.len() + 2];
    for (prefix, changed, expected) in [
        (5 * block, block + 1, block + 23),
        (5 * block + 16, 5 * block + 15, 23),
        (5 * block + 16, 5 * block - 1, block + 7),
    ] {
        input[changed] ^= 0x80;
        // SAFETY: the unaligned output has a guard byte on either side.
        let written = unsafe { mirror_row(&mut history, &input, output[1..].as_mut_ptr(), prefix) };
        assert_eq!(written, expected);
        assert_eq!(refresh_row(&mut read_only, &input, prefix), expected);
        assert_eq!(history, input);
        assert_eq!(read_only, input);
        assert_eq!(output[1..=input.len()], input);
        assert_eq!((output[0], output[input.len() + 1]), (0, 0));
    }
    // A rebind may change disjoint blocks, leaving the middle intact.
    input[0] ^= 1;
    input[4 * block] ^= 2;
    for expected in [2 * block, 0] {
        // SAFETY: output owns at least input.len() disjoint bytes.
        let written = unsafe { mirror_row(&mut history, &input, output.as_mut_ptr(), input.len()) };
        assert_eq!(written, expected);
        assert_eq!(refresh_row(&mut read_only, &input, input.len()), expected);
        assert_eq!(history, input);
        assert_eq!(read_only, input);
        assert_eq!(output[..input.len()], input);
    }
}
