//! Compare the private page reader with a logical FP64 reference across
//! repeated and disjoint physical pages.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides};

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_grouped_long_history() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    for (keys, window) in [(32768, 0), (528, 37)] {
        compare::<32, 64>(backend.clone(), keys, window, 16, 5, false, 0)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_single_query_long_history() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    for (keys, window) in [(32768, 0), (8192, 0), (4112, 37)] {
        compare::<32, 64>(backend.clone(), keys, window, 1, 5, false, 0)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_single_query_disjoint_pages() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    compare::<128, 128>(backend, 8192, 0, 1, 1024, false, 0)
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_streamed_log_normalizers_match_fp64() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    for queries in [1, 16] {
        for (keys, window) in [(32768, 0), (528, 37)] {
            compare::<32, 64>(backend.clone(), keys, window, queries, 5, true, 0)?;
        }
    }
    compare::<128, 128>(backend, 8192, 0, 1, 1024, true, 0)
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_independent_pool_layouts() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    assert!(backend.builder_api.supports_subgroup());
    // Both score paths, one padded pool and one directly addressable
    // pool. Vary the physical page and both KV heads in each row.
    for keys in [48, 528] {
        let pages = 2 * (keys / 16);
        compare::<12, 7>(backend.clone(), keys, 0, 2, pages, false, 0)?;
        compare::<7, 12>(backend.clone(), keys, 0, 2, pages, false, 0)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_indexed_lookahead() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    assert!(backend.builder_api.supports_subgroup());
    // Materialized scores, streaming and streaming with log normalizers.
    for (keys, window, log) in [(48, 4, false), (528, 4, false), (32768, 0, true)] {
        compare::<32, 64>(backend.clone(), keys, window, 16, 5, log, 3)?;
    }
    Ok(())
}

fn compare<const D: usize, const V: usize>(
    backend: Arc<Backend>,
    keys: usize,
    window: i32,
    queries: usize,
    pages: usize,
    log_normalizer: bool,
    lookahead: usize,
) -> Result<()> {
    let spec = AttentionSpec {
        q_heads: None,
        kv_heads: None,
        right: Some(lookahead as i64),
        window,
        scale: Some(0.25),
        softcap: 3.0,
        mask_present: true,
        has_past: false,
        external_cache: true,
        present: false,
    };
    let columns = keys / 16;
    let mut inputs = vec![
        vec![2, 4, queries, D],
        vec![2, 2, keys, D],
        vec![2, 2, keys, V],
        vec![2, 1, 1, keys - 1],
        vec![],
        vec![],
        vec![2],
    ];
    let attention = spec.geometry(&inputs).unwrap();
    let output = attention.outputs[0].clone();
    let (geometry, mask) = (attention.geometry, attention.mask);
    inputs.drain(4..6);
    inputs[1] = vec![pages, 16, 2, D];
    inputs[2] = vec![pages, 16, 2, V];
    inputs.push(vec![2, columns]);
    let plan = Plan {
        inputs,
        output,
        geometry,
        mask,
        pages: Pages {
            count: pages as i32,
            size: 16,
            columns: columns as i32,
            mask_storage: MaskStorage::Packed,
            log_normalizer,
            bounds: None,
        },
        external_cache: true,
    };
    let kernel = plan.prepare(backend)?;
    let disjoint = pages == 2 * columns;
    let q: Vec<f32> = (0..8 * queries * D)
        .map(|i| {
            if disjoint {
                ((i * 17 % 43) as f32 - 21.) / 16.
            } else if i % D == D - 1 {
                (i / D % 13) as f32 - 6.
            } else {
                0.
            }
        })
        .collect();
    let k: Vec<f32> = (0..pages * 16 * 2 * D)
        .map(|i| {
            if disjoint {
                ((i * 29 % 1031) as f32 - 515.) / 512.
            } else {
                (i / D % 19) as f32 / 4. - 2.
            }
        })
        .collect();
    let v: Vec<f32> = (0..pages * 16 * 2 * V)
        .map(|i| ((i / V * 7 + i % V) % 29) as f32 / 16.)
        .collect();
    let blocks: Vec<i32> = (0..2 * columns)
        .map(|i| ((i * 3 + 1) % pages) as i32)
        .collect();
    let mask: Vec<u8> = (0..2 * (keys - 1))
        .map(|i| u8::from(i % 7 != 0 && i % 17 != 1))
        .collect();
    let first = if disjoint {
        [keys, keys - 11]
    } else {
        [keys, 9]
    };
    for lengths in [first, [0, keys - 31]] {
        let lengths64 = lengths.map(|n| n as i64);
        let ports = [
            (q.as_ptr().cast(), DataType::Float32),
            (k.as_ptr().cast(), DataType::Float32),
            (v.as_ptr().cast(), DataType::Float32),
            (mask.as_ptr().cast(), DataType::Bool),
            (lengths64.as_ptr().cast(), DataType::Int64),
            (blocks.as_ptr().cast(), DataType::Int32),
        ];
        let execute = || run(&plan, kernel.as_ref(), &ports);
        let mut z = log_normalizer.then(|| vec![f32::NAN; 8 * queries]);
        let out = execute_rows(&plan, kernel.as_ref(), &ports, z.as_deref_mut())?;
        if disjoint && !log_normalizer && lengths == first {
            // Include view setup, synchronous dispatch and Host result.
            // Compare the complete output outside each timed interval.
            let mut samples = Vec::new();
            for _ in 0..11 {
                let start = std::time::Instant::now();
                let repeated = execute()?;
                samples.push(start.elapsed().as_nanos());
                assert_eq!(out, repeated);
            }
            samples.sort_unstable();
            println!("disjoint median_ns={}", samples[5]);
        }
        for (row, actual) in out.chunks_exact(V).enumerate() {
            let batch = row / (4 * queries);
            let head = row / queries % 4;
            let origin_end = lengths[batch] + row % queries + 1;
            let end = (origin_end + lookahead)
                .saturating_sub(queries)
                .min(lengths[batch]);
            let start = if window == 0 {
                0
            } else {
                origin_end.saturating_sub(queries + window as usize)
            };
            // Collapse repeated physical rows only in the reference.
            let mut counts = vec![0u32; 16 * pages];
            for t in start..end.min(keys - 1) {
                if mask[batch * (keys - 1) + t] != 0 {
                    counts[blocks[batch * columns + t / 16] as usize * 16 + t % 16] += 1;
                }
            }
            let mut denom = 0.;
            let mut expected = [0_f64; V];
            for (token, n) in counts.into_iter().enumerate().filter(|&(_, n)| n > 0) {
                let idx = token * 2 + head / 2;
                let dot = (0..D)
                    .map(|d| f64::from(q[row * D + d]) * f64::from(k[idx * D + d]))
                    .sum::<f64>()
                    * 0.25;
                let w = (3. * (dot / 3.).tanh()).exp() * f64::from(n);
                denom += w;
                for (s, &x) in expected.iter_mut().zip(&v[idx * V..]) {
                    *s += w * f64::from(x);
                }
            }
            if let Some(z) = &z {
                let log = f64::from(z[row]);
                let expected_log = denom.ln();
                assert!(
                    log == expected_log || (log - expected_log).abs() < 3e-4,
                    "row {row}, {lengths:?}, log Z {log} vs {expected_log}"
                );
            }
            for (&x, s) in actual.iter().zip(expected) {
                let y = if denom > 0. { s / denom } else { 0. };
                assert!(
                    (f64::from(x) - y).abs() < 3e-4,
                    "row {row}, {lengths:?}, {x} vs {y}"
                );
            }
        }
    }
    Ok(())
}

pub(super) fn run(
    plan: &Plan,
    kernel: &dyn Kernel,
    ports: &[(*const c_void, DataType)],
) -> Result<Vec<f32>> {
    execute_rows(plan, kernel, ports, None)
}

fn execute_rows(
    plan: &Plan,
    kernel: &dyn Kernel,
    ports: &[(*const c_void, DataType)],
    z: Option<&mut [f32]>,
) -> Result<Vec<f32>> {
    assert_eq!(ports.len(), plan.inputs.len());
    let strides: Vec<_> = plan
        .inputs
        .iter()
        .map(|s| compute_contiguous_strides(s).unwrap())
        .collect();
    let output_strides = compute_contiguous_strides(&plan.output).unwrap();
    let mut out = vec![f32::NAN; plan.output.iter().product()];
    let inputs = ports
        .iter()
        .copied()
        .enumerate()
        .map(|(i, (p, d))| {
            TensorView::new(
                DevicePtr(p),
                d,
                &plan.inputs[i],
                &strides[i],
                DeviceId::cpu(),
            )
        })
        .collect::<Vec<_>>();
    let context = TensorMut::new(
        DevicePtrMut(out.as_mut_ptr().cast()),
        DataType::Float32,
        &plan.output,
        &output_strides,
        DeviceId::cpu(),
    );
    if let Some(z) = z {
        let mut shape = plan.output.clone();
        shape[3] = 1;
        let strides_z = compute_contiguous_strides(&shape).unwrap();
        assert_eq!(z.len(), shape.iter().product::<usize>());
        let reduction = TensorMut::new(
            DevicePtrMut(z.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides_z,
            DeviceId::cpu(),
        );
        kernel.execute(&inputs, &mut [context, reduction])?;
    } else {
        kernel.execute(&inputs, &mut [context])?;
    }
    Ok(out)
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_bias_and_unmasked_rows_skip_zero_weight_values() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    let q = [0f32; 2 * 5 * 3];
    let k = vec![0f32; 512 * 3];
    let mut v = vec![f32::NAN; 512 * 5];
    v[..5].fill(2.);
    v[5..10].fill(6.);
    v[41 * 5..42 * 5].fill(12.);
    let table = [0i32];
    let fp = DataType::Float32;
    let mut bias = vec![f32::NEG_INFINITY; 2 * 5 * 511];
    for (h, rows) in bias.chunks_exact_mut(5 * 511).enumerate() {
        // A visible NaN value in a finite-score slot must be ignored
        // when two positive infinities in separate tiles win the row.
        rows[2] = 0.;
        rows[h] = f32::INFINITY;
        rows[41] = f32::INFINITY;
        rows[511 + 75] = f32::NAN;
        // Row two is entirely hidden. Row three has equal finite logits.
        rows[3 * 511..3 * 511 + 2].fill(0.);
        rows[4 * 511 + h] = 0.;
        rows[4 * 511 + 75] = -1000.;
    }
    // Repeat the same ten rows as ten independent decode heads. The
    // fixed bank has no lengths and must use the top-left causal origin.
    for (queries, live, biased, right) in [
        (5, true, false, None),
        (5, true, true, None),
        (1, true, false, None),
        (1, true, true, None),
        (1, false, false, Some(0)),
        (1, false, false, Some(1)),
        (1, false, true, None),
    ] {
        let heads = 10 / queries;
        let spec = AttentionSpec {
            q_heads: None,
            kv_heads: None,
            right,
            window: -1,
            scale: None,
            softcap: 0.,
            mask_present: biased,
            has_past: false,
            external_cache: live,
            present: false,
        };
        let lengths = [if biased { 512i64 } else { 2 }];
        let mut inputs = vec![
            vec![1, heads, queries, 3],
            vec![1, 1, 512, 3],
            vec![1, 1, 512, 5],
            vec![1, heads, queries, 511],
            vec![],
            vec![],
            vec![1],
        ];
        let mut ports = vec![
            (q.as_ptr().cast(), fp),
            (k.as_ptr().cast(), fp),
            (v.as_ptr().cast(), fp),
        ];
        if biased {
            ports.push((bias.as_ptr().cast(), fp));
        }
        if live {
            ports.push((lengths.as_ptr().cast(), DataType::Int64));
        } else {
            inputs.truncate(3 + usize::from(biased));
        }
        ports.push((table.as_ptr().cast(), DataType::Int32));
        let attention = spec.geometry(&inputs).unwrap();
        let (geometry, mask, output) = (
            attention.geometry,
            attention.mask,
            attention.outputs[0].clone(),
        );
        if live {
            inputs.drain(3 + usize::from(biased)..6);
        }
        inputs[1].swap(1, 2);
        inputs[2].swap(1, 2);
        inputs.push(vec![1, 1]);
        let plan = Plan {
            inputs,
            output,
            geometry,
            mask,
            pages: Pages {
                count: 1,
                size: 512,
                columns: 1,
                mask_storage: MaskStorage::Bias,
                log_normalizer: true,
                bounds: None,
            },
            external_cache: live,
        };
        let kernel = plan.prepare(backend.clone())?;
        let mut z = [f32::NAN; 10];
        let out = execute_rows(&plan, kernel.as_ref(), &ports, Some(&mut z))?;
        for (i, row) in out.chunks_exact(5).enumerate() {
            let h = i / 5;
            let log = if biased {
                [f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 2f32.ln(), 0.][i % 5]
            } else if live || right == Some(1) {
                2f32.ln()
            } else {
                0.
            };
            assert!(
                log == z[i] || (log.is_nan() && z[i].is_nan()) || (z[i] - log).abs() < 1e-6,
                "row {i}, log Z {} vs {log}",
                z[i]
            );
            let want = if biased {
                [[7., f32::NAN, 0., 4., 2.], [9., f32::NAN, 0., 4., 6.]][h][i % 5]
            } else if live || right == Some(1) {
                4.
            } else {
                2.
            };
            assert!(
                row.iter()
                    .all(|&x| x == want || (x.is_nan() && want.is_nan())),
                "row {i} {row:?} vs {want}"
            );
        }
    }
    Ok(())
}
