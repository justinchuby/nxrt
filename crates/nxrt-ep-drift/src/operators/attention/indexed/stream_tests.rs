//! Compare the private page reader with a logical FP64 reference. The
//! physical pool is deliberately much smaller than either logical table.
use super::*;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{DeviceId, compute_contiguous_strides};

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_grouped_long_history() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    for (keys, window) in [(32768, 0), (528, 37)] {
        compare(backend.clone(), keys, window)?;
    }
    Ok(())
}

fn compare(backend: Arc<Backend>, keys: usize, window: i32) -> Result<()> {
    let spec = AttentionSpec {
        q_heads: None,
        kv_heads: None,
        causal: true,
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
        vec![2, 4, 16, 32],
        vec![2, 2, keys, 32],
        vec![2, 2, keys, 64],
        vec![2, 1, 1, keys - 1],
        vec![],
        vec![],
        vec![2],
    ];
    let attention = spec.geometry(&inputs).unwrap();
    let output = attention.outputs[0].clone();
    let (geometry, mask) = (attention.geometry, attention.mask);
    inputs.drain(4..6);
    inputs[1] = vec![5, 16, 2, 32];
    inputs[2] = vec![5, 16, 2, 64];
    inputs.push(vec![2, columns]);
    let plan = Plan {
        inputs,
        output,
        geometry,
        mask,
        pages: Pages {
            count: 5,
            size: 16,
            columns: columns as i32,
            boolean_mask: true,
        },
        external_cache: true,
    };
    let kernel = plan.prepare(backend)?;
    let q: Vec<f32> = (0..128 * 32)
        .map(|i| {
            if i % 32 == 31 {
                (i / 32 % 13) as f32 - 6.
            } else {
                0.
            }
        })
        .collect();
    let k: Vec<f32> = (0..160 * 32)
        .map(|i| (i / 32 % 19) as f32 / 4. - 2.)
        .collect();
    let v: Vec<f32> = (0..160 * 64)
        .map(|i| ((i / 64 * 7 + i % 64) % 29) as f32 / 16.)
        .collect();
    let blocks: Vec<i32> = (0..2 * columns).map(|i| ((i * 3 + 1) % 5) as i32).collect();
    let mask: Vec<u8> = (0..2 * (keys - 1))
        .map(|i| u8::from(i % 7 != 0 && i % 17 != 1))
        .collect();
    for lengths in [[keys, 9], [0, keys - 31]] {
        let lengths64 = lengths.map(|n| n as i64);
        let out = run(
            &plan,
            kernel.as_ref(),
            &[
                (q.as_ptr().cast(), DataType::Float32),
                (k.as_ptr().cast(), DataType::Float32),
                (v.as_ptr().cast(), DataType::Float32),
                (mask.as_ptr().cast(), DataType::Bool),
                (lengths64.as_ptr().cast(), DataType::Int64),
                (blocks.as_ptr().cast(), DataType::Int32),
            ],
        )?;
        for (row, actual) in out.chunks_exact(64).enumerate() {
            let batch = row / 64;
            let head = row / 16 % 4;
            let end = (lengths[batch] + row % 16 + 1).saturating_sub(16);
            let start = if window == 0 {
                0
            } else {
                end.saturating_sub(window as usize)
            };
            // Collapse repeated physical rows only in the reference.
            let mut counts = [0u32; 80];
            for t in start..end.min(keys - 1) {
                if mask[batch * (keys - 1) + t] != 0 {
                    counts[blocks[batch * columns + t / 16] as usize * 16 + t % 16] += 1;
                }
            }
            let mut denom = 0.;
            let mut expected = [0_f64; 64];
            for (token, n) in counts.into_iter().enumerate().filter(|&(_, n)| n > 0) {
                let idx = token * 2 + head / 2;
                let dot = f64::from(q[row * 32 + 31]) * f64::from(k[idx * 32 + 31]) * 0.25;
                let w = (3. * (dot / 3.).tanh()).exp() * f64::from(n);
                denom += w;
                for (s, &x) in expected.iter_mut().zip(&v[idx * 64..]) {
                    *s += w * f64::from(x);
                }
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

fn run(plan: &Plan, kernel: &dyn Kernel, ports: &[(*const c_void, DataType)]) -> Result<Vec<f32>> {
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
    kernel.execute(
        &inputs,
        &mut [TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &plan.output,
            &output_strides,
            DeviceId::cpu(),
        )],
    )?;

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
        rows[511] = f32::NAN;
        // Row two is entirely hidden. Row three has equal finite logits.
        rows[3 * 511..3 * 511 + 2].fill(0.);
        rows[4 * 511 + h] = 0.;
        rows[4 * 511 + 2] = -1000.;
    }
    for biased in [false, true] {
        let spec = AttentionSpec {
            q_heads: None,
            kv_heads: None,
            causal: false,
            window: -1,
            scale: None,
            softcap: 0.,
            mask_present: biased,
            has_past: false,
            external_cache: true,
            present: false,
        };
        let lengths = [if biased { 512i64 } else { 2 }];
        let mut inputs = vec![
            vec![1, 2, 5, 3],
            vec![1, 1, 512, 3],
            vec![1, 1, 512, 5],
            vec![1, 2, 5, 511],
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
        ports.extend([
            (lengths.as_ptr().cast(), DataType::Int64),
            (table.as_ptr().cast(), DataType::Int32),
        ]);
        let attention = spec.geometry(&inputs).unwrap();
        let (geometry, mask, output) = (
            attention.geometry,
            attention.mask,
            attention.outputs[0].clone(),
        );
        inputs.drain(3 + usize::from(biased)..6);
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
                boolean_mask: false,
            },
            external_cache: true,
        };
        let kernel = plan.prepare(backend.clone())?;
        let out = run(&plan, kernel.as_ref(), &ports)?;
        for (i, row) in out.chunks_exact(5).enumerate() {
            let h = i / 5;
            let want = if biased {
                [[7., f32::NAN, 0., 4., 2.], [9., f32::NAN, 0., 4., 6.]][h][i % 5]
            } else {
                4.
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
