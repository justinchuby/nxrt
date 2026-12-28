//! End-to-end fixed-program handoff. Run with docs/validation/state-kv/ane_handoff.py.
use super::{Result, fp16_pair};
use crate::feedback::funding_tests::{Books, FRESH, Traffic, take_traffic};
use half::f16;
use nxrt_ep_api::{
    DevicePtr, DevicePtrMut, ExecutionProvider, TensorMut, TensorView,
    state_region::FeedbackCapacity,
};
use nxrt_ir::{DataType::Float16, DeviceId, compute_contiguous_strides};
use nxrt_memory_api::DeviceKey;
use nxrt_session::{
    HostTensorAllocator,
    state::{
        BundleOwner, FixedBundleBinding, FixedBundleProgram, ResidentTransfer,
        ResidentTransferLimits, StateHandle,
    },
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Shared,
    Bridge,
    Standby,
}

const WARM: usize = 20;
const SAMPLES: usize = 100;

#[test]
#[ignore = "Apple Silicon, run the optimized binary with ane_handoff.py under the Darwin lock"]
fn alternate() -> Result<()> {
    let name = std::env::var("NXRT_HANDOFF_ROUTE")?;
    let route = match name.as_str() {
        "shared" | "fresh" => Route::Shared,
        "bridge" => Route::Bridge,
        "standby" => Route::Standby,
        _ => {
            return Err(
                format!("unknown handoff {name:?}, use shared, fresh, bridge or standby").into(),
            );
        }
    };
    let width: usize = std::env::var("NXRT_HANDOFF_WIDTH")?.parse()?;
    assert!(matches!(width, 16 | 512));
    let shape = [1, 64, 1, width];
    let strides = compute_contiguous_strides(&shape)?;
    let elements = shape.iter().product::<usize>();
    let field = elements * size_of::<f16>();
    let bytes = 2 * field;
    let graph = fp16_pair::shaped("Add", &shape)?;
    let owner = BundleOwner::new();
    let bindings = [FixedBundleBinding {
        input: "prior",
        slot: "pair",
        owner: &owner,
    }];
    let source = Books::new(DeviceKey::HOST);
    let other = Books::new(DeviceKey::HOST);
    let target = if route == Route::Shared {
        &source
    } else {
        &other
    };
    let memory = source.checkpoint_memory()?;
    let resources =
        nxrt_ep_cpu::CpuMemoryResources::default().with_buffer_memory(memory.clone())?;
    let host = HostTensorAllocator::new(Arc::new(
        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)?,
    ))?;
    let compile = |books: &Books| -> Result<FixedBundleProgram> {
        let mut ep =
            crate::AneExecutionProvider::default().with_feedback_funding(books.funding.clone())?;
        ep.initialize(&Default::default())?;
        let choice = FixedBundleProgram::select(
            &graph,
            &[&ep],
            FeedbackCapacity {
                banks: 2,
                lanes: 1,
                max_buffer_bytes: 1 << 20,
            },
            &bindings,
        )?;
        choice
            .program
            .ok_or_else(|| format!("ANE declined fixed feedback: {:?}", choice.declines).into())
    };
    // Includes initialization, lowering, compilation, binding and pool allocation.
    let setup = Instant::now();
    let mut programs = [compile(&source)?, compile(target)?];
    let prepare_ns = setup.elapsed().as_nanos();
    let storage = programs[0].storage();
    let peer = programs[1].storage();
    assert_eq!(peer.state_bytes, bytes);
    assert_eq!(storage.bank_bytes, peer.bank_bytes);
    assert_eq!(storage.staging_bytes, peer.staging_bytes);
    assert_eq!(storage.state_bytes, bytes);
    let pool = storage.bank_bytes + storage.staging_bytes;
    let primary = if route == Route::Shared {
        2 * pool
    } else {
        pool
    };
    let extra = match route {
        Route::Shared => 0,
        Route::Bridge => bytes,
        Route::Standby => 2 * bytes,
    };
    source.check(primary);
    other.check(2 * pool - primary);
    source.limit(primary + extra);
    other.limit(2 * pool - primary);

    let mut a = vec![f16::ZERO; elements];
    let mut b: Vec<_> = (0..elements)
        .map(|i| f16::from_f32((i % 31 + 1) as f32))
        .collect();
    let inputs = [vec![f16::ONE; elements], vec![f16::NEG_ONE; elements]];
    let mut y = vec![f16::ZERO; elements];
    let view = |v: &[f16]| {
        TensorView::new(
            DevicePtr(v.as_ptr().cast()),
            Float16,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
    };
    let out = |v: &mut [f16]| {
        TensorMut::new(
            DevicePtrMut(v.as_mut_ptr().cast()),
            Float16,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
    };

    let seed = Instant::now();
    let initial = programs[0].seed(&[view(&a), view(&b)])?;
    let head = StateHandle::new(if route == Route::Standby {
        initial.with_host_standby(&host, bytes)?
    } else {
        initial
    });
    let seed_ns = seed.elapsed().as_nanos();
    let limits = ResidentTransferLimits {
        host_staging: if route == Route::Bridge { bytes } else { 0 },
        device_inputs: if route == Route::Shared { 0 } else { bytes },
    };
    let expected = match route {
        Route::Shared => ResidentTransfer::Shared { bytes },
        Route::Bridge => ResidentTransfer::ViaHost {
            bytes_per_direction: bytes,
            peak_staging_bytes: bytes,
        },
        Route::Standby => ResidentTransfer::Checkpoint {
            upload_bytes: bytes,
        },
    };
    let copied = if route == Route::Shared { 0 } else { bytes };
    let traffic = Traffic {
        seed: copied,
        read: copied,
        input: field,
        output: field,
        private_caches: 0,
    };
    take_traffic();
    FRESH.set(name == "fresh");
    let mut caches = 0;
    let mut samples = Vec::with_capacity(SAMPLES);
    for i in 0..WARM + SAMPLES {
        let step = &mut programs[1 - i % 2];
        y.fill(f16::NAN);
        let input = [view(&inputs[i % 2])];
        let mut outputs = [out(&mut y)];
        // Measure one transaction from reservation to publication. Submit
        // includes route planning, synchronous copies and enqueue. Wait
        // blocks for the completion notification. Finish observes errors
        // and delivers the ordinary result. Save includes the optional
        // standby and committing the successor, including old-head release.
        let start = Instant::now();
        let plan = step.plan_step(head.reserve(&head.version()?)?)?;
        let transfer = plan.transfer();
        let pending = plan.submit(&host, limits, &input)?;
        let queued = Instant::now();
        assert!(pending.wait_timeout(Duration::from_secs(10)));
        let done = Instant::now();
        let ready = pending.finish(&mut outputs)?;
        let delivered = Instant::now();
        let ready = if route == Route::Standby {
            ready.with_host_standby(&host, bytes)?
        } else {
            ready
        };
        let pin = ready.publish()?;
        let end = Instant::now();

        assert_eq!(transfer, expected);
        let observed = take_traffic();
        caches += observed.private_caches;
        assert_eq!(
            observed,
            Traffic {
                private_caches: usize::from(route == Route::Shared && (i < 2 || FRESH.get())),
                ..traffic
            }
        );
        assert_eq!(pin.version().epoch(), (i + 1) as u64);
        assert_eq!(pin.host_standby().is_some(), route == Route::Standby);
        // x alternates +1, -1. a += x, b += a, y = b + x. All values
        // are exact FP16 integers. Check every element outside the timers.
        let delta = i / 2 + 1;
        let offset = if i % 2 == 0 { delta + 1 } else { delta - 1 };
        assert!(
            y.iter()
                .enumerate()
                .all(|(j, &v)| v.to_f32() == (j % 31 + 1 + offset) as f32),
            "output mismatch at step {i}"
        );
        let times = [
            queued - start,
            done - queued,
            delivered - done,
            end - delivered,
            end - start,
        ]
        .map(|v| v.as_nanos());
        if i == 0 {
            eprintln!("first_ns={}", times[4]);
        }
        if i >= WARM {
            samples.push(times);
        }
    }
    head.pin()?.get().read(&mut [out(&mut a), out(&mut b)])?;
    assert!(a.iter().all(|&value| value == f16::ZERO));
    assert!(
        b.iter()
            .enumerate()
            .all(|(i, &value)| value.to_f32() == (i % 31 + 1 + (SAMPLES + WARM) / 2) as f32)
    );

    FRESH.set(false);
    let idle = memory.retained_bytes();
    let active = if route == Route::Standby { bytes } else { 0 };
    source.check(primary + active + idle as usize);
    other.check(2 * pool - primary);
    drop((head, programs));
    memory.trim_idle(u64::MAX)?;
    source.check(0);
    other.check(0);
    eprintln!(
        "verified route={name} bytes={bytes} steps={} caches={caches} pool_bytes={} grant_limit={} idle_bytes={idle} prepare_ns={prepare_ns} seed_ns={seed_ns}",
        SAMPLES + WARM,
        2 * pool,
        2 * pool + extra
    );
    eprintln!(
        "copies seed={} read={} input={} output={}",
        traffic.seed, traffic.read, traffic.input, traffic.output
    );
    for (column, phase) in ["submit", "wait", "finish", "save", "total"]
        .iter()
        .enumerate()
    {
        samples.sort_unstable_by_key(|row| row[column]);
        let [p50, p95, p99] = [49, 94, 98].map(|index| samples[index][column]);
        eprintln!("phase={phase} p50_ns={p50} p95_ns={p95} p99_ns={p99}");
    }
    Ok(())
}
