//! Compare four ways to run two fenced steps. Use the isolated runner in
//! docs/validation/state-kv/resident_recovery.py for timing and peak RSS.
use super::*;
use crate::plugin_interop::PluginDeviceIo;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
enum Route {
    Local,
    Bridge,
    Checkpoint,
    Standby,
}

fn phase<T>(observe: bool, run: impl FnOnce() -> T) -> (T, PluginDeviceIo) {
    if observe {
        PluginDeviceIo::measure(run)
    } else {
        (run(), PluginDeviceIo::default())
    }
}

// Sample the process high-water mark outside the timing sweep. Darwin
// reports bytes. These absolute peaks include setup and validation.
fn peak(label: &str) {
    let mut usage = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the complete output on success.
    let bytes = unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()), 0);
        usage.assume_init().ru_maxrss
    };
    println!("peak stage={label} bytes={bytes}");
}

#[test]
#[ignore = "requires trusted MLX plugin and the resident recovery runner"]
fn two_steps() {
    let route = match std::env::var("NXRT_RECOVERY_ROUTE").unwrap().as_str() {
        "local" => Route::Local,
        "bridge" => Route::Bridge,
        "checkpoint" => Route::Checkpoint,
        "standby" => Route::Standby,
        other => panic!("unknown route {other}, use resident_recovery.py"),
    };
    let width = match std::env::var("NXRT_RECOVERY_WIDTH").unwrap().as_str() {
        "8192" => 8192,
        "1048576" => 1048576,
        other => panic!("unsupported width {other}, use 8192 or 1048576"),
    };
    let observe = std::env::var_os("NXRT_RECOVERY_OBSERVE").is_some();
    if observe {
        peak("start");
    }
    let mut slots = profile_slots();
    slots[1].shape[1] = StateExtent::Fixed(width);
    let group = SharedWeightGroup::new("recovery");
    let spec = TensorStateSpec::new(&group, slots).unwrap();
    let payload = 2 * width * 4 + 4;
    let limits = ResidentTransferLimits {
        host_staging: payload - 4,
        device_inputs: payload,
    };
    let (cpu, manager, governor, memory) = crate::host_tensor_tests::fixture(payload as u64);
    if observe {
        peak("resources");
    }
    let a = build_plan(mlx_plugin(), &group, &spec, width, cpu.clone());
    if observe {
        peak("primary");
    }
    let b = build_plan(mlx_plugin(), &group, &spec, width, cpu.clone());
    if observe {
        peak("both");
    }
    let allocator = HostTensorAllocator::new(cpu).unwrap();
    let x = |i: usize| (i % 251) as f32;
    let data: Vec<_> = (0..2 * width).map(x).collect();
    if observe {
        peak("data");
    }
    let seed = spec
        .initial(vec![
            ("x", Tensor::from_f32(&[2, width], &data).unwrap()),
            ("v", Tensor::from_f32(&[1], &[2.]).unwrap()),
        ])
        .unwrap();
    drop(data);
    if observe {
        peak("seed");
    }
    let base = StateHandle::new(seed).pin().unwrap();
    let second = if matches!(route, Route::Local) {
        &a
    } else {
        &b
    };
    let mut samples = Vec::with_capacity(64);
    let count = if observe { 2 } else { 72 };
    for i in 0..count {
        let host = base.fork();
        let begin = Instant::now();
        if observe {
            peak("fork");
        }
        let (ready, first) = phase(observe, || {
            let ticket = host.reserve(&host.version().unwrap()).unwrap();
            a.plan_transition_from_host(ticket, &[])
                .unwrap()
                .stage(ResidentTransferLimits {
                    host_staging: 0,
                    ..limits
                })
                .unwrap()
                .enqueue(&[], &mut outputs(&a), &mut vec![])
                .unwrap()
                .finish()
                .unwrap()
        });
        if observe {
            peak("first");
        }
        let fenced = Instant::now();
        let ((device, committed), backup) = phase(observe, || {
            match route {
                Route::Checkpoint => ready.publish_to_device_with_checkpoint(&allocator, payload),
                Route::Standby => ready.publish_to_device_with_standby(&b, limits),
                _ => ready.publish_to_device(),
            }
            .unwrap()
        });
        if observe {
            peak("commit");
        }
        let published = Instant::now();
        let ((next, cost), resume) = phase(observe, || {
            let plan = second.plan_transition(reserve(&device), &[]).unwrap();
            let cost = plan.cost();
            let next = plan
                .stage(limits)
                .unwrap()
                .enqueue(&[], &mut outputs(second), &mut vec![])
                .unwrap()
                .finish()
                .unwrap()
                .publish()
                .unwrap();
            (next, cost)
        });
        if observe {
            peak("resume");
        }
        let end = Instant::now();
        assert_eq!(next.state.version().epoch(), 2);
        assert_eq!(committed.state.version().epoch(), 1);
        if observe {
            let read = matches!(route, Route::Checkpoint | Route::Standby);
            let write = matches!(route, Route::Standby);
            let expected = [
                (first, 0, payload, 1),
                (
                    backup,
                    usize::from(read) * payload,
                    usize::from(write) * payload,
                    0,
                ),
                (resume, cost.readback_bytes, cost.upload_bytes, 1),
            ];
            for (io, from, to, waits) in expected {
                assert_eq!(
                    (io.readback.bytes, io.upload.bytes),
                    (from as u64, to as u64)
                );
                assert_eq!(io.readback.calls, 2 * u64::from(from > 0));
                assert_eq!(io.upload.calls, 2 * u64::from(to > 0));
                assert_eq!(io.local.calls, 0);
                assert_eq!(io.flush.calls, waits);
                assert_eq!(
                    io.upload.failures + io.readback.failures + io.flush.failures,
                    0
                );
            }
            println!(
                "io first={} save_read={} save_write={} resume_read={} resume_write={} shared={} flushes={} flush_ns={}",
                first.upload.bytes,
                backup.readback.bytes,
                backup.upload.bytes,
                resume.readback.bytes,
                resume.upload.bytes,
                cost.shared_bytes,
                first.flush.calls + resume.flush.calls,
                (first.flush.elapsed + resume.flush.elapsed).as_nanos()
            );
        } else if i >= 8 {
            samples.push([
                (fenced - begin).as_nanos(),
                (published - fenced).as_nanos(),
                (end - published).as_nanos(),
                (end - begin).as_nanos(),
            ]);
        }
        if i == 0 || i + 1 == count {
            let result = next
                .state
                .get()
                .download(&HostTensorAllocator::standalone())
                .unwrap();
            assert_eq!(result.get("v").unwrap().to_vec_f32(), [8.]);
            if observe {
                peak("download");
            }
            let values = result.get("x").unwrap().to_vec_f32();
            assert_eq!(values.len(), 2 * width);
            assert!(values.iter().enumerate().all(|(j, &v)| v == x(j) + 6.));
        }
        if observe {
            peak("validated");
        }
        drop((device, next, committed));
        // Completed checkpoints may enter the Host allocator cache.
        // Keep normal reuse during timing, then prove the credit is idle.
        assert_eq!(governor.used(Tier::Host), memory.retained_bytes());
        assert_eq!(manager.process_used(Tier::Host), memory.retained_bytes());
    }
    let idle = memory.retained_bytes();
    memory.trim_idle(u64::MAX).unwrap();
    assert_eq!(governor.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
    println!("idle_host_bytes={idle}");
    for (i, name) in ["first", "save", "resume", "total"].iter().enumerate() {
        if !observe {
            samples.sort_unstable_by_key(|row| row[i]);
            println!(
                "phase={name} p50_ns={} p95_ns={}",
                samples[31][i], samples[60][i]
            );
        }
    }
    println!(
        "verified route={route:?} bytes={payload} measured={}",
        samples.len()
    );
}
