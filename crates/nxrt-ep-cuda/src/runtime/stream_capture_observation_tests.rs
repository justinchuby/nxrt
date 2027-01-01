use super::*;
use cudarc::driver::sys::CUstreamCaptureStatus;
use std::sync::mpsc;
use std::time::Duration;

#[test]
fn stream_observation_and_h2d_progress_while_lifecycle_mutexes_are_held() {
    let runtime = Arc::new(CudaRuntime::new(0).expect("CUDA device required with gpu-tests"));
    let allocation = runtime.alloc_raw(4).unwrap();
    let primary = runtime
        .graph_for_begin(GraphNamespace::Direct, DeviceGraphSlot::Primary, None)
        .unwrap();
    let verify = runtime
        .graph_for_begin(GraphNamespace::Direct, DeviceGraphSlot::Verify, None)
        .unwrap();
    let (worker, progressed, locks) = primary
        .test_with_lock(|| {
            verify
                .test_with_lock(|| {
                    let locks = runtime.graph_lifecycle_lock_acquisition_count();
                    let (done_tx, done_rx) = mpsc::channel();
                    let worker_runtime = runtime.clone();
                    let worker = std::thread::spawn(move || -> Result<()> {
                        assert_eq!(
                            worker_runtime.stream_capture_status()?,
                            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                        );
                        assert!(!worker_runtime.is_capturing()?);
                        // This acquires the process synchronizing gate before
                        // observing stream state: the former inverted lock edge.
                        unsafe { worker_runtime.htod(&[3, 5, 7, 11], allocation) }?;
                        // A regression may have timed out and released the
                        // locks; the main thread reports that failure after join.
                        let _ = done_tx.send(());
                        Ok(())
                    });
                    // On a regression release both lifecycle locks BEFORE joining
                    // the blocked worker, so failure is bounded rather than a hang.
                    let progressed = done_rx.recv_timeout(Duration::from_secs(10)).is_ok();
                    (worker, progressed, locks)
                })
                .unwrap()
        })
        .unwrap();
    worker.join().expect("observation worker panicked").unwrap();
    assert!(
        progressed,
        "stream status and synchronous H2D must not wait for either lifecycle mutex"
    );
    assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
    let mut observed = [0; 4];
    unsafe { runtime.dtoh(&mut observed, allocation) }.unwrap();
    assert_eq!(observed, [3, 5, 7, 11]);
    unsafe { runtime.free_raw(allocation) }.unwrap();
}

#[test]
fn wire_owner_cannot_select_or_retire_a_direct_installation() {
    let runtime = CudaRuntime::new(0).expect("CUDA device required with gpu-tests");
    let slot = DeviceGraphSlot::Primary;
    assert!(runtime.owned_graphs.load().is_empty());
    runtime.begin_graph_capture(&[]).unwrap();
    let (direct, token) = runtime
        .installation(Recording::Local(slot))
        .unwrap()
        .unwrap();
    let wire = DeviceGraphOwner::from_raw(token.owner().get()).unwrap();
    // A host library can mint the same integer independently of the EP.
    runtime.abort_owned_graph_capture(token).unwrap();
    assert!(runtime.is_capturing().unwrap());
    runtime.abort_graph_capture().unwrap();
    let other = runtime
        .graph_for_begin(GraphNamespace::Executor(wire), slot, None)
        .unwrap();
    assert!(!Arc::ptr_eq(&direct, &other));
    runtime.retire_owned_graphs(wire).unwrap();
    assert!(
        runtime
            .installation(Recording::Exact(token))
            .unwrap()
            .is_none()
    );
    assert!(Arc::ptr_eq(&direct, &runtime.direct_graph(slot).unwrap()));
}

#[test]
fn h2d_capture_refusal_preserves_stream_and_uses_no_lifecycle_lock() {
    for registered in [false, true] {
        let runtime = CudaRuntime::new(0).expect("CUDA device required with gpu-tests");
        let allocation = runtime.alloc_raw(4).unwrap();
        let source = runtime.alloc_raw(4).unwrap();
        unsafe { runtime.htod(&[8; 4], source) }.unwrap();
        unsafe { runtime.htod(&[1, 2, 3, 4], allocation) }.unwrap();
        if registered {
            runtime.begin_graph_capture(&[]).unwrap();
        } else {
            runtime
                .stream
                .begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
                .unwrap();
        }
        let locks = runtime.graph_lifecycle_lock_acquisition_count();
        let transfers = runtime.transfer_counts();
        let syncs = runtime.forced_synchronization_count();
        let allocations = runtime.allocation_counts();
        assert_eq!(
            runtime.stream_capture_status().unwrap(),
            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
        );
        assert!(runtime.is_capturing().unwrap());
        let error = unsafe { runtime.dtod(source, allocation, 4) }.unwrap_err();
        assert!(
            error.to_string().contains("synchronous D2D copy"),
            "{error}"
        );
        let message = unsafe { runtime.htod(&[9; 4], allocation) }
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("synchronous H2D upload is illegal during CUDA graph capture")
                && message.contains("warm the host data before capture"),
            "{message}"
        );
        assert_eq!(
            runtime.stream_capture_status().unwrap(),
            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
        );
        assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), syncs);
        assert_eq!(runtime.allocation_counts(), allocations);
        if registered {
            runtime.abort_graph_capture().unwrap();
        } else {
            runtime.test_end_unregistered_graph_capture().unwrap();
        }
        assert_eq!(
            runtime.stream_capture_status().unwrap(),
            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        );
        let mut observed = [0; 4];
        unsafe { runtime.dtoh(&mut observed, allocation) }.unwrap();
        assert_eq!(
            observed,
            [1, 2, 3, 4],
            "rejected H2D must not overwrite destination"
        );
        unsafe { runtime.htod(&[9; 4], allocation) }.unwrap();
        unsafe { runtime.dtoh(&mut observed, allocation) }.unwrap();
        assert_eq!(observed, [9; 4], "H2D must recover after capture ends");
        unsafe { runtime.dtod(source, allocation, 4) }.unwrap();
        unsafe { runtime.dtoh(&mut observed, allocation) }.unwrap();
        assert_eq!(observed, [8; 4]);
        unsafe { runtime.free_raw(source) }.unwrap();
        unsafe { runtime.free_raw(allocation) }.unwrap();
    }
}
