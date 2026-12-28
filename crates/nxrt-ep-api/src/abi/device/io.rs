//! Callback observations on the issuing thread. No user callbacks or
//! collector locks while the plugin may still hold outstanding loans.
use std::{
    cell::Cell,
    time::{Duration, Instant},
};

/// Calls that reached the plugin, including rejected submissions. Bytes
/// are requested payload, not confirmed physical traffic. Flush has no
/// payload. Elapsed time is Host wall time inside the callbacks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PluginCalls {
    pub calls: u64,
    pub failures: u64,
    pub bytes: u64,
    pub elapsed: Duration,
}

impl PluginCalls {
    fn add(&mut self, other: Self) {
        self.calls = self.calls.saturating_add(other.calls);
        self.failures = self.failures.saturating_add(other.failures);
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.elapsed = self.elapsed.saturating_add(other.elapsed);
    }
}

/// Native plugin CopyTensors and Flush callbacks. Shared inputs and
/// admission errors never issue copies. Streamed copies can finish later.
/// Include the operation that drains pending work to observe that wait.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PluginDeviceIo {
    pub upload: PluginCalls,
    pub readback: PluginCalls,
    pub local: PluginCalls,
    pub flush: PluginCalls,
}

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static TOTALS: Cell<PluginDeviceIo> = Cell::default();
}

impl PluginDeviceIo {
    /// Run a synchronous scope and return its result and callback totals.
    /// Includes nested scopes and all Native plugin runtimes on this
    /// thread only. Work on another thread needs its own scope.
    pub fn measure<T>(run: impl FnOnce() -> T) -> (T, Self) {
        struct Scope(Option<PluginDeviceIo>);

        impl Drop for Scope {
            fn drop(&mut self) {
                if let Some(mut outer) = self.0 {
                    let inner = TOTALS.get();
                    outer.upload.add(inner.upload);
                    outer.readback.add(inner.readback);
                    outer.local.add(inner.local);
                    outer.flush.add(inner.flush);
                    TOTALS.set(outer);
                } else {
                    ENABLED.set(false);
                }
            }
        }

        let _scope = Scope(ENABLED.replace(true).then(|| TOTALS.get()));
        TOTALS.set(Self::default());
        (run(), TOTALS.get())
    }
}

#[inline]
pub(super) fn start() -> Option<Instant> {
    ENABLED.get().then(Instant::now)
}

pub(super) fn record(
    start: Instant,
    bytes: usize,
    failed: bool,
    select: impl FnOnce(&mut PluginDeviceIo) -> &mut PluginCalls,
) {
    let elapsed = start.elapsed();
    let mut totals = TOTALS.get();
    select(&mut totals).add(PluginCalls {
        calls: 1,
        bytes: bytes as u64,
        failures: u64::from(failed),
        elapsed,
    });
    TOTALS.set(totals);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_scopes_include_failed_calls_and_restore_after_unwind() {
        let upload = || record(start().unwrap(), 8, false, |io| &mut io.upload);
        let (inner, outer) = PluginDeviceIo::measure(|| {
            upload();
            let (_, inner) = PluginDeviceIo::measure(upload);
            assert!(
                std::panic::catch_unwind(|| PluginDeviceIo::measure(|| {
                    record(start().unwrap(), 16, true, |io| &mut io.readback);
                    panic!("abandoned measurement")
                }))
                .is_err()
            );
            std::thread::spawn(|| assert!(start().is_none()))
                .join()
                .unwrap();
            upload();
            inner
        });
        assert_eq!((inner.upload.bytes, outer.upload.bytes), (8, 24));
        assert_eq!(outer.readback.failures, 1);
        assert_eq!(outer.readback.bytes, 16);
        assert!(start().is_none());
    }
}
