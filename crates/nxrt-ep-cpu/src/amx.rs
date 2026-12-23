//! Intel AMX tile configuration and per-thread tile sessions.
//!
//! Kernels issue tile instructions through inline assembly (stable Rust has
//! no AMX intrinsics) and may only do so while holding a [`TileSession`],
//! which exists only when [`crate::isa::amx_int8`] holds.

use std::arch::asm;

/// The 64-byte `ldtilecfg` operand (palette 1).
#[repr(C, align(64))]
pub(crate) struct TileConfig {
    palette: u8,
    start_row: u8,
    reserved: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

impl TileConfig {
    pub(crate) fn new() -> Self {
        Self {
            palette: 1,
            start_row: 0,
            reserved: [0; 14],
            colsb: [0; 16],
            rows: [0; 16],
        }
    }

    /// Shape tile register `tmm{tile}` as `rows x colsb` bytes.
    pub(crate) fn tile(mut self, tile: usize, rows: usize, colsb: usize) -> Self {
        assert!(tile < 8 && (1..=16).contains(&rows) && (4..=64).contains(&colsb));
        self.rows[tile] = rows as u8;
        self.colsb[tile] = colsb as u16;
        self
    }
}

/// This thread's loaded tile configuration. Dropping it releases the tile
/// state so a later context switch does not save 8 KiB of dead tile data.
///
/// Tile state belongs to the thread, so at most one session is live per thread
/// ([`TileSession::new`] returns `None` while another is); otherwise one
/// session's configuration or release would silently invalidate the other's.
/// Not `Send` for the same reason.
pub(crate) struct TileSession {
    loaded: Option<u64>,
    _thread_bound: std::marker::PhantomData<*const ()>,
}

thread_local! {
    static SESSION_LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl TileSession {
    /// `None` unless [`crate::isa::amx_int8`] and no other session is live on this
    /// thread.
    pub(crate) fn new() -> Option<Self> {
        if !crate::isa::amx_int8() || SESSION_LIVE.with(|live| live.replace(true)) {
            return None;
        }
        Some(Self {
            loaded: None,
            _thread_bound: std::marker::PhantomData,
        })
    }

    /// Loads `config` unless the configuration with the same `key` is already
    /// loaded on this thread.
    pub(crate) fn configure(&mut self, key: u64, config: impl FnOnce() -> TileConfig) {
        if self.loaded != Some(key) {
            let config = config();
            // SAFETY: `new` verified AMX; the config names valid tile shapes.
            unsafe { asm!("ldtilecfg [{0}]", in(reg) &config, options(nostack, readonly)) };
            self.loaded = Some(key);
        }
    }
}

impl Drop for TileSession {
    fn drop(&mut self) {
        if self.loaded.is_some() {
            // SAFETY: tiles were configured on this thread by `configure`.
            unsafe { asm!("tilerelease", options(nostack, nomem)) };
        }
        SESSION_LIVE.with(|live| live.set(false));
    }
}
