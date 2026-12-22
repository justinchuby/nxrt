//! Runtime detection of Intel AMX tile support.
//!
//! Stable Rust has neither the AMX intrinsics nor
//! `is_x86_feature_detected!("amx-int8")`, so kernels issue tile instructions
//! through inline assembly and gate them on [`int8_available`], which checks the
//! same conditions the standard macro would:
//!
//! * CPUID leaf 7 reports AMX-TILE (`EDX[24]`) and AMX-INT8 (`EDX[25]`);
//! * the OS enabled XSAVE (`CPUID.1:ECX[27]`) and the tile state components in
//!   `XCR0` (`XTILECFG` bit 17, `XTILEDATA` bit 18). Hypervisors that hide AMX
//!   clear these even on AMX silicon;
//! * on Linux, the process was granted tile data with
//!   `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`. Windows enables
//!   tile state for every process once `XCR0` advertises it.

use std::arch::asm;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const XTILECFG: u64 = 1 << 17;
const XTILEDATA: u64 = 1 << 18;

/// Whether AMX-INT8 tile instructions (`tdpbssd`, `tdpbusd`, ...) may run on
/// this host. CPU and OS support is detected once per process; a Linux
/// permission denial is not cached, because it can be transient (for example
/// an undersized alternate signal stack) and the grant is process-wide once
/// it succeeds.
pub(crate) fn int8_available() -> bool {
    static CAPABLE: OnceLock<bool> = OnceLock::new();
    static GRANTED: AtomicBool = AtomicBool::new(false);
    let capable = *CAPABLE.get_or_init(|| {
        let leaf7 = std::arch::x86_64::__cpuid_count(7, 0);
        let tile = (leaf7.edx >> 24) & 1 == 1;
        let int8 = (leaf7.edx >> 25) & 1 == 1;
        tile && int8 && os_enabled_tile_state()
    });
    if !capable {
        return false;
    }
    if GRANTED.load(Ordering::Acquire) {
        return true;
    }
    let granted = request_tile_permission();
    if granted {
        GRANTED.store(true, Ordering::Release);
    }
    granted
}

fn os_enabled_tile_state() -> bool {
    let osxsave = (std::arch::x86_64::__cpuid(1).ecx >> 27) & 1 == 1;
    if !osxsave {
        return false;
    }
    let (lo, hi): (u32, u32);
    // SAFETY: `xgetbv` with `ecx = 0` reads XCR0, which CPUID.1:ECX.OSXSAVE
    // (checked above) guarantees is accessible from user mode.
    unsafe {
        asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    let xcr0 = (u64::from(hi) << 32) | u64::from(lo);
    xcr0 & (XTILECFG | XTILEDATA) == XTILECFG | XTILEDATA
}

/// Linux gates tile data behind a per-process permission; without it the first
/// tile load faults. The grant covers every current and future thread.
#[cfg(target_os = "linux")]
fn request_tile_permission() -> bool {
    const SYS_ARCH_PRCTL: i64 = 158;
    const ARCH_REQ_XCOMP_PERM: i64 = 0x1023;
    const XFEATURE_XTILEDATA: i64 = 18;
    let ret: i64;
    // SAFETY: a plain `arch_prctl` syscall with constant arguments; it only
    // changes this process's AMX permission and clobbers `rcx`/`r11`.
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") SYS_ARCH_PRCTL => ret,
            in("rdi") ARCH_REQ_XCOMP_PERM,
            in("rsi") XFEATURE_XTILEDATA,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret == 0
}

#[cfg(not(target_os = "linux"))]
fn request_tile_permission() -> bool {
    cfg!(windows)
}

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
    /// `None` unless [`int8_available`] and no other session is live on this
    /// thread.
    pub(crate) fn new() -> Option<Self> {
        if !int8_available() || SESSION_LIVE.with(|live| live.replace(true)) {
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
