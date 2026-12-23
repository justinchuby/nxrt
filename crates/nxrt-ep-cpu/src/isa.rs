//! CPU instruction-set detection for kernel dispatch.
//!
//! Every runtime check that needs more than one CPU feature goes through a
//! named bundle in this module; a check on exactly one feature may call
//! `is_x86_feature_detected!` / `is_aarch64_feature_detected!` directly next
//! to the kernel it guards. Each bundle must cover every feature in the
//! `#[target_feature(enable = ...)]` list of the kernels it gates.
//!
//! Dispatch is by feature, never by vendor or model name, so the same rules
//! cover Intel, AMD, Hygon, Zhaoxin, Apple, Qualcomm, Ampere, AWS Graviton
//! and any other implementation. The bundles are tiered: each one adds only
//! features that every shipping CPU with its defining feature also has, so
//! composing them never excludes a real CPU:
//!
//! | Bundle | Representative CPUs |
//! |---|---|
//! | `avx2_fma` | Intel Haswell+ and Gracemont+ E-cores; AMD Excavator, Zen 1+; Hygon Dhyana |
//! | `avx_vnni` | Intel Alder Lake+ client (P- and E-cores), Sierra Forest, Sapphire Rapids+; AMD Zen 5 |
//! | `avx512` | Intel Xeon Phi (KNL/KNM), Skylake-SP+, Ice Lake/Tiger Lake/Rocket Lake client; AMD Zen 4+ |
//! | `avx512_vnni` | Intel Cascade Lake+, Ice Lake+; AMD Zen 4+ (not Skylake-SP or Xeon Phi) |
//! | `avx512_bf16` | Intel Cooper Lake, Sapphire Rapids+; AMD Zen 4+ |
//! | `amx_int8` | Intel Sapphire Rapids, Emerald Rapids, Granite Rapids (no AMD CPU yet) |
//! | `neon_fp16` | Armv8.2-A+ with the optional FP16 extension: Cortex-A55/A75+, Neoverse N1+, Apple M1+, Snapdragon X; not Cortex-A53/A72 |
//! | `neon_fp16_dotprod` | Cores with both the FP16 and `dotprod` extensions: Cortex-A55/A76+, Neoverse N1+, Apple M1+, Snapdragon X |
//!
//! Hybrid client CPUs expose one feature set on all cores (Alder Lake disables
//! AVX-512 for that reason), and hypervisors may hide features the silicon has
//! (some cloud VM sizes hide AMX on AMX-capable Xeons), so detection always reads what the OS
//! reports at run time.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use std::arch::is_x86_feature_detected as x86;

/// AVX2 and the AVX it extends. `std` reports the two CPUID bits
/// independently, so a filtered or emulated CPU could expose AVX2 alone; every
/// AVX2 bundle builds on this check.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn avx2() -> bool {
    x86!("avx") && x86!("avx2")
}

/// [`avx2`] plus FMA3: the baseline vector tier.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn avx2_fma() -> bool {
    avx2() && x86!("fma")
}

/// [`avx2`] plus F16C half-precision conversion.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn avx2_f16c() -> bool {
    avx2() && x86!("f16c")
}

/// [`avx2_fma`] plus F16C.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
pub(crate) fn avx2_fma_f16c() -> bool {
    avx2_fma() && x86!("f16c")
}

/// 256-bit VEX `vpdpbusd` (AVX-VNNI) with AVX2. Independent of the AVX-512
/// family: Ice Lake-SP and Zen 4 have AVX512-VNNI without it.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx_vnni() -> bool {
    avx2() && x86!("avxvnni")
}

/// [`avx_vnni`] plus F16C.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx_vnni_f16c() -> bool {
    avx_vnni() && x86!("f16c")
}

/// AVX-512 Foundation on top of [`avx2_fma`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512() -> bool {
    avx2_fma() && x86!("avx512f")
}

/// [`avx512`] plus F16C.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_f16c() -> bool {
    avx512() && x86!("f16c")
}

/// [`avx512`] plus byte/word instructions (`avx512bw`).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512bw() -> bool {
    avx512() && x86!("avx512bw")
}

/// [`avx512bw`] plus 128/256-bit EVEX encodings (`avx512vl`).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_bw_vl() -> bool {
    avx512bw() && x86!("avx512vl")
}

/// 512- and 256-bit EVEX `vpdpbusd` on top of [`avx512_bw_vl`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_vnni() -> bool {
    avx512_bw_vl() && x86!("avx512vnni")
}

/// [`avx512_vnni`] plus F16C.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_vnni_f16c() -> bool {
    avx512_vnni() && x86!("f16c")
}

/// `vdpbf16ps` (`avx512bf16`) on top of [`avx512bw`].
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_bf16() -> bool {
    avx512bw() && x86!("avx512bf16")
}

/// Whether AMX-INT8 tile instructions (`tdpbssd`, `tdpbusd`, ...) may run.
///
/// Stable Rust has neither AMX intrinsics nor `is_x86_feature_detected!`
/// support for AMX, so this checks what the macro would, plus the Linux
/// opt-in:
///
/// * CPUID leaf 7 reports AMX-TILE (`EDX[24]`) and AMX-INT8 (`EDX[25]`);
/// * the OS enabled XSAVE (`CPUID.1:ECX[27]`) and the tile state components in
///   `XCR0` (`XTILECFG` bit 17, `XTILEDATA` bit 18). Hypervisors that hide AMX
///   clear these even on AMX silicon;
/// * on Linux, the process was granted tile data with
///   `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`; without it the
///   first tile load faults. Windows enables tile state for every process
///   once `XCR0` advertises it. Other systems are treated as unsupported.
///
/// CPU and OS support is detected once per process. A Linux permission
/// denial is not cached, because it can be transient (for example an
/// undersized alternate signal stack) and the grant is process-wide once it
/// succeeds.
#[cfg(target_arch = "x86_64")]
pub(crate) fn amx_int8() -> bool {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    static CAPABLE: OnceLock<bool> = OnceLock::new();
    static GRANTED: AtomicBool = AtomicBool::new(false);
    let capable = *CAPABLE.get_or_init(|| {
        let leaf7 = std::arch::x86_64::__cpuid_count(7, 0);
        let tile = (leaf7.edx >> 24) & 1 == 1;
        let int8 = (leaf7.edx >> 25) & 1 == 1;
        tile && int8 && amx::os_enabled_tile_state()
    });
    if !capable {
        return false;
    }
    if GRANTED.load(Ordering::Acquire) {
        return true;
    }
    let granted = amx::request_tile_permission();
    if granted {
        GRANTED.store(true, Ordering::Release);
    }
    granted
}

#[cfg(target_arch = "x86_64")]
mod amx {
    use std::arch::asm;

    const XTILECFG: u64 = 1 << 17;
    const XTILEDATA: u64 = 1 << 18;

    pub(super) fn os_enabled_tile_state() -> bool {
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

    #[cfg(target_os = "linux")]
    pub(super) fn request_tile_permission() -> bool {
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
    pub(super) fn request_tile_permission() -> bool {
        cfg!(windows)
    }
}

/// Half-precision NEON arithmetic (`fp16`, optional from Armv8.2-A).
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn neon_fp16() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
        && std::arch::is_aarch64_feature_detected!("fp16")
}

/// [`neon_fp16`] plus the `sdot`/`udot` int8 dot product (`dotprod`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn neon_fp16_dotprod() -> bool {
    neon_fp16() && std::arch::is_aarch64_feature_detected!("dotprod")
}
