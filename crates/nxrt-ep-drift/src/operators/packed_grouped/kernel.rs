//! Physical kernels for a validated routed projection. No device limits are
//! serialized into the semantic call. Recheck them on every compilation.

use super::{Format, Metadata, expert_bytes};
use crate::drift::builder::supports_x;
use mldrift_sys::v5::NxrtDriftDeviceInfo as Device;
use nxrt_ep_api::{packed_routed::GroupLayout, registry::select_kernel};

// Independent dispatches reuse threadgroup storage. The binning shader needs
// one atomic per group (at most 512). Both GEMMs stage padded FP32 tiles.
const GATE_BYTES: u32 = 4 * (2 * 32 + 3 * 32 * 36);
const DOWN_BYTES: u32 = 4 * (32 + 32 * 36 + 32 * 68);
const BIN_THREADS: u32 = 256;
const GEMM_THREADS: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gate {
    Binned,
    SplitBanks,
    FourSubgroups,
    OneSubgroup,
    General,
}

impl Gate {
    pub(super) const BIN: [u32; 3] = [BIN_THREADS, 1, 1];
    pub(super) const GEMM: [u32; 3] = [GEMM_THREADS, 1, 1];

    pub(super) fn select(
        device: &Device,
        layout: GroupLayout,
        tokens: usize,
        gate: &Metadata,
        up: Option<&Metadata>,
        // Only a standalone weighted mixture can use the two binned GEMMs.
        mixture_down: Option<&Metadata>,
        subgroup: bool,
    ) -> Self {
        let aligned = subgroup
            && gate.format() == Format::Q4K
            && expert_bytes(gate).is_multiple_of(4)
            && up.is_some_and(|u| {
                u.format() == Format::Q4K && expert_bytes(u) == expert_bytes(gate)
            })
            && layout.k.is_multiple_of(Format::Q4K.block().0);
        use Gate::*;
        *select_kernel(
            &[Binned, SplitBanks, FourSubgroups, OneSubgroup, General],
            |kernel| match kernel {
                Binned => {
                    aligned
                        && tokens >= 16
                        && layout.groups <= 512
                        && layout.selections <= 8
                        && layout.n.is_multiple_of(Format::Q4K.block().0)
                        && mixture_down.is_some_and(|d| {
                            d.format() == Format::Q4K
                                && expert_bytes(d).is_multiple_of(4)
                                && d.shape()[1] >= 32
                        })
                        && supports_x(device, BIN_THREADS)
                        && device.max_workgroup_bytes >= GATE_BYTES.max(DOWN_BYTES)
                }
                // One workgroup per output slice. Each subgroup reads one
                // bank and exchanges only the four reduced FP32 values.
                SplitBanks => {
                    // Single-row router admission guarantees only an ID.
                    // Reserve room for both the ID and aligned vector here.
                    // Multi-row routing checks both in supports_router.
                    let bytes = if tokens == 1 { 32 } else { 16 };
                    aligned && supports_x(device, 64) && device.max_workgroup_bytes >= bytes
                }
                FourSubgroups => aligned && layout.n.div_ceil(4) >= 4 && supports_x(device, 128),
                OneSubgroup => aligned,
                General => true,
            },
        )
        .expect("general projection is unconditional")
        .implementation
    }
}

pub(crate) fn supports_router(device: &Device, tokens: usize) -> bool {
    // Multi-row routing needs both a shared float4 and an expert ID.
    // Single-row gates can fall back to one subgroup if only the ID fits.
    let (threads, bytes) = if tokens > 1 { (64, 32) } else { (32, 4) };
    supports_x(device, threads) && device.max_workgroup_bytes >= bytes
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mixture {
    Q4K,
    Parallel,
    Serial,
}

impl Mixture {
    pub(super) fn select(
        device: &Device,
        fast_down: bool,
        selections: usize,
        shared: bool,
    ) -> Option<(Self, u32)> {
        use Mixture::*;
        let groups = if fast_down {
            // Reserve one subgroup for the optional shared projection.
            // A smaller device can process several routes per subgroup.
            let limit = device.max_threads_per_group.min(device.max_group_size[0]) / 32;
            let available = limit.saturating_sub(u32::from(shared)) as usize;
            selections.min(available.max(1))
        } else {
            selections.min(4)
        };
        let threads = 32 * (groups as u32 + u32::from(shared));
        // Each expert writes one float4. A fused shared projection adds one.
        let fits = supports_x(device, threads)
            && device.max_workgroup_bytes >= 16 * (selections as u32 + u32::from(shared));
        let choice = select_kernel(&[Q4K, Parallel, Serial], |kernel| match kernel {
            Q4K => fast_down && fits,
            Parallel => !shared && groups > 1 && fits,
            Serial => !shared && supports_x(device, 32),
        })?;
        let kind = *choice.implementation;
        Some((kind, if kind == Serial { 32 } else { threads }))
    }
}

pub(crate) fn supports_shared(device: &Device, selections: i64) -> bool {
    (1..=8).contains(&selections)
        && Mixture::select(device, true, selections as usize, true).is_some()
}

#[test]
fn split_banks_require_two_subgroups_and_one_shared_vector() {
    let layout = GroupLayout {
        k: 256,
        n: 17,
        groups: 4,
        selections: 2,
        routes: 6,
        lanes: 102,
        transposed: false,
        bias: false,
    };
    let weights =
        Metadata::from_parts(Format::Q4K, vec![4, 17, 256], nxrt_ir::DataType::Float32).unwrap();
    let choose = |tokens, threads, x, bytes| {
        let device = Device {
            capabilities: 0,
            subgroup_width: 32,
            max_threads_per_group: threads,
            max_group_size: [x, 1, 1],
            max_buffer_arguments: 16,
            max_workgroup_bytes: bytes,
        };
        Gate::select(
            &device,
            layout,
            tokens,
            &weights,
            Some(&weights),
            None,
            true,
        )
    };
    assert_eq!(choose(3, 64, 64, 16), Gate::SplitBanks);
    assert_eq!(choose(3, 64, 64, 15), Gate::OneSubgroup);
    assert_eq!(choose(3, 63, 64, 16), Gate::OneSubgroup);
    assert_eq!(choose(3, 64, 63, 16), Gate::OneSubgroup);
    assert_eq!(choose(1, 128, 128, 32), Gate::SplitBanks);
    assert_eq!(choose(1, 64, 64, 32), Gate::SplitBanks);
    assert_eq!(choose(1, 128, 128, 31), Gate::FourSubgroups);
    assert_eq!(choose(1, 64, 64, 31), Gate::OneSubgroup);
    assert_eq!(choose(1, 63, 64, 32), Gate::OneSubgroup);
    assert_eq!(choose(1, 64, 63, 32), Gate::OneSubgroup);
}

#[test]
fn mixture_reserves_shared_subgroup_and_checks_storage() {
    let choose = |threads, x, bytes, shared| {
        let device = Device {
            capabilities: 0,
            subgroup_width: 32,
            max_threads_per_group: threads,
            max_group_size: [x, 1, 1],
            max_buffer_arguments: 16,
            max_workgroup_bytes: bytes,
        };
        Mixture::select(&device, true, 8, shared)
    };
    assert_eq!(choose(512, 512, 144, true), Some((Mixture::Q4K, 288)));
    assert_eq!(choose(512, 256, 144, true), Some((Mixture::Q4K, 256)));
    assert_eq!(choose(96, 512, 144, true), Some((Mixture::Q4K, 96)));
    assert_eq!(choose(63, 512, 144, true), None);
    assert_eq!(choose(512, 512, 143, true), None);
    assert_eq!(choose(32, 32, 128, false), Some((Mixture::Q4K, 32)));
}
