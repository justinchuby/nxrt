//! Page table: maps sequences to physical pages.

mod error_bound;
pub use error_bound::KvErrorBound;

use crate::{
    Device, KvError, SequenceId,
    fp8::{Fp8Format, decode_f32 as decode_fp8, encode_f32 as encode_fp8},
    telemetry::{KvTelemetry, TemporaryStore},
};
use nxrt_memory_governor::MemoryLease;
use std::sync::Arc;
use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    mem::size_of,
    ptr::NonNull,
};

/// Unique page identifier.
pub type PageId = u32;

/// Opaque device-resident page memory exposed for kernel binding.
///
/// The pointer is never dereferenced by `nxrt-kv`; it is only a stable
/// handle that a backend can pass to its kernels together with the byte range
/// occupied by this logical page.
///
/// This span is **not** a staging post for a CUDA store inside this crate.
/// #721 stage 3 (`CudaPageStore` backed by the VMM arena) is superseded: on
/// native CUDA, device KV paging is owned by the VMM layer -- `CudaVmmAllocator`
/// with its physical-handle pool (#740), committed-granule admission (#745) and
/// growth grants (#748) -- which already reserves a stable virtual range and
/// maps committed granules behind it. Building a second page allocator here
/// would duplicate that ownership, not complete it. The span stays because the
/// trait boundary is what lets a third party supply a device store without
/// patching this crate, and because it is the reason `head_token_row()` is not
/// on the store contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevicePageSpan {
    pub device: Device,
    pub ptr: NonNull<std::ffi::c_void>,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Physical storage for one logical KV page.
///
/// The boundary is intentionally asymmetric: host-addressable stores may expose
/// borrowed host slices, while device stores expose only opaque device spans.
/// Code that needs a host view of a device page must perform an explicit
/// materialization before it can obtain slices; that copy is visible to the
/// caller and can be charged to the memory governor instead of being hidden
/// behind an accessor such as `head_token_row()`.
pub trait KvPageStore: fmt::Debug + Send + Sync {
    /// Declared cache residency. A store may be host-addressable even when this
    /// is a GPU emulation location; callers must use `host_view` to determine
    /// addressability rather than inferring it from this value.
    fn residency(&self) -> Device;
    /// Physical bytes held throughout the store's lifetime. Clones must
    /// preserve this size so rollback storage can be reserved up front.
    fn allocated_bytes(&self) -> u64;
    fn reset_storage(&mut self);
    fn host_view(&self) -> Option<HostPageStoreView<'_>>;
    fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>>;
    fn device_span(&self) -> Option<DevicePageSpan>;
    /// Copy the complete encoded page synchronously. Return the component
    /// counts actually transferred, including scales and excluding padding.
    /// Forward the target's receipt when delegating to copy_from_host.
    fn copy_to(&self, target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError>;
    /// Opt in only if a synchronous `copy_to` between two opted-in stores
    /// completely overwrites an idle target without a prior reset, and any
    /// error leaves both stores unchanged. Neither store may change size.
    /// Host addressability alone does not guarantee this behavior.
    fn supports_atomic_copy(&self) -> bool {
        false
    }
    /// Accept a complete payload from host-addressable storage and report
    /// the component counts installed in this store.
    ///
    /// A future device store can implement this with an explicit host-to-device
    /// transfer. The default refuses rather than hiding a copy.
    fn copy_from_host(
        &mut self,
        _source: HostPageStoreView<'_>,
    ) -> Result<PageStoreLayout, KvError> {
        Err(KvError::PageStoreCopyUnsupported {
            from: Device::Cpu,
            to: self.residency(),
        })
    }
    fn clone_store(&self) -> Box<dyn KvPageStore>;
}

/// Storage lengths needed to allocate one physical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageStoreLayout {
    pub f16_len: usize,
    pub f32_len: usize,
    pub int8_len: usize,
    pub fp8_len: usize,
    pub scale_len: usize,
}

impl PageStoreLayout {
    fn check(self, actual: Self) -> Result<(), KvError> {
        if actual != self {
            return Err(KvError::PageStoreLayoutMismatch {
                expected: self,
                actual,
            });
        }
        Ok(())
    }

    pub fn host_allocated_bytes(self) -> u64 {
        (self.f32_len as u64 + self.scale_len as u64) * size_of::<f32>() as u64
            + self.f16_len as u64 * size_of::<half::f16>() as u64
            + self.int8_len as u64
            + self.fp8_len as u64
    }
}

/// Creates an empty target store for a transactional page migration.
///
/// Cache callers depend only on this contract, which is why a third-party or
/// out-of-tree store can be supplied without changing them. It is not a hook
/// waiting for an in-crate CUDA store: #721 stage 3 is superseded, and device
/// KV paging on native CUDA belongs to the VMM layer (`CudaVmmAllocator`,
/// #740/#745/#748) rather than to this crate.
pub trait KvPageStoreFactory: fmt::Debug + Send + Sync {
    /// Stable backend name used in actionable migration diagnostics.
    fn backend_name(&self) -> &'static str {
        "custom-page-store"
    }

    /// Fail before allocation when this backend cannot represent `layout` at
    /// `residency`. The source page remains authoritative on any error.
    fn validate_target(&self, _residency: Device, _layout: PageStoreLayout) -> Result<(), KvError> {
        Ok(())
    }

    /// Maximum bytes allocated by `create` for this layout and residency.
    ///
    /// The page table reserves this amount before calling `create`, making it
    /// impossible for a governed migration to allocate first and account later.
    fn allocation_bytes(&self, residency: Device, layout: PageStoreLayout) -> u64;
    fn create(
        &self,
        residency: Device,
        layout: PageStoreLayout,
    ) -> Result<Box<dyn KvPageStore>, KvError>;
}

/// Completed migration details for telemetry and future transfer accounting.
///
/// A governed pool owns the installed backing's grant on return. The
/// transferred payload may be smaller than the padded allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageMigration {
    pub from: Device,
    pub to: Device,
    pub bytes_copied: u64,
}

impl Clone for Box<dyn KvPageStore> {
    fn clone(&self) -> Self {
        self.clone_store()
    }
}

/// Borrowed host slices for a page store.
#[derive(Debug, Clone, Copy)]
pub struct HostPageStoreView<'a> {
    pub data: &'a [f32],
    pub quantized_data: &'a [i8],
    pub f16_data: &'a [half::f16],
    pub fp8_data: &'a [u8],
    pub quant_scales: &'a [f32],
}

impl HostPageStoreView<'_> {
    /// Encoded elements in this view, independent of allocation padding.
    pub fn layout(&self) -> PageStoreLayout {
        PageStoreLayout {
            f16_len: self.f16_data.len(),
            f32_len: self.data.len(),
            int8_len: self.quantized_data.len(),
            fp8_len: self.fp8_data.len(),
            scale_len: self.quant_scales.len(),
        }
    }
}

/// Mutable host slices for a page store.
#[derive(Debug)]
pub struct HostPageStoreViewMut<'a> {
    pub data: &'a mut [f32],
    pub quantized_data: &'a mut [i8],
    pub f16_data: &'a mut [half::f16],
    pub fp8_data: &'a mut [u8],
    pub quant_scales: &'a mut [f32],
}

/// Host-addressable storage for one logical KV page.
///
/// Both hot and cold tiers currently use this store. Its residency is therefore
/// an emulated cache location, not a claim that GPU-labelled bytes are device
/// memory. `host_view` remains available for both locations.
#[derive(Debug, Clone)]
pub struct HostPageStore {
    residency: Device,
    pub data: Vec<f32>,
    pub quantized_data: Vec<i8>,
    pub f16_data: Vec<half::f16>,
    pub fp8_data: Vec<u8>,
    pub quant_scales: Vec<f32>,
}

impl HostPageStore {
    fn new(residency: Device, layout: PageStoreLayout) -> Self {
        Self {
            residency,
            data: vec![0.0; layout.f32_len],
            quantized_data: vec![0; layout.int8_len],
            f16_data: vec![half::f16::ZERO; layout.f16_len],
            fp8_data: vec![0; layout.fp8_len],
            quant_scales: vec![1.0; layout.scale_len],
        }
    }
}

impl KvPageStore for HostPageStore {
    fn residency(&self) -> Device {
        self.residency
    }

    fn allocated_bytes(&self) -> u64 {
        let f32_bytes = size_of::<f32>() as u64;
        (self.data.len() as u64) * f32_bytes
            + (self.quantized_data.len() as u64)
            + (self.f16_data.len() as u64) * size_of::<half::f16>() as u64
            + (self.fp8_data.len() as u64)
            + (self.quant_scales.len() as u64) * f32_bytes
    }

    fn reset_storage(&mut self) {
        self.data.fill(0.0);
        self.quantized_data.fill(0);
        self.f16_data.fill(half::f16::ZERO);
        self.fp8_data.fill(0);
        self.quant_scales.fill(1.0);
    }

    fn host_view(&self) -> Option<HostPageStoreView<'_>> {
        Some(HostPageStoreView {
            data: &self.data,
            quantized_data: &self.quantized_data,
            f16_data: &self.f16_data,
            fp8_data: &self.fp8_data,
            quant_scales: &self.quant_scales,
        })
    }

    fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>> {
        Some(HostPageStoreViewMut {
            data: &mut self.data,
            quantized_data: &mut self.quantized_data,
            f16_data: &mut self.f16_data,
            fp8_data: &mut self.fp8_data,
            quant_scales: &mut self.quant_scales,
        })
    }

    fn device_span(&self) -> Option<DevicePageSpan> {
        None
    }

    fn copy_to(&self, target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError> {
        target.copy_from_host(self.host_view().expect("host store"))
    }

    fn supports_atomic_copy(&self) -> bool {
        // copy_from_host checks every slice length before the first write.
        true
    }

    fn copy_from_host(
        &mut self,
        source: HostPageStoreView<'_>,
    ) -> Result<PageStoreLayout, KvError> {
        let layout = self.host_view().expect("host store").layout();
        layout.check(source.layout())?;
        self.data.copy_from_slice(source.data);
        self.quantized_data.copy_from_slice(source.quantized_data);
        self.f16_data.copy_from_slice(source.f16_data);
        self.fp8_data.copy_from_slice(source.fp8_data);
        self.quant_scales.copy_from_slice(source.quant_scales);
        Ok(layout)
    }

    fn clone_store(&self) -> Box<dyn KvPageStore> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Default)]
pub struct HostPageStoreFactory;

impl KvPageStoreFactory for HostPageStoreFactory {
    fn backend_name(&self) -> &'static str {
        "host-page-store"
    }

    fn validate_target(&self, residency: Device, _layout: PageStoreLayout) -> Result<(), KvError> {
        if residency == Device::Disk {
            return Err(KvError::PageStoreAllocationFailed(
                "host-page-store has no disk page representation".to_owned(),
            ));
        }
        Ok(())
    }

    fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
        layout.host_allocated_bytes()
    }

    fn create(
        &self,
        residency: Device,
        layout: PageStoreLayout,
    ) -> Result<Box<dyn KvPageStore>, KvError> {
        Ok(Box::new(HostPageStore::new(residency, layout)))
    }
}

/// Scalar storage type for KV page tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDType {
    /// BF16 bits in the shared 16-bit slab, without scaling.
    BF16,
    /// Graph-authored E4M3FN, scale exactly one. No secondary quantization.
    Fp8E4M3FnUnit,
    /// IEEE binary16 key/value data without scales.
    F16,
    /// 32-bit floating point key/value data.
    F32,
    /// Symmetric signed 8-bit quantized K/V data with external scaling.
    ///
    /// Values are reconstructed as `q as f32 * scale`.
    Int8,
    /// OCP E4M3FN FP8 with a software codec and external scaling.
    Fp8E4M3Fn,
    /// OCP E5M2 FP8 with a software codec and external scaling.
    Fp8E5M2,
}

impl KvDType {
    /// Parse a metadata KV dtype name.
    pub fn from_metadata_name(name: &str) -> Result<Self, KvError> {
        let normalized = name.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "f16" | "float16" | "fp16" | "half" => Ok(Self::F16),
            "f32" | "float32" | "fp32" => Ok(Self::F32),
            "bfloat16" | "bf16" => Ok(Self::BF16),
            "int8" => Ok(Self::Int8),
            "float8_e4m3fn" | "fp8_e4m3fn" | "float8_e4m3" | "fp8_e4m3" => Ok(Self::Fp8E4M3Fn),
            "float8_e5m2" | "fp8_e5m2" => Ok(Self::Fp8E5M2),
            _ => Err(KvError::UnsupportedKvDType(name.to_owned())),
        }
    }

    const fn fp8_format(self) -> Option<Fp8Format> {
        match self {
            Self::Fp8E4M3FnUnit | Self::Fp8E4M3Fn => Some(Fp8Format::E4M3Fn),
            Self::Fp8E5M2 => Some(Fp8Format::E5M2),
            Self::F32 | Self::BF16 | Self::F16 | Self::Int8 => None,
        }
    }

    fn row_scale(self, values: &[f32]) -> f32 {
        match self {
            Self::Int8 => quant_scale(values, 127.),
            Self::Fp8E4M3Fn | Self::Fp8E5M2 => {
                quant_scale(values, self.fp8_format().expect("FP8 codec").max_finite())
            }
            Self::Fp8E4M3FnUnit | Self::F16 | Self::BF16 | Self::F32 => 1.,
        }
    }

    const fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::BF16 | Self::F16)
    }

    /// Merge precision floors over the finite values each codec can
    /// return to the f32 row API. Both 16-bit formats contain every
    /// unit-scale E4M3FN value. Neither contains the other. A per-row
    /// scale can move even an 8-bit value outside either 16-bit format.
    /// Use the lossless row type when neither representation covers both.
    fn with_floor(self, floor: Self) -> Self {
        use KvDType::{BF16, F16, F32, Fp8E4M3FnUnit};
        match (self, floor) {
            (a, b) if a == b => a,
            (Fp8E4M3FnUnit, wide @ (F16 | BF16)) | (wide @ (F16 | BF16), Fp8E4M3FnUnit) => wide,
            _ => F32,
        }
    }
}

/// Key/value storage precision for one transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKvDType {
    pub key: KvDType,
    pub value: KvDType,
}

/// Resolved storage encodings for each layer's keys and values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvQuantConfig {
    layers: Vec<LayerKvDType>,
    bounds: [Option<KvErrorBound>; 2],
}

impl KvQuantConfig {
    /// Preserve component types without applying policy defaults or scale conversion.
    pub fn paired(key: KvDType, value: KvDType, num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvDType { key, value }; num_layers],
            bounds: [None; 2],
        }
    }

    /// Use one dtype for every key and value layer.
    pub fn homogeneous(dtype: KvDType, num_layers: usize) -> Self {
        Self::paired(dtype, dtype, num_layers)
    }

    /// Resolve deployment policy against the original per-layer K/V
    /// types. Only an explicit component default authorizes replacing
    /// that component's encoding. A minimum can only widen the result.
    pub fn with_policy(mut self, policy: &KvQuantPolicy) -> Result<Self, KvError> {
        policy.validate_axis()?;
        let num_layers = self.layers.len();
        if let Some((dtype, bound)) = policy.key.default {
            self.bounds[0] = Some(bound);
            for layer in &mut self.layers {
                layer.key = dtype;
            }
        }
        if let Some((dtype, bound)) = policy.value.default {
            self.bounds[1] = Some(bound);
            for layer in &mut self.layers {
                layer.value = dtype;
            }
        }
        apply_layer_overrides(&mut self.layers, &policy.key, num_layers, KvKind::Key)?;
        apply_layer_overrides(&mut self.layers, &policy.value, num_layers, KvKind::Value)?;
        for &layer in &policy.high_precision_layers {
            let layer = resolve_layer_index(layer, num_layers)?;
            self.layers[layer] = LayerKvDType {
                key: KvDType::F32,
                value: KvDType::F32,
            };
        }
        Ok(self)
    }

    /// A policy conversion must supply a bound. An unchanged source
    /// component retains its original encoding contract.
    pub fn error_bound(&self, kind: KvKind) -> Option<KvErrorBound> {
        self.bounds[usize::from(kind == KvKind::Value)]
    }

    pub fn layer(&self, layer: usize) -> Option<LayerKvDType> {
        self.layers.get(layer).copied()
    }

    pub(crate) fn has_bounds(&self) -> bool {
        self.bounds != [None; 2]
    }

    fn validate_geometry(
        &self,
        page_size: usize,
        layers: &[LayerTensorConfig],
    ) -> Result<(), KvError> {
        if self.num_layers() != layers.len() {
            return Err(KvError::InvalidQuantizationConfig(format!(
                "storage plan has {} layers for {} layer geometries, provide a K/V encoding pair for every layer",
                self.num_layers(),
                layers.len()
            )));
        }
        if page_size == 0 || layers.is_empty() || !layers.iter().all(|layer| layer.validate()) {
            return Err(KvError::InvalidTensorShape(
                "provide a positive page size and at least one KV layer with positive head count and component widths",
            ));
        }
        Ok(())
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn dtype(&self, layer: usize, kind: KvKind) -> KvDType {
        let layer = self.layers[layer];
        match kind {
            KvKind::Key => layer.key,
            KvKind::Value => layer.value,
        }
    }
}

/// Runtime-owned KV cache storage precision policy.
///
/// This is deployment policy, not model metadata: it describes how a particular
/// runtime chooses to store cache bytes. The package never selects it, and the
/// runtime validates it against the graph-visible dtype before use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvQuantPolicy {
    /// Storage precision for keys.
    pub key: KvComponentPolicy,
    /// Storage precision for values.
    pub value: KvComponentPolicy,
    /// Layers pinned to f32 regardless of component defaults; negative indices
    /// count from the end.
    pub high_precision_layers: Vec<i32>,
    /// Axis the runtime derives quantization scales along.
    pub quantization_axis: KvQuantAxis,
}

impl KvQuantPolicy {
    /// Only per-token scales satisfy the append invariant.
    fn validate_axis(&self) -> Result<(), KvError> {
        match self.quantization_axis {
            KvQuantAxis::PerToken => Ok(()),
            KvQuantAxis::PerChannel => Err(KvError::UnsupportedQuantizationAxis(
                "per_channel".to_string(),
            )),
        }
    }
}

/// Storage precision policy for one KV component (keys or values).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvComponentPolicy {
    /// Explicit replacement encoding and maximum round-trip error.
    /// None keeps the existing encoding and any existing bound.
    pub default: Option<(KvDType, KvErrorBound)>,
    /// Per-layer minimum precision, applied over the default.
    pub per_layer: Vec<LayerPrecisionRule>,
}

/// Minimum storage precision for a set of layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPrecisionRule {
    /// Layer indices; negative indices count from the end.
    pub layers: Vec<i32>,
    /// Require at least this precision. Incomparable encodings widen to FP32.
    pub min_precision: KvDType,
}

/// Axis a runtime derives KV quantization scales along.
///
/// Only per-token quantization (one scale per token, computed across
/// `head_dim`) can satisfy the append invariant that previously-stored tokens
/// are never requantized. Per-channel quantization derives each scale across
/// the token axis, so appending a new token would change the scale and force a
/// rewrite of every stored token; it is rejected explicitly rather than
/// silently ignored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum KvQuantAxis {
    /// One scale per token, computed across `head_dim`.
    #[default]
    PerToken,
    /// One scale per channel, computed across the token axis. Unsupported.
    PerChannel,
}

fn apply_layer_overrides(
    layers: &mut [LayerKvDType],
    policy: &KvComponentPolicy,
    num_layers: usize,
    kind: KvKind,
) -> Result<(), KvError> {
    for rule in &policy.per_layer {
        apply_layer_override(layers, rule, num_layers, kind)?;
    }
    Ok(())
}

fn apply_layer_override(
    layers: &mut [LayerKvDType],
    rule: &LayerPrecisionRule,
    num_layers: usize,
    kind: KvKind,
) -> Result<(), KvError> {
    let dtype = rule.min_precision;
    for &layer in &rule.layers {
        let layer = resolve_layer_index(layer, num_layers)?;
        let slot = match kind {
            KvKind::Key => &mut layers[layer].key,
            KvKind::Value => &mut layers[layer].value,
        };
        *slot = slot.with_floor(dtype);
    }
    Ok(())
}

fn resolve_layer_index(layer: i32, num_layers: usize) -> Result<usize, KvError> {
    let resolved = if layer < 0 {
        i64::try_from(num_layers).unwrap_or(i64::MAX) + i64::from(layer)
    } else {
        i64::from(layer)
    };
    if resolved < 0 || resolved >= i64::try_from(num_layers).unwrap_or(i64::MAX) {
        return Err(KvError::InvalidKvLayer { layer, num_layers });
    }
    Ok(resolved as usize)
}

/// One layer shares a head count and positions across K and V. Their
/// physical row strides are independent, even within the same page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerTensorConfig {
    pub num_kv_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
}

impl LayerTensorConfig {
    /// Equal-width keys and values.
    pub const fn new(num_kv_heads: usize, head_dim: usize) -> Self {
        Self::with_widths(num_kv_heads, head_dim, head_dim)
    }

    pub const fn with_widths(num_kv_heads: usize, key_width: usize, value_width: usize) -> Self {
        Self {
            num_kv_heads,
            key_width,
            value_width,
        }
    }

    pub const fn width(self, kind: KvKind) -> usize {
        match kind {
            KvKind::Key => self.key_width,
            KvKind::Value => self.value_width,
        }
    }

    pub const fn f32_len_per_token(self, kind: KvKind) -> usize {
        self.num_kv_heads * self.width(kind)
    }

    pub const fn validate(self) -> bool {
        self.num_kv_heads > 0 && self.key_width > 0 && self.value_width > 0
    }
}

/// Uniform construction shorthand. Use [`LayerTensorConfig`] for heterogeneous
/// layers or asymmetric keys and values. The page table retains the expanded
/// per-layer geometry for both construction paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageTensorConfig {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Tokens per page.
    pub page_size: usize,
    pub dtype: KvDType,
}

impl PageTensorConfig {
    pub fn f32_len_per_page(self) -> usize {
        self.num_layers * 2 * self.num_kv_heads * self.page_size * self.head_dim
    }

    pub fn f32_len_per_token_per_layer(self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn validate(self) -> bool {
        self.num_layers > 0 && self.num_kv_heads > 0 && self.head_dim > 0 && self.page_size > 0
    }

    /// Expand this uniform descriptor into one [`LayerTensorConfig`] per layer.
    pub fn to_layer_configs(self) -> Vec<LayerTensorConfig> {
        vec![LayerTensorConfig::new(self.num_kv_heads, self.head_dim); self.num_layers]
    }
}

/// K or V selector for page tensor indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvKind {
    Key,
    Value,
}

/// A physical page holding KV data for a fixed number of tokens.
///
/// Logical tensor shape is `[L, 2, H, P, D]`, where axis 1 is `0 = key`,
/// `1 = value`. Physical f32, f16, int8, and fp8 buffers contain only components
/// assigned to that precision. Quantized components use one scale per head.
/// The flat logical offset is:
/// `(((((layer * 2 + kv) * H + head) * P + token_offset) * D) + dim)`.
#[derive(Debug, Clone)]
pub struct Page {
    pub id: PageId,
    /// Number of active references (for CoW).
    pub ref_count: u32,
    /// Initialized physical span (0..=page_size). A sequence may see fewer
    /// rows after a fork or rewind. Bound its reads by its own logical length.
    pub filled: usize,
    /// Last access timestamp (for LRU eviction).
    pub last_access: u64,
    allocation_generation: u64,
    cow_bytes: u64,
    /// Physical page storage.
    store: Box<dyn KvPageStore>,
    store_layout: PageStoreLayout,
    storage_layout: Vec<ComponentStorage>,
}

#[derive(Debug, Clone, Copy)]
struct ComponentStorage {
    width: usize,
    dtype: KvDType,
    data_offset: usize,
    quantized_offset: usize,
    f16_offset: usize,
    fp8_offset: usize,
    scale_offset: usize,
}

impl Page {
    fn new(
        id: PageId,
        device: Device,
        page_size: usize,
        layer_configs: &[LayerTensorConfig],
        quant_config: Option<&KvQuantConfig>,
    ) -> Self {
        let mut storage_layout = Vec::new();
        let mut data_len = 0;
        let mut quantized_len = 0;
        let mut f16_len = 0;
        let mut fp8_len = 0;
        let mut scale_len = 0;
        if let Some(quant_config) = quant_config
            && !layer_configs.is_empty()
        {
            for (layer, geom) in layer_configs.iter().enumerate() {
                // Per-layer geometry: heterogeneous head_dim / num_kv_heads mean
                // each component (layer, key|value) can have a different length.
                let scale_slots = geom.num_kv_heads * page_size;
                for kind in [KvKind::Key, KvKind::Value] {
                    let width = geom.width(kind);
                    let component_len = scale_slots * width;
                    let dtype = quant_config.dtype(layer, kind);
                    storage_layout.push(ComponentStorage {
                        width,
                        dtype,
                        data_offset: data_len,
                        quantized_offset: quantized_len,
                        f16_offset: f16_len,
                        fp8_offset: fp8_len,
                        scale_offset: scale_len,
                    });
                    match dtype {
                        KvDType::F32 => data_len += component_len,
                        KvDType::Fp8E4M3FnUnit => fp8_len += component_len,
                        KvDType::BF16 | KvDType::F16 => f16_len += component_len,
                        KvDType::Int8 => {
                            quantized_len += component_len;
                            scale_len += scale_slots;
                        }
                        KvDType::Fp8E4M3Fn | KvDType::Fp8E5M2 => {
                            fp8_len += component_len;
                            scale_len += scale_slots;
                        }
                    }
                }
            }
        }
        let store_layout = PageStoreLayout {
            f16_len,
            f32_len: data_len,
            int8_len: quantized_len,
            fp8_len,
            scale_len,
        };
        Self {
            id,
            ref_count: 0,
            filled: 0,
            last_access: 0,
            allocation_generation: 0,
            cow_bytes: 0,
            store: HostPageStoreFactory
                .create(device, store_layout)
                .expect("host store allocation is infallible"),
            store_layout,
            storage_layout,
        }
    }

    /// Distinguish successive uses of one page id inside this page table.
    /// This is an allocation identity, not a write counter. Reuse requires
    /// a separate guarantee of immutable contents. On exhaustion never reuse.
    pub fn allocation_generation(&self) -> Option<u64> {
        (self.allocation_generation != u64::MAX).then_some(self.allocation_generation)
    }

    /// Declared residency of the store that owns this page's bytes.
    pub fn residency(&self) -> Device {
        self.store.residency()
    }

    /// Borrow host storage only when the owning store is host-addressable.
    pub fn host_view(&self) -> Option<HostPageStoreView<'_>> {
        self.store.host_view()
    }

    pub fn device_span(&self) -> Option<DevicePageSpan> {
        self.store.device_span()
    }

    /// Use the logical layout recorded when the page was allocated. The
    /// source and target can both have padding or expose no host view.
    fn copy_payload(&self, target: &mut dyn KvPageStore) -> Result<u64, KvError> {
        let expected = self.store_layout;
        if let Some(view) = self.host_view() {
            expected.check(view.layout())?;
        }
        if let Some(view) = target.host_view() {
            expected.check(view.layout())?;
        }
        let allocated = target.allocated_bytes();
        let residency = target.residency();
        let receipt = self.store.copy_to(target)?;
        // Even an atomic backend may have written the idle slot before
        // returning a malformed success. Leave it clean for the next owner.
        let validate = || {
            expected.check(receipt)?;
            if let Some(view) = target.host_view() {
                expected.check(view.layout())?;
            }
            if target.allocated_bytes() != allocated {
                return Err(KvError::MigrationLeaseInvariant(
                    "target changed size during copy, allocate the complete store in create",
                ));
            }
            if target.residency() != residency {
                return Err(KvError::PageStoreWrongResidency {
                    requested: residency,
                    actual: target.residency(),
                });
            }
            Ok(expected.host_allocated_bytes())
        };
        validate().inspect_err(|_| target.reset_storage())
    }

    /// Copy the complete physical payload to a candidate destination store.
    fn prepare_migration(
        &self,
        target: Device,
        factory: &dyn KvPageStoreFactory,
        telemetry: &TelemetryHandle,
        maximum: u64,
    ) -> Result<PreparedMigration, KvError> {
        let from = self.residency();
        let storage_types = self.storage_type_summary();
        let migration_error = |error: KvError| KvError::StateMigrationFailed {
            page_id: self.id,
            storage_types: storage_types.clone(),
            backend: factory.backend_name(),
            from,
            to: target,
            reason: error.to_string(),
        };
        factory
            .validate_target(target, self.store_layout)
            .map_err(migration_error)?;
        let mut replacement = factory
            .create(target, self.store_layout)
            .map_err(migration_error)?;
        let allocated = replacement.allocated_bytes();
        let observed = telemetry.0.as_ref().map(|t| t.temporary_store(allocated));
        if allocated > maximum {
            return Err(migration_error(KvError::MigrationLeaseInvariant(
                "target exceeds allocation_bytes, include all store padding in the factory bound",
            )));
        }
        if replacement.residency() != target {
            return Err(migration_error(KvError::PageStoreWrongResidency {
                requested: target,
                actual: replacement.residency(),
            }));
        }
        let bytes_copied = self
            .copy_payload(replacement.as_mut())
            .map_err(migration_error)?;
        if let Some(t) = &telemetry.0 {
            t.note_migration(bytes_copied);
        }
        Ok(PreparedMigration {
            replacement,
            allocated,
            observed,
            migration: PageMigration {
                from,
                to: target,
                bytes_copied,
            },
        })
    }

    fn storage_type_summary(&self) -> String {
        let mut types = Vec::new();
        for storage in &self.storage_layout {
            let name = match storage.dtype {
                KvDType::BF16 => "bf16",
                KvDType::Fp8E4M3FnUnit => "fp8-e4m3fn-unit",
                KvDType::F16 => "f16",
                KvDType::F32 => "f32",
                KvDType::Int8 => "int8",
                KvDType::Fp8E4M3Fn => "fp8-e4m3fn",
                KvDType::Fp8E5M2 => "fp8-e5m2",
            };
            if !types.contains(&name) {
                types.push(name);
            }
        }
        if types.is_empty() {
            "bookkeeping-only".to_owned()
        } else {
            types.join(",")
        }
    }

    /// Bytes this page's storage actually occupies.
    ///
    /// Measured from the live buffers rather than recomputed from the layout,
    /// so it cannot drift from what was allocated. A page carries storage only
    /// when the table was built with per-layer geometry; a bookkeeping-only
    /// table reports zero here, which is the honest answer.
    pub fn allocated_bytes(&self) -> u64 {
        self.store.allocated_bytes()
    }

    /// Payload copied to create this live page by splitting a shared
    /// page. Follows this allocation through tier moves. Reuse starts fresh.
    pub fn cow_bytes(&self) -> u64 {
        self.cow_bytes
    }

    pub fn reset_storage(&mut self) {
        self.cow_bytes = 0;
        self.filled = 0;
        self.store.reset_storage();
    }

    /// Read one scalar for `(component, head, token_offset, dim)`.
    ///
    /// `component` is the flat K/V component index `layer * 2 + kv`
    /// (`0 = key`, `1 = value`). The component owns its row stride.
    pub fn value_at_slot(
        &self,
        page_size: usize,
        component: usize,
        head: usize,
        token_offset: usize,
        dim: usize,
    ) -> Result<f32, KvError> {
        let view = self
            .store
            .host_view()
            .ok_or(KvError::PageNotHostAddressable(self.id))?;
        let storage = self.storage_layout[component];
        let head_dim = storage.width;
        let head_len = page_size * head_dim;
        let within = head * head_len + token_offset * head_dim + dim;
        Ok(match storage.dtype {
            KvDType::BF16 => {
                half::bf16::from_bits(view.f16_data[storage.f16_offset + within].to_bits()).to_f32()
            }
            KvDType::Fp8E4M3FnUnit => decode_fp8(
                view.fp8_data[storage.fp8_offset + within],
                Fp8Format::E4M3Fn,
            ),
            KvDType::F16 => view.f16_data[storage.f16_offset + within].to_f32(),
            KvDType::F32 => view.data[storage.data_offset + within],
            KvDType::Int8 => {
                let scale =
                    view.quant_scales[storage.scale_offset + head * page_size + token_offset];
                f32::from(view.quantized_data[storage.quantized_offset + within]) * scale
            }
            KvDType::Fp8E4M3Fn | KvDType::Fp8E5M2 => {
                let scale =
                    view.quant_scales[storage.scale_offset + head * page_size + token_offset];
                decode_fp8(
                    view.fp8_data[storage.fp8_offset + within],
                    storage.dtype.fp8_format().expect("fp8 dtype"),
                ) * scale
            }
        })
    }

    /// Store one token's `head_dim` values for a single `(component, head)` slot.
    ///
    /// `component` is the flat K/V component index `layer * 2 + kv` (`0 = key`,
    /// `1 = value`). Each component owns its row stride. For
    /// quantized components this computes a per-`(head, token)` scale from
    /// *only* this token's values and writes only this token's bytes, so
    /// previously-stored tokens in the page are never dequantized or
    /// requantized. This bounds the quantization error to a single round-trip
    /// per KV write regardless of how full the page is.
    pub(crate) fn write_head_token(
        &mut self,
        page_size: usize,
        component: usize,
        head: usize,
        token_offset: usize,
        values: &[f32],
    ) -> Result<(), KvError> {
        if values.len() != self.storage_layout[component].width {
            return Err(KvError::InvalidTensorShape(
                "supply one head row matching this KV component width",
            ));
        }
        let view = self
            .store
            .host_view_mut()
            .ok_or(KvError::PageNotHostAddressable(self.id))?;
        let storage = self.storage_layout[component];
        let head_dim = storage.width;
        let head_len = page_size * head_dim;
        let within = head * head_len + token_offset * head_dim;
        match storage.dtype {
            KvDType::BF16 => {
                let offset = storage.f16_offset + within;
                for (out, &v) in view.f16_data[offset..offset + head_dim]
                    .iter_mut()
                    .zip(values)
                {
                    *out = half::f16::from_bits(half::bf16::from_f32(v).to_bits());
                }
            }
            KvDType::Fp8E4M3FnUnit => {
                let offset = storage.fp8_offset + within;
                for (out, &v) in view.fp8_data[offset..offset + head_dim]
                    .iter_mut()
                    .zip(values)
                {
                    *out = encode_fp8(v, Fp8Format::E4M3Fn);
                }
            }
            KvDType::F16 => {
                use half::slice::HalfFloatSliceExt;
                let offset = storage.f16_offset + within;
                view.f16_data[offset..offset + head_dim].convert_from_f32_slice(values);
            }
            KvDType::F32 => {
                let offset = storage.data_offset + within;
                view.data[offset..offset + head_dim].copy_from_slice(values);
            }
            KvDType::Int8 => {
                let scale = storage.dtype.row_scale(values);
                view.quant_scales[storage.scale_offset + head * page_size + token_offset] = scale;
                let offset = storage.quantized_offset + within;
                for (output, value) in view.quantized_data[offset..offset + head_dim]
                    .iter_mut()
                    .zip(values)
                {
                    *output = encode_int8(*value, scale);
                }
            }
            KvDType::Fp8E4M3Fn | KvDType::Fp8E5M2 => {
                let format = storage.dtype.fp8_format().expect("fp8 dtype");
                let scale = storage.dtype.row_scale(values);
                view.quant_scales[storage.scale_offset + head * page_size + token_offset] = scale;
                let offset = storage.fp8_offset + within;
                for (output, value) in view.fp8_data[offset..offset + head_dim]
                    .iter_mut()
                    .zip(values)
                {
                    *output = encode_fp8(value / scale, format);
                }
            }
        }
        Ok(())
    }

    /// Borrow one token's contiguous `head_dim` f32 row for `(component, head,
    /// token_offset)`, or `None` when this component is not stored as F32.
    ///
    /// F32 components lay each `(head, token)` row out contiguously in
    /// [`HostPageStore::data`] (see `Page::write_head_token`), so a
    /// runtime-managed (paged) attention reader can attend over the page **in
    /// place** — no dequantization and no copy. A quantized component has no
    /// contiguous f32 row to borrow and returns `None`, so the caller must fall
    /// back to the per-element [`Page::value_at_slot`] dequantizing path.
    pub fn head_token_f32(
        &self,
        page_size: usize,
        component: usize,
        head: usize,
        token_offset: usize,
    ) -> Option<&[f32]> {
        let storage = self.storage_layout[component];
        let head_dim = storage.width;
        if storage.dtype != KvDType::F32 {
            return None;
        }
        let view = self.store.host_view()?;
        let head_len = page_size * head_dim;
        let within = head * head_len + token_offset * head_dim;
        let offset = storage.data_offset + within;
        Some(&view.data[offset..offset + head_dim])
    }

    pub fn has_quantized_storage(&self) -> bool {
        self.storage_layout
            .iter()
            .any(|storage| storage.dtype.is_quantized())
    }
}

/// Symmetric quantization scale for one token/head slice: the max absolute
/// finite value divided by the format's positive dynamic range. Returns `1.0`
/// for an all-zero slice so decode is a no-op.
fn quant_scale(values: &[f32], denominator: f32) -> f32 {
    let max_abs = values
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f32, |acc, value| acc.max(value.abs()));
    if max_abs == 0.0 {
        1.0
    } else {
        // The encoded peak is at most denominator. Keep its inverse
        // transform finite even if division rounds the scale upward at
        // f32::MAX. At the other end a nonzero row must never divide by
        // zero, including rows consisting entirely of subnormals.
        let scale = (max_abs / denominator).max(f32::from_bits(1));
        if (scale * denominator).is_infinite() {
            scale.next_down()
        } else {
            scale
        }
    }
}

fn encode_int8(value: f32, scale: f32) -> i8 {
    (value / scale).round().clamp(-127.0, 127.0) as i8
}

/// Cumulative KV page activity since the table was created.
///
/// Counters rather than a timeline: what a user needs to know is whether the
/// pool is under pressure. A run with evictions or, worse, allocation failures
/// is thrashing, and no per-token latency number explains that on its own.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PageStats {
    /// Pages handed out by [`PageTable::allocate`].
    pub allocations: u64,
    /// Allocations that found no page: the hot pool was exhausted.
    pub allocation_failures: u64,
    /// Pages returned to the free list (the last reference was dropped).
    pub frees: u64,
    /// Pages demoted off the hot tier to make room for an allocation.
    pub hot_evictions: u64,
    /// Pages reclaimed by evicting a cached prefix.
    pub prefix_evictions: u64,
}

/// A readable picture of what the page pool currently holds.
///
/// Cumulative counters answer "what has happened"; this answers "what is here
/// now", which is the question when a pool is filling up and you want to know
/// whether it is one runaway conversation or many small ones sharing badly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageUsage {
    pub page_size: usize,
    /// Pages the pool can hand out before it has to evict.
    pub capacity: usize,
    /// Pages currently referenced by a sequence or a cached prefix.
    pub in_use: usize,
    /// Pages on the free list of the hot tier.
    pub free: usize,
    /// Token slots actually filled across in-use pages, against the slots those
    /// pages could hold. The gap is the cost of paging: partially filled pages.
    pub filled_slots: usize,
    pub slot_capacity: usize,
    /// In-use pages with more than one reference, i.e. genuinely shared.
    pub shared: usize,
    /// How many in-use pages carry each reference count, ascending.
    pub references: Vec<(u32, usize)>,
    /// Live sequences and what they hold.
    pub sequences: Vec<SequenceUsage>,
    /// Pages per tier, for pools that spill beyond the hot tier.
    pub tiers: Vec<(Device, usize)>,
}

/// One live sequence's share of the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceUsage {
    pub sequence: SequenceId,
    pub pages: usize,
    pub tokens: usize,
    /// Of this sequence's pages, how many it shares with someone else. A
    /// conversation that attached to a cached prefix is mostly shared.
    pub shared: usize,
}

/// Cloning duplicates every page's storage but **not** the governor's grant:
/// the copy reports `leased_bytes() == None` and occupies memory nobody leased.
///
/// The clone exists for one caller — a speculative rewind validated on a copy
/// before the real pool is touched (`kv_bridge::rewind_materialized_ort_past`).
/// That is an expensive way to get transactional semantics on a real pool, and
/// removing it is tracked separately; until then the behaviour is pinned by a
/// test rather than left to chance, so nobody reads a clone's zero lease as
/// evidence that pools are ungoverned.
pub struct PageTable {
    /// Logical sequence → ordered list of page IDs.
    pub sequences: HashMap<SequenceId, Vec<PageId>>,
    /// Logical sequence → current token length.
    pub sequence_lengths: HashMap<SequenceId, usize>,
    /// Logical sequence → absolute position of the first retained *window*
    /// token. With attention sinks this is the start of the window run, which
    /// sits after the pinned sink prefix (see `sequence_sink_lens`).
    pub sequence_starts: HashMap<SequenceId, usize>,
    /// Logical sequence → number of pinned leading "attention sink" tokens.
    ///
    /// Zero for the common contiguous case. When positive, the retained buffer
    /// is the disjoint union `[0, sink_len) ∪ [window_start, len)` stored
    /// contiguously as `[sink pages | window pages]`; `sink_len` is always a
    /// multiple of `page_size`, and `window_start >= sink_len`.
    pub sequence_sink_lens: HashMap<SequenceId, usize>,
    /// All physical pages.
    pub(crate) pages: HashMap<PageId, Page>,
    /// Free pages per device.
    free_pages: HashMap<Device, Vec<PageId>>,
    /// Tokens per page.
    pub(crate) page_size: usize,
    /// Per-layer head count and component widths. Empty for a page table
    /// without tensor storage.
    pub(crate) layer_configs: Vec<LayerTensorConfig>,
    /// Per-layer key/value precision policy.
    pub(crate) quant_config: Option<KvQuantConfig>,
    /// Monotonic clock for LRU.
    clock: u64,
    /// Maximum number of live pages allowed in the hot tier.
    hot_capacity: usize,
    /// Next page id for cold-offload-backed growth beyond the initial hot pool.
    next_page_id: PageId,
    /// The governor's grant covering this pool's page storage.
    ///
    /// Includes free slots. Migrations transfer replacement grants into the
    /// pool and release the displaced stores. Dropping the pool returns the
    /// remaining bytes. Ungoverned tables carry no grant.
    pool_lease: Option<MemoryLease>,
    /// Cumulative page activity, for reporting.
    stats: PageStats,
    /// Optional lock-free mirror of this pool's aggregate state.
    ///
    /// `None` on every path that does not observe the pool, so the cost when
    /// absent is one `Option` check per mutation and no stores.
    telemetry: TelemetryHandle,
    migration_factory: Arc<dyn KvPageStoreFactory>,
}

/// Holds the optional telemetry mirror, and **drops it on clone**.
///
/// A cloned page table is a different pool: it has its own pages, its own
/// reference counts, and its own statistics. Carrying the `Arc` across the
/// clone would give two independent pools one shared set of gauges, so every
/// number would be the sum of two unrelated things. Dropping it means a clone
/// simply publishes nothing until something attaches telemetry to it, which is
/// wrong in no direction.
#[derive(Debug, Default)]
struct TelemetryHandle(Option<Arc<KvTelemetry>>);

impl Drop for TelemetryHandle {
    fn drop(&mut self) {
        if let Some(t) = &self.0 {
            t.end_traffic();
        }
    }
}

struct PreparedMigration {
    allocated: u64,
    replacement: Box<dyn KvPageStore>,
    observed: Option<TemporaryStore>,
    migration: PageMigration,
}

impl Page {
    // Adopt the incoming grant before this infallible swap. Release the
    // displaced grant only after dropping the old store, including on undo.
    fn install_store(
        &mut self,
        store: Box<dyn KvPageStore>,
        observed: &mut Option<TemporaryStore>,
        pool: &mut Option<MemoryLease>,
    ) {
        let displaced = self.allocated_bytes();
        if let Some(t) = observed {
            t.replaces(displaced);
        }
        self.store = store;
        if let Some(lease) = pool {
            let returned = lease.shrink(displaced);
            debug_assert_eq!(returned, displaced);
        }
    }
}

impl Clone for TelemetryHandle {
    fn clone(&self) -> Self {
        Self(None)
    }
}

impl Clone for PageTable {
    fn clone(&self) -> Self {
        Self {
            sequences: self.sequences.clone(),
            sequence_lengths: self.sequence_lengths.clone(),
            sequence_starts: self.sequence_starts.clone(),
            sequence_sink_lens: self.sequence_sink_lens.clone(),
            pages: self.pages.clone(),
            free_pages: self.free_pages.clone(),
            page_size: self.page_size,
            layer_configs: self.layer_configs.clone(),
            quant_config: self.quant_config.clone(),
            stats: self.stats,
            telemetry: self.telemetry.clone(),
            migration_factory: Arc::clone(&self.migration_factory),
            clock: self.clock,
            hot_capacity: self.hot_capacity,
            next_page_id: self.next_page_id,
            // A lease is a grant to one holder. Duplicating it would let two
            // pools claim the same bytes, so the copy carries none and is
            // therefore ungoverned -- see the type's documentation.
            pool_lease: None,
        }
    }
}

struct PageAllocationCheckpoint {
    device: Device,
    reused_page: Option<Page>,
    evicted_hot: Option<(PageId, Box<dyn KvPageStore>)>,
    observed_snapshot: Option<TemporaryStore>,
    stats: PageStats,
    clock: u64,
    next_page_id: PageId,
    persistent_growth: Option<MemoryLease>,
    snapshot_grant: Option<MemoryLease>,
}

impl PageTable {
    /// Physical pages are tied to this pool's layout and allocation grants.
    /// Observe them by reference so a caller cannot swap in foreign storage.
    pub fn pages(&self) -> &HashMap<PageId, Page> {
        &self.pages
    }

    /// Tokens per page, fixed for the life of the pool.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Per-layer geometry used to allocate the physical components.
    pub fn layer_configs(&self) -> &[LayerTensorConfig] {
        &self.layer_configs
    }

    /// Resolved component codecs, also used for future pool growth.
    /// A bookkeeping-only table has no storage plan.
    pub fn quant_config(&self) -> Option<&KvQuantConfig> {
        self.quant_config.as_ref()
    }

    /// Replace the factory used for subsequent tier migrations.
    ///
    /// Existing page stores are unchanged until explicitly migrated.
    pub fn set_migration_factory(&mut self, factory: Arc<dyn KvPageStoreFactory>) {
        self.migration_factory = factory;
    }

    fn live_page(&self, id: PageId) -> Result<&Page, KvError> {
        self.pages
            .get(&id)
            .filter(|page| page.ref_count > 0)
            .ok_or(KvError::PageNotFound(id))
    }

    /// Migrate one live page without displacing peers. Use promote_to_hot
    /// when the caller allows an LRU eviction.
    pub fn migrate_page(
        &mut self,
        page_id: PageId,
        target: Device,
    ) -> Result<PageMigration, KvError> {
        let page = self.live_page(page_id)?;
        if !matches!(page.residency(), Device::Gpu(_)) && self.hot_tier_full_for(target) {
            return Err(KvError::OutOfMemory {
                needed: 1,
                available: 0,
            });
        }
        if page.residency() == target {
            return Ok(PageMigration {
                from: target,
                to: target,
                bytes_copied: 0,
            });
        }
        self.move_to_available_tier(page_id, target)
    }

    fn move_to_available_tier(
        &mut self,
        page_id: PageId,
        target: Device,
    ) -> Result<PageMigration, KvError> {
        let mut grant = None;
        let prepared = self.prepare_move(self.live_page(page_id)?, target, &mut grant)?;
        self.absorb_grant(grant)?;
        Ok(self.install_move(page_id, prepared))
    }

    fn migrate_residency_set(
        &mut self,
        moves: impl IntoIterator<Item = (PageId, Device)>,
    ) -> Result<(), KvError> {
        // One grant for the complete write set. On failure candidates drop
        // before the grant. No page changes until the whole set is funded.
        let mut grant = None;
        let mut candidates = Vec::new();
        for (id, target) in moves {
            let page = self.live_page(id)?;
            let prepared = self.prepare_move(page, target, &mut grant)?;
            candidates.push((id, prepared));
        }
        self.absorb_grant(grant)?;
        for (id, prepared) in candidates {
            self.install_move(id, prepared);
        }
        Ok(())
    }

    fn prepare_move(
        &self,
        page: &Page,
        target: Device,
        grant: &mut Option<MemoryLease>,
    ) -> Result<PreparedMigration, KvError> {
        let factory = self.migration_factory.as_ref();
        let maximum = factory.allocation_bytes(target, page.store_layout);
        if let Some(lease) = grant {
            lease.grow(maximum).map_err(KvError::MigrationPressure)?;
        } else {
            *grant = self.reserve_transient(maximum)?;
        }
        let prepared = page.prepare_migration(target, factory, &self.telemetry, maximum)?;
        if let Some(lease) = grant {
            lease.shrink(maximum - prepared.allocated);
        }
        Ok(prepared)
    }

    fn install_move(&mut self, id: PageId, mut prepared: PreparedMigration) -> PageMigration {
        self.pages
            .get_mut(&id)
            .expect("prepared page exists")
            .install_store(
                prepared.replacement,
                &mut prepared.observed,
                &mut self.pool_lease,
            );
        prepared.migration
    }

    fn reserve_transient(&self, bytes: u64) -> Result<Option<MemoryLease>, KvError> {
        self.pool_lease
            .as_ref()
            .map(|lease| {
                lease
                    .reserve_sibling(bytes)
                    .map_err(KvError::MigrationPressure)
            })
            .transpose()
    }

    /// Split a shared page. A free backing store can still require a hot
    /// eviction after a restore. Defer that eviction until the copy succeeds.
    pub(crate) fn copy_for_write(
        &mut self,
        source: PageId,
        device: Device,
    ) -> Result<PageId, KvError> {
        let from = self.live_page(source)?;
        let mut evict = false;
        if let Some(&target) = self.free_pages.get(&device).and_then(|ids| ids.last()) {
            evict = self.hot_tier_full_for(device);
            let to = self
                .pages
                .get(&target)
                .ok_or(KvError::PageNotFound(target))?;
            if to.ref_count != 0 || to.residency() != device {
                return Err(KvError::MigrationLeaseInvariant(
                    "copy-on-write destination is not idle on the requested tier, rebuild the page pool",
                ));
            }
            if from.store.supports_atomic_copy() && to.store.supports_atomic_copy() {
                self.copy_page_for_write(source, target, evict)?;
                return Ok(self.claim_copied_page(device, target));
            }
        }
        // A potentially partial copy or a displaced eviction victim needs
        // rollback storage. Growth can also evict the source, so resolve it
        // again after allocation.
        let (target, mut checkpoint) = self.allocate_for_copy(device)?;
        if let Err(error) = self
            .copy_page_for_write(source, target, evict)
            .and_then(|()| self.absorb_grant(checkpoint.persistent_growth.take()))
        {
            self.rollback_allocation(&mut checkpoint, target)?;
            return Err(error);
        }
        if checkpoint.reused_page.is_some() {
            return Ok(self.claim_copied_page(device, target));
        }
        Ok(target)
    }

    fn claim_copied_page(&mut self, device: Device, target: PageId) -> PageId {
        let claimed = self
            .claim_free_page(device, |_| {})
            .expect("exclusive free list");
        debug_assert_eq!(claimed, target);
        self.record_allocation(Some(claimed));
        claimed
    }

    fn copy_page_for_write(
        &mut self,
        source: PageId,
        target: PageId,
        evict: bool,
    ) -> Result<(), KvError> {
        if source == target {
            return Err(KvError::MigrationLeaseInvariant(
                "copy-on-write target aliases its source, rebuild the page pool",
            ));
        }
        let [from, to] = self.pages.get_disjoint_mut([&source, &target]);
        let from = from.ok_or(KvError::PageNotFound(source))?;
        let to = to.ok_or(KvError::PageNotFound(target))?;
        from.store_layout.check(to.store_layout)?;
        let copied = from.copy_payload(to.store.as_mut())?;
        if let Some(t) = &self.telemetry.0 {
            t.note_cow(copied);
        }
        to.cow_bytes = copied;
        to.filled = from.filled;
        if evict && let Err(err) = self.evict_lru_hot(Some(target)) {
            // Atomic copies have no checkpoint. Return the idle page clean.
            // The fallback path also restores its exact pre-copy snapshot.
            self.pages
                .get_mut(&target)
                .expect("copy destination")
                .reset_storage();
            return Err(err);
        }
        Ok(())
    }

    // Growth always constructs a Host store in the pool layout. A migrated
    // page may have a different physical size.
    fn growth_bytes(&self) -> u64 {
        Self::planned_pool_bytes(
            self.page_size,
            1,
            &self.layer_configs,
            self.quant_config.as_ref(),
        )
    }

    // Reserve before evicting.
    fn reserve_growth(&self) -> Result<Option<MemoryLease>, KvError> {
        if self.pool_lease.is_none() {
            return Ok(None);
        }
        self.reserve_transient(self.growth_bytes())
    }

    /// Refuse only when even the first private hot page cannot fit alongside
    /// this pool. Other users can release memory, so current free bytes alone
    /// cannot establish failure. Allocation still checks the live grant.
    pub fn check_hot_page_budget(&self) -> Result<(), KvError> {
        if self.free_count(Device::Gpu(0)) == 0
            && let Some(lease) = &self.pool_lease
            && let Some(limit) = lease.configured_byte_limit()
            && self.growth_bytes() > limit.saturating_sub(lease.bytes())
        {
            return Err(KvError::OutOfMemory {
                needed: 1,
                available: 0,
            });
        }
        Ok(())
    }

    fn allocate_for_copy(
        &mut self,
        device: Device,
    ) -> Result<(PageId, PageAllocationCheckpoint), KvError> {
        let reused_page_ref = self
            .free_pages
            .get(&device)
            .and_then(|pages| pages.last())
            .and_then(|page_id| self.pages.get(page_id));
        let evicted_page = if matches!(device, Device::Gpu(_))
            && self.free_count(device) == 0
            && self.hot_used_count() >= self.hot_capacity
        {
            self.pages
                .iter()
                .filter(|(_, page)| {
                    page.ref_count > 0 && matches!(page.residency(), Device::Gpu(_))
                })
                .min_by_key(|(_, page)| page.last_access)
                .map(|(page_id, page)| (*page_id, page))
        } else {
            None
        };
        let reused_snapshot_bytes = reused_page_ref.map_or(0, Page::allocated_bytes);
        let victim_snapshot_bytes = evicted_page.map_or(0, |(_, page)| page.allocated_bytes());
        let persistent_growth = if reused_page_ref.is_none() {
            self.reserve_growth()?
        } else {
            None
        };
        // Only state displaced by allocation needs rollback storage.
        let transient_bytes = reused_snapshot_bytes.saturating_add(victim_snapshot_bytes);
        let transient_lease = self.reserve_transient(transient_bytes)?;
        let reused_page = reused_page_ref.cloned();
        let evicted_hot = evicted_page.map(|(page_id, page)| (page_id, page.store.clone()));
        // A free destination and an eviction victim are mutually exclusive.
        let snapshot_bytes = reused_page.as_ref().map(Page::allocated_bytes).or_else(|| {
            evicted_hot
                .as_ref()
                .map(|(_, store)| store.allocated_bytes())
        });
        let observed_snapshot = self
            .telemetry
            .0
            .as_ref()
            .and_then(|t| snapshot_bytes.map(|bytes| t.snapshot_store(bytes)));
        if snapshot_bytes.unwrap_or_default() != transient_bytes {
            return Err(KvError::MigrationLeaseInvariant(
                "rollback clone changed size, preserve allocated_bytes in clone_store",
            ));
        }
        let checkpoint = PageAllocationCheckpoint {
            device,
            observed_snapshot,
            reused_page,
            evicted_hot,
            stats: self.stats,
            clock: self.clock,
            next_page_id: self.next_page_id,
            persistent_growth,
            snapshot_grant: transient_lease,
        };
        if let Some(idle) = &checkpoint.reused_page {
            // Keep the destination idle until copy and eviction succeed.
            let id = idle.id;
            self.pages.get_mut(&id).expect("idle page").reset_storage();
            return Ok((id, checkpoint));
        }
        let page = self
            .allocate_counted(device, Some(&checkpoint))
            .ok_or_else(|| KvError::OutOfMemory {
                needed: 1,
                available: self.free_count(device),
            })?;
        Ok((page, checkpoint))
    }

    fn absorb_grant(&mut self, grant: Option<MemoryLease>) -> Result<(), KvError> {
        let Some(growth) = grant else {
            return Ok(());
        };
        self.pool_lease
            .as_mut()
            .ok_or(KvError::MigrationLeaseInvariant(
                "governed storage lost its owning pool lease",
            ))?
            .absorb_sibling(growth)
            .map_err(KvError::MigrationPressure)
    }

    fn rollback_allocation(
        &mut self,
        checkpoint: &mut PageAllocationCheckpoint,
        allocated_page: PageId,
    ) -> Result<(), KvError> {
        if let Some(page) = checkpoint.reused_page.take() {
            if let Some(t) = &mut checkpoint.observed_snapshot {
                t.replaces(self.pages[&allocated_page].allocated_bytes());
            }
            self.pages.insert(allocated_page, page);
            return Ok(());
        } else if let Some(page) = self.pages.remove(&allocated_page)
            && let Some(t) = &self.telemetry.0
        {
            t.remove_store(page.allocated_bytes());
        }
        self.stats = checkpoint.stats;
        self.clock = checkpoint.clock;
        self.next_page_id = checkpoint.next_page_id;
        if let Some((page_id, store)) = checkpoint.evicted_hot.take() {
            self.absorb_grant(checkpoint.snapshot_grant.take())?;
            let page = self
                .pages
                .get_mut(&page_id)
                .ok_or(KvError::PageNotFound(page_id))?;
            debug_assert_eq!(store.residency(), checkpoint.device);
            page.install_store(
                store,
                &mut checkpoint.observed_snapshot,
                &mut self.pool_lease,
            );
        }
        self.note_ref_count_change(1, 0);
        self.publish_counters();
        Ok(())
    }

    pub fn new(page_size: usize, num_gpu_pages: usize) -> Self {
        Self::new_with_storage(page_size, num_gpu_pages, None, None)
    }

    pub fn new_with_tensor_config(
        page_size: usize,
        num_gpu_pages: usize,
        tensor_config: Option<PageTensorConfig>,
    ) -> Self {
        let quant_config =
            tensor_config.map(|config| KvQuantConfig::homogeneous(config.dtype, config.num_layers));
        Self::new_with_storage(page_size, num_gpu_pages, tensor_config, quant_config)
    }

    pub fn new_with_quant_config(
        page_size: usize,
        num_gpu_pages: usize,
        tensor_config: PageTensorConfig,
        quant_config: KvQuantConfig,
    ) -> Result<Self, KvError> {
        if quant_config.num_layers() != tensor_config.num_layers {
            return Err(KvError::InvalidQuantizationConfig(
                "quantization layer count must match tensor config".to_owned(),
            ));
        }
        if page_size != tensor_config.page_size || !tensor_config.validate() {
            return Err(KvError::InvalidTensorShape(
                "provide positive KV dimensions and a page size matching the tensor configuration",
            ));
        }
        Ok(Self::new_with_storage(
            page_size,
            num_gpu_pages,
            Some(tensor_config),
            Some(quant_config),
        ))
    }

    /// Build a page table with **heterogeneous** per-layer KV geometry.
    ///
    /// Each layer declares a head count and two component widths.
    /// Every component uses `dtype`.
    pub fn new_with_layer_configs(
        page_size: usize,
        num_gpu_pages: usize,
        dtype: KvDType,
        layer_configs: Vec<LayerTensorConfig>,
    ) -> Self {
        let quant_config = KvQuantConfig::homogeneous(dtype, layer_configs.len());
        Self::new_with_layer_storage(page_size, num_gpu_pages, layer_configs, quant_config)
    }

    /// Heterogeneous per-layer geometry with an explicit KV precision policy.
    pub fn new_with_layer_quant_config(
        page_size: usize,
        num_gpu_pages: usize,
        layer_configs: Vec<LayerTensorConfig>,
        quant_config: KvQuantConfig,
    ) -> Result<Self, KvError> {
        quant_config.validate_geometry(page_size, &layer_configs)?;
        Ok(Self::new_with_layer_storage(
            page_size,
            num_gpu_pages,
            layer_configs,
            quant_config,
        ))
    }

    fn new_with_layer_storage(
        page_size: usize,
        num_gpu_pages: usize,
        layer_configs: Vec<LayerTensorConfig>,
        quant_config: KvQuantConfig,
    ) -> Self {
        assert!(!layer_configs.is_empty(), "layer_configs must be non-empty");
        assert!(
            layer_configs.iter().all(|geom| geom.validate()),
            "invalid per-layer tensor config"
        );
        Self::build(page_size, num_gpu_pages, layer_configs, Some(quant_config))
    }

    fn new_with_storage(
        page_size: usize,
        num_gpu_pages: usize,
        tensor_config: Option<PageTensorConfig>,
        quant_config: Option<KvQuantConfig>,
    ) -> Self {
        if let Some(config) = tensor_config {
            assert_eq!(
                page_size, config.page_size,
                "page_size must match tensor config"
            );
            assert!(config.validate(), "invalid page tensor config");
        }
        let layer_configs = tensor_config
            .map(PageTensorConfig::to_layer_configs)
            .unwrap_or_default();
        Self::build(page_size, num_gpu_pages, layer_configs, quant_config)
    }

    fn build(
        page_size: usize,
        num_gpu_pages: usize,
        layer_configs: Vec<LayerTensorConfig>,
        quant_config: Option<KvQuantConfig>,
    ) -> Self {
        let mut pages = HashMap::new();
        let mut free_pages = vec![];
        for i in 0..num_gpu_pages {
            let id = i as PageId;
            pages.insert(
                id,
                Page::new(
                    id,
                    Device::Gpu(0),
                    page_size,
                    &layer_configs,
                    quant_config.as_ref(),
                ),
            );
            free_pages.push(id);
        }

        let mut free_map = HashMap::new();
        free_map.insert(Device::Gpu(0), free_pages);

        Self {
            sequences: HashMap::new(),
            sequence_lengths: HashMap::new(),
            sequence_starts: HashMap::new(),
            sequence_sink_lens: HashMap::new(),
            pages,
            free_pages: free_map,
            page_size,
            layer_configs,
            quant_config,
            stats: PageStats::default(),
            telemetry: TelemetryHandle::default(),
            migration_factory: Arc::new(HostPageStoreFactory),
            clock: 0,
            hot_capacity: num_gpu_pages,
            next_page_id: num_gpu_pages as PageId,
            pool_lease: None,
        }
    }

    /// Build a pool whose storage is granted by a memory governor.
    ///
    /// The size is planned first and leased before a single page is allocated.
    /// Allocating and asking afterwards is how a budget gets exceeded while
    /// every counter still reports that it was respected, so a refusal here
    /// returns an error rather than a smaller pool: silently shrinking would
    /// trade an explicit failure for mysteriously worse generation quality
    /// later, when the pool ran dry mid-sequence.
    pub fn new_leased(
        page_size: usize,
        num_gpu_pages: usize,
        quant_config: KvQuantConfig,
        layer_configs: Vec<LayerTensorConfig>,
        governor: &dyn nxrt_memory_governor::MemoryGovernor,
        tier: nxrt_memory_api::Tier,
        holder: nxrt_memory_governor::HolderId,
    ) -> Result<Self, KvError> {
        quant_config.validate_geometry(page_size, &layer_configs)?;
        let planned = Self::planned_pool_bytes(
            page_size,
            num_gpu_pages,
            &layer_configs,
            Some(&quant_config),
        );
        if planned > isize::MAX as u64 {
            return Err(KvError::InvalidTensorShape(
                "paged KV pool exceeds addressable storage, reduce its dimensions or page count",
            ));
        }
        let lease =
            governor.reserve(tier, planned, nxrt_memory_api::MemoryRole::KvCache, holder)?;
        let mut table =
            Self::new_with_layer_storage(page_size, num_gpu_pages, layer_configs, quant_config);
        // Checked in release too, not just debug. An under-plan means the pool
        // occupies more than it leased while the ledger reports success, which
        // is the one failure this contract exists to prevent -- so it must not
        // be a class of bug that only shows up in a debug build.
        let actual = table.pool_bytes();
        if actual != planned {
            return Err(KvError::PoolSizeMismatch { planned, actual });
        }
        table.pool_lease = Some(lease);
        Ok(table)
    }

    /// Bytes this pool currently holds a grant for, or `None` if ungoverned.
    pub fn leased_bytes(&self) -> Option<u64> {
        self.pool_lease
            .as_ref()
            .map(nxrt_memory_governor::MemoryLease::bytes)
    }
    /// Bytes occupied by pages that are currently referenced by something.
    ///
    /// Each page counts once however many sequences share it, so this is what a
    /// memory lease can be compared against. Free pages in a pre-allocated pool
    /// still occupy memory, so this is a lower bound on the pool, not a
    /// replacement for [`Self::pool_bytes`].
    pub fn resident_bytes(&self) -> u64 {
        self.pages
            .values()
            .filter(|page| page.ref_count > 0)
            .map(Page::allocated_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Bytes one page of this pool occupies, or zero for a bookkeeping-only pool.
    pub fn bytes_per_page(&self) -> u64 {
        self.pages.values().next().map_or(0, Page::allocated_bytes)
    }

    /// Bytes the whole page pool actually occupies.
    ///
    /// This is what a memory lease has to cover. It is summed from the live
    /// pages rather than recomputed, so it reports what was allocated even if
    /// the planning arithmetic below ever drifts from the allocator.
    pub fn pool_bytes(&self) -> u64 {
        self.pages
            .values()
            .map(Page::allocated_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Bytes a pool of `num_pages` *would* occupy, before allocating one.
    ///
    /// Needed because a lease has to be granted before the memory is taken:
    /// allocating first and asking afterwards is how a budget gets exceeded
    /// while reporting that it was respected. Mirrors [`Page::new`]'s layout,
    /// and a test pins the two together so the mirror cannot rot.
    pub fn planned_pool_bytes(
        page_size: usize,
        num_pages: usize,
        layer_configs: &[LayerTensorConfig],
        quant_config: Option<&KvQuantConfig>,
    ) -> u64 {
        let Some(quant_config) = quant_config else {
            return 0;
        };
        if layer_configs.len() != quant_config.num_layers() {
            // An incompatible plan has no admissible byte estimate.
            return u64::MAX;
        }
        let f32_bytes = size_of::<f32>() as u64;
        let mut per_page = 0u64;
        for (layer, geom) in layer_configs.iter().enumerate() {
            let scale_slots = (geom.num_kv_heads as u64).saturating_mul(page_size as u64);
            for kind in [KvKind::Key, KvKind::Value] {
                let component_len = scale_slots.saturating_mul(geom.width(kind) as u64);
                per_page = per_page.saturating_add(match quant_config.dtype(layer, kind) {
                    KvDType::Fp8E4M3FnUnit => component_len,
                    KvDType::BF16 | KvDType::F16 => {
                        component_len.saturating_mul(size_of::<half::f16>() as u64)
                    }
                    KvDType::F32 => component_len.saturating_mul(f32_bytes),
                    KvDType::Int8 | KvDType::Fp8E4M3Fn | KvDType::Fp8E5M2 => {
                        component_len.saturating_add(scale_slots.saturating_mul(f32_bytes))
                    }
                });
            }
        }
        per_page.saturating_mul(num_pages as u64)
    }

    /// Allocate a new page on the specified device.
    pub fn allocate(&mut self, device: Device) -> Option<PageId> {
        self.allocate_counted(device, None)
    }

    fn allocate_counted(
        &mut self,
        device: Device,
        checkpoint: Option<&PageAllocationCheckpoint>,
    ) -> Option<PageId> {
        let allocated = self.allocate_page(device, checkpoint);
        self.record_allocation(allocated);
        allocated
    }

    fn record_allocation(&mut self, allocated: Option<PageId>) {
        match allocated {
            Some(_) => self.stats.allocations += 1,
            None => self.stats.allocation_failures += 1,
        }
        self.publish_counters();
    }

    /// Attach a dedicated lock-free telemetry mirror to this pool. Traffic
    /// starts at attachment. Existing allocation statistics retain their history.
    ///
    /// Seeds the mirror from the pool's current state rather than leaving it at
    /// zero, because attaching to an already-warm pool would otherwise publish
    /// a zero that was never true and then drift correct only as pages moved.
    pub fn attach_telemetry(&mut self, telemetry: Arc<KvTelemetry>) {
        telemetry.set_geometry(self.hot_capacity, self.page_size);
        telemetry.publish_counters(&self.stats);
        let (in_use, shared) = self.live_page_counts();
        telemetry.set_live_gauges(in_use, shared);
        self.telemetry = TelemetryHandle(Some(Arc::clone(&telemetry)));
        telemetry.start_traffic(self.pool_bytes());
    }

    /// Count live and shared pages by walking the pool.
    ///
    /// `O(pages)`, so this is for seeding and for tests that assert the
    /// incrementally-maintained gauges have not drifted from the truth. The
    /// decode path uses the edge-triggered updates instead.
    pub fn live_page_counts(&self) -> (usize, usize) {
        let mut in_use = 0;
        let mut shared = 0;
        for page in self.pages.values() {
            if page.ref_count > 0 {
                in_use += 1;
            }
            if page.ref_count > 1 {
                shared += 1;
            }
        }
        (in_use, shared)
    }

    /// Mirror the cumulative counters, if telemetry is attached.
    ///
    /// Republishes the whole `PageStats` rather than incrementing individually,
    /// so a counter added later cannot be silently omitted from the published
    /// view. Costs a handful of relaxed stores.
    fn publish_counters(&self) {
        if let Some(telemetry) = &self.telemetry.0 {
            telemetry.publish_counters(&self.stats);
        }
    }

    /// Report a page's reference-count transition to the telemetry gauges.
    fn note_ref_count_change(&self, old: u32, new: u32) {
        if let Some(telemetry) = &self.telemetry.0 {
            telemetry.note_ref_count_change(old, new);
        }
    }

    /// Summarize what the pool is holding right now.
    pub fn usage(&self) -> PageUsage {
        let mut references: BTreeMap<u32, usize> = BTreeMap::new();
        let mut tiers: Vec<(Device, usize)> = Vec::new();
        let mut in_use = 0;
        let mut filled_slots = 0;
        for page in self.pages.values() {
            if page.ref_count == 0 {
                continue;
            }
            in_use += 1;
            filled_slots += page.filled;
            *references.entry(page.ref_count).or_default() += 1;
            let residency = page.residency();
            match tiers.iter_mut().find(|(device, _)| *device == residency) {
                Some((_, count)) => *count += 1,
                None => tiers.push((residency, 1)),
            }
        }
        let mut sequences = self
            .sequences
            .iter()
            .map(|(sequence, pages)| SequenceUsage {
                sequence: *sequence,
                pages: pages.len(),
                tokens: self.sequence_lengths.get(sequence).copied().unwrap_or(0),
                shared: pages
                    .iter()
                    .filter(|page| self.pages.get(page).is_some_and(|page| page.ref_count > 1))
                    .count(),
            })
            .collect::<Vec<_>>();
        sequences.sort_by_key(|usage| (std::cmp::Reverse(usage.pages), usage.sequence));
        PageUsage {
            page_size: self.page_size,
            capacity: self.hot_capacity,
            in_use,
            free: self.free_count(Device::Gpu(0)),
            filled_slots,
            slot_capacity: in_use * self.page_size,
            shared: references
                .iter()
                .filter(|(count, _)| **count > 1)
                .map(|(_, pages)| *pages)
                .sum(),
            references: references.into_iter().collect(),
            sequences,
            tiers,
        }
    }

    pub fn stats(&self) -> PageStats {
        self.stats
    }

    /// Record pages reclaimed by evicting a cached prefix.
    ///
    /// The prefix cache frees those pages through [`free`](Self::free), which
    /// cannot tell a reclaim from an ordinary release, so the owner reports it.
    pub fn note_prefix_eviction(&mut self, pages: u64) {
        self.stats.prefix_evictions += pages;
        self.publish_counters();
    }

    fn claim_free_page(
        &mut self,
        device: Device,
        initialize: impl FnOnce(&mut Page),
    ) -> Option<PageId> {
        let slots = self.free_pages.get_mut(&device)?;
        let &id = slots.last()?;
        let page = self.pages.get_mut(&id)?;
        slots.pop();
        page.ref_count = 1;
        page.allocation_generation = page.allocation_generation.saturating_add(1);
        initialize(page);
        self.clock += 1;
        page.last_access = self.clock;
        self.note_ref_count_change(0, 1);
        Some(id)
    }

    /// An idle slot is storage, not a residency credit. Before the pool
    /// grows beyond its original size a free slot always implies room.
    fn hot_tier_full_for(&self, device: Device) -> bool {
        matches!(device, Device::Gpu(_))
            && self.pages.len().saturating_sub(self.free_count(device)) >= self.hot_capacity
            && self.hot_used_count() >= self.hot_capacity
    }

    fn allocate_page(
        &mut self,
        device: Device,
        checkpoint: Option<&PageAllocationCheckpoint>,
    ) -> Option<PageId> {
        if self.free_count(device) > 0 {
            if self.hot_tier_full_for(device) {
                self.evict_lru_hot(None).ok()?;
            }
            return self.claim_free_page(device, Page::reset_storage);
        }
        if matches!(device, Device::Gpu(_)) {
            // COW holds its grant until the copy commits. Ordinary growth
            // can absorb immediately once migration succeeds.
            let growth = if checkpoint.is_none() {
                self.reserve_growth().ok()?
            } else {
                None
            };
            let hot = self.hot_used_count();
            if hot > self.hot_capacity {
                return None;
            }
            if hot == self.hot_capacity {
                self.evict_lru_hot(None).ok()?;
            }
            self.absorb_grant(growth).ok()?;
            return Some(self.grow_page(device));
        }
        None
    }

    /// Admit directly to the cold tier without displacing live hot pages.
    pub(crate) fn allocate_cold(&mut self) -> Result<PageId, KvError> {
        let id = if let Some(id) = self.claim_free_page(Device::Cpu, Page::reset_storage) {
            id
        } else {
            let growth = self.reserve_growth()?;
            self.absorb_grant(growth)?;
            self.grow_page(Device::Cpu)
        };
        self.record_allocation(Some(id));
        Ok(id)
    }

    fn grow_page(&mut self, device: Device) -> PageId {
        let page_id = self.next_page_id;
        self.next_page_id = self.next_page_id.saturating_add(1);
        let mut page = Page::new(
            page_id,
            device,
            self.page_size,
            &self.layer_configs,
            self.quant_config.as_ref(),
        );
        page.ref_count = 1;
        self.clock += 1;
        page.last_access = self.clock;
        if let Some(t) = &self.telemetry.0 {
            t.add_store(page.allocated_bytes());
        }
        self.pages.insert(page_id, page);
        self.note_ref_count_change(0, 1);
        page_id
    }

    /// Free a page (decrement ref_count; actually free when it hits 0).
    pub fn free(&mut self, page_id: PageId) {
        let mut transition = None;
        if let Some(page) = self.pages.get_mut(&page_id) {
            let previous = page.ref_count;
            if previous == 0 {
                return;
            }
            page.ref_count -= 1;
            transition = Some((previous, page.ref_count));
            if page.ref_count == 0 {
                page.reset_storage();
                let device = page.residency();
                self.free_pages.entry(device).or_default().push(page_id);
                self.stats.frees += 1;
            }
        }
        if let Some((previous, current)) = transition {
            self.note_ref_count_change(previous, current);
            self.publish_counters();
        }
    }

    /// Increment a page reference for CoW/prefix sharing.
    pub fn retain(&mut self, page_id: PageId) -> bool {
        let mut transition = None;
        if let Some(page) = self.pages.get_mut(&page_id) {
            let previous = page.ref_count;
            if previous == 0 || previous == u32::MAX {
                return false;
            }
            page.ref_count += 1;
            self.clock += 1;
            page.last_access = self.clock;
            transition = Some((previous, page.ref_count));
        }
        match transition {
            Some((previous, current)) => {
                self.note_ref_count_change(previous, current);
                true
            }
            None => false,
        }
    }

    /// Get the page list for a sequence.
    pub fn get_sequence(&self, seq: SequenceId) -> Option<&[PageId]> {
        self.sequences.get(&seq).map(|v| v.as_slice())
    }

    pub fn sequence_len(&self, seq: SequenceId) -> Option<usize> {
        self.sequence_lengths.get(&seq).copied()
    }

    pub fn sequence_start(&self, seq: SequenceId) -> Option<usize> {
        self.sequence_starts.get(&seq).copied()
    }

    pub fn set_sequence_len(&mut self, seq: SequenceId, len: usize) {
        if let Some(slot) = self.sequence_lengths.get_mut(&seq) {
            *slot = len;
        }
    }

    pub fn set_sequence_start(&mut self, seq: SequenceId, start: usize) {
        if let Some(slot) = self.sequence_starts.get_mut(&seq) {
            *slot = start;
        }
    }

    /// Number of pinned leading attention-sink tokens for `seq` (0 if none).
    pub fn sequence_sink_len(&self, seq: SequenceId) -> Option<usize> {
        self.sequence_sink_lens.get(&seq).copied()
    }

    pub fn set_sequence_sink_len(&mut self, seq: SequenceId, sink_len: usize) {
        if let Some(slot) = self.sequence_sink_lens.get_mut(&seq) {
            *slot = sink_len;
        }
    }

    /// Create a new sequence (empty).
    pub fn create_sequence(&mut self, seq: SequenceId) {
        self.sequences.insert(seq, Vec::new());
        self.sequence_lengths.insert(seq, 0);
        self.sequence_starts.insert(seq, 0);
        self.sequence_sink_lens.insert(seq, 0);
    }

    /// Append a page to a sequence.
    pub fn push_page(&mut self, seq: SequenceId, page_id: PageId) {
        if let Some(pages) = self.sequences.get_mut(&seq) {
            pages.push(page_id);
        }
    }

    /// Replace a sequence page at `logical_page_index`.
    pub fn replace_page(&mut self, seq: SequenceId, logical_page_index: usize, page_id: PageId) {
        if let Some(pages) = self.sequences.get_mut(&seq)
            && let Some(slot) = pages.get_mut(logical_page_index)
        {
            *slot = page_id;
        }
    }

    pub fn touch(&mut self, page_id: PageId) {
        if let Some(page) = self.pages.get_mut(&page_id) {
            self.clock += 1;
            page.last_access = self.clock;
        }
    }

    /// Promote a page to the hot tier, evicting the hot LRU page when needed.
    pub fn promote_to_hot(&mut self, page_id: PageId) -> Result<(), KvError> {
        let page = self.live_page(page_id)?;
        if matches!(page.residency(), Device::Gpu(_)) {
            self.touch(page_id);
            return Ok(());
        }
        if self.hot_capacity == 0 {
            return Err(KvError::OutOfMemory {
                needed: 1,
                available: 0,
            });
        }
        if self.hot_used_count() >= self.hot_capacity {
            // Hold both old stores until both replacements are ready.
            let victim = self.lru_hot(Some(page_id))?;
            self.migrate_residency_set([(victim, Device::Cpu), (page_id, Device::Gpu(0))])?;
            self.stats.hot_evictions += 1;
            self.publish_counters();
        } else {
            self.move_to_available_tier(page_id, Device::Gpu(0))?;
        }
        self.touch(page_id);
        Ok(())
    }

    fn lru_hot(&self, exclude: Option<PageId>) -> Result<PageId, KvError> {
        let Some((&victim_id, _)) = self
            .pages
            .iter()
            .filter(|(id, page)| {
                Some(**id) != exclude
                    && page.ref_count > 0
                    && matches!(page.residency(), Device::Gpu(_))
            })
            .min_by_key(|(_, page)| page.last_access)
        else {
            return Err(KvError::OutOfMemory {
                needed: 1,
                available: 0,
            });
        };
        Ok(victim_id)
    }

    /// Evict the least-recently-used hot page to the cold CPU tier.
    pub fn evict_lru_hot(&mut self, exclude: Option<PageId>) -> Result<PageId, KvError> {
        let victim_id = self.lru_hot(exclude)?;
        self.migrate_page(victim_id, Device::Cpu)?;
        self.stats.hot_evictions += 1;
        self.publish_counters();
        Ok(victim_id)
    }

    /// Demote every hot page owned exclusively by `seq` to the cold CPU tier.
    ///
    /// Unlike [`evict_lru_hot`](Self::evict_lru_hot), which frees the single
    /// globally-least-recently-used page, this is *sequence-scoped*: it targets
    /// exactly one sequence's hot residency, which is what a scheduler
    /// preemption asks for ("evict sequence S"). Pages shared with another live
    /// sequence or a retained prefix (`ref_count > 1`) are left resident so a
    /// preemption never steals KV still needed by a running peer.
    ///
    /// All replacement stores are prepared before moving any page.
    pub fn evict_sequence_to_cold(&mut self, seq: SequenceId) -> Result<usize, KvError> {
        let Some(page_ids) = self.sequences.get(&seq).cloned() else {
            return Ok(0);
        };
        let mut moves = Vec::new();
        for id in page_ids {
            let page = self.pages.get(&id).ok_or(KvError::PageNotFound(id))?;
            if page.ref_count <= 1 && matches!(page.residency(), Device::Gpu(_)) {
                moves.push((id, Device::Cpu));
            }
        }
        let demoted = moves.len();
        self.migrate_residency_set(moves)?;
        self.stats.hot_evictions += demoted as u64;
        self.publish_counters();
        Ok(demoted)
    }

    /// Restore all retained pages together, or leave the prior residency intact.
    pub(crate) fn restore_sequence_to_hot(&mut self, seq: SequenceId) -> Result<usize, KvError> {
        let retained = self
            .sequences
            .get(&seq)
            .ok_or(KvError::SequenceNotFound(seq))?
            .clone();
        self.restore_pages_to_hot(retained)
    }

    /// Protect the whole requested set, including pages that were already hot.
    pub(crate) fn restore_pages_to_hot(&mut self, retained: Vec<PageId>) -> Result<usize, KvError> {
        if let [id] = retained.as_slice() {
            let page = self.live_page(*id)?;
            let cold = !matches!(page.residency(), Device::Gpu(_));
            self.promote_to_hot(*id)?;
            return Ok(usize::from(cold));
        }
        self.restore_pages_to_hot_by(&retained, |_| Some(0))?
            .ok_or(KvError::OutOfMemory {
                needed: retained.len(),
                available: self.hot_capacity,
            })
    }

    /// Higher ranks are displaced first, then LRU. None protects a page.
    /// Only consult the policy if the requested set requires eviction.
    /// A placement refusal returns Ok(None). Store errors propagate even
    /// when the backend itself reports OutOfMemory.
    pub(crate) fn restore_pages_to_hot_by(
        &mut self,
        retained: &[PageId],
        mut rank: impl FnMut(PageId) -> Option<u8>,
    ) -> Result<Option<usize>, KvError> {
        if retained.len() <= self.hot_capacity
            && retained.iter().all(|id| {
                self.live_page(*id)
                    .is_ok_and(|page| matches!(page.residency(), Device::Gpu(_)))
            })
        {
            for &id in retained {
                self.touch(id);
            }
            return Ok(Some(0));
        }
        // Preserve logical access order for the LRU clock. Physical page IDs
        // can run backwards or be reused by the allocator.
        let mut protected = std::collections::HashSet::with_capacity(retained.len());
        let mut promotions = Vec::new();
        for &id in retained {
            if !protected.insert(id) {
                continue;
            }
            let page = self.live_page(id)?;
            if !matches!(page.residency(), Device::Gpu(_)) {
                promotions.push((id, Device::Gpu(0)));
            }
        }
        if protected.len() > self.hot_capacity {
            return Ok(None);
        }
        let count = promotions.len();
        let evictions = self
            .hot_used_count()
            .saturating_add(count)
            .saturating_sub(self.hot_capacity);
        let mut victims: Vec<_> = if evictions == 0 {
            Vec::new()
        } else {
            self.pages
                .iter()
                .filter_map(|(&id, page)| {
                    if page.ref_count == 0
                        || !matches!(page.residency(), Device::Gpu(_))
                        || protected.contains(&id)
                    {
                        return None;
                    }
                    Some((std::cmp::Reverse(rank(id)?), page.last_access, id))
                })
                .collect()
        };
        victims.sort_unstable();
        if victims.len() < evictions {
            return Ok(None);
        }
        self.migrate_residency_set(
            victims
                .into_iter()
                .take(evictions)
                .map(|(_, _, id)| (id, Device::Cpu))
                .chain(promotions),
        )?;
        for &id in retained {
            self.touch(id);
        }
        self.stats.hot_evictions += evictions as u64;
        self.publish_counters();
        Ok(Some(count))
    }

    /// Number of pages backing `seq` currently resident on the hot tier.
    pub fn sequence_hot_pages(&self, seq: SequenceId) -> usize {
        self.sequences.get(&seq).map_or(0, |page_ids| {
            page_ids
                .iter()
                .filter(|page_id| {
                    self.pages
                        .get(page_id)
                        .is_some_and(|page| matches!(page.residency(), Device::Gpu(_)))
                })
                .count()
        })
    }

    /// Per-layer KV geometry for `layer`, or `None` when out of range or when
    /// no tensor storage is configured.
    pub fn layer_config(&self, layer: usize) -> Option<LayerTensorConfig> {
        self.layer_configs.get(layer).copied()
    }

    /// Remove a sequence and return its pages.
    pub fn remove_sequence(&mut self, seq: SequenceId) -> Vec<PageId> {
        self.sequence_lengths.remove(&seq);
        self.sequence_starts.remove(&seq);
        self.sequence_sink_lens.remove(&seq);
        self.sequences.remove(&seq).unwrap_or_default()
    }

    /// Number of free pages on a device.
    pub fn free_count(&self, device: Device) -> usize {
        self.free_pages.get(&device).map_or(0, |v| v.len())
    }

    /// Number of referenced pages resident in the hot tier.
    pub fn hot_used_count(&self) -> usize {
        self.pages
            .values()
            .filter(|page| page.ref_count > 0 && matches!(page.residency(), Device::Gpu(_)))
            .count()
    }

    /// Configured hot-tier live page capacity.
    pub fn hot_capacity(&self) -> usize {
        self.hot_capacity
    }

    /// Total number of pages.
    pub fn total_pages(&self) -> usize {
        self.pages.len()
    }
}

#[cfg(test)]
mod migration_tests {
    use super::*;

    #[derive(Debug, Default)]
    struct FailSecondMigration(std::sync::atomic::AtomicUsize);

    impl KvPageStoreFactory for FailSecondMigration {
        fn allocation_bytes(&self, residency: Device, layout: PageStoreLayout) -> u64 {
            HostPageStoreFactory.allocation_bytes(residency, layout)
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            if self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                return Err(KvError::PageStoreAllocationFailed(
                    "second page refused".into(),
                ));
            }
            HostPageStoreFactory.create(residency, layout)
        }
    }

    #[test]
    fn observing_a_warm_pool_scopes_traffic_to_one_attachment() {
        let (mut table, page) = mixed_table();
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let bytes = table.pool_bytes();
        table.migrate_page(page, Device::Cpu).unwrap();
        let observed = meter.page_traffic();
        assert_eq!(observed.migration_pages, 1);
        assert_eq!(observed.peak_store_bytes, bytes * 2);
        table.clone().migrate_page(page, Device::Gpu(0)).unwrap();
        assert_eq!(meter.page_traffic(), observed);
        table.attach_telemetry(meter.clone());
        table.migrate_page(page, Device::Cpu).unwrap();
        assert_eq!(
            meter.page_traffic(),
            crate::KvPageTraffic {
                store_bytes: bytes,
                peak_store_bytes: bytes,
                ..Default::default()
            }
        );
        drop(table);
        assert_eq!(meter.page_traffic().store_bytes, 0);
        assert_eq!(meter.page_traffic().peak_store_bytes, bytes);
    }

    #[test]
    fn promotion_failure_preserves_the_live_victim_and_retry_order() {
        use crate::{KvCacheOps, PagedKvCache};
        for singleton in [true, false] {
            let mut cache = PagedKvCache::new_with_tensor_config(
                PageTensorConfig {
                    num_layers: 1,
                    num_kv_heads: 1,
                    head_dim: 2,
                    page_size: 1,
                    dtype: KvDType::F32,
                },
                2,
            );
            let wanted = cache.create_sequence();
            let peer = cache.create_sequence();
            for seq in [wanted, wanted, peer, peer] {
                let key = [cache.len(seq).unwrap() as f32, seq as f32];
                cache
                    .append_token_kv(
                        seq,
                        &[crate::LayerKv {
                            key: &key,
                            value: &[1., 2.],
                        }],
                    )
                    .unwrap();
            }
            let expected = cache.materialize_sequence(wanted).unwrap();
            let peer_state = cache.materialize_sequence(peer).unwrap();
            let page = cache.page_table.get_sequence(wanted).unwrap()[0];
            let victim = cache.page_table.get_sequence(peer).unwrap()[0];
            let table = &mut cache.page_table;
            let old_clock = table.clock;
            let evictions = table.stats.hot_evictions;
            table.set_migration_factory(Arc::new(FailSecondMigration::default()));
            let promote = |cache: &mut PagedKvCache| {
                if singleton {
                    cache.page_table.promote_to_hot(page)
                } else {
                    cache.prefetch(wanted, 0, 2).map(|_| ())
                }
            };
            let err = promote(&mut cache).unwrap_err();
            assert!(err.to_string().contains("second page refused"));
            assert_eq!(cache.sequence_hot_pages(peer), 2);
            assert_eq!(cache.sequence_hot_pages(wanted), 0);
            assert_eq!(cache.page_table.clock, old_clock);
            assert_eq!(cache.page_table.stats.hot_evictions, evictions);
            cache
                .page_table
                .set_migration_factory(Arc::new(HostPageStoreFactory));
            promote(&mut cache).unwrap();
            let moved = if singleton { 1 } else { 2 };
            assert_eq!(cache.sequence_hot_pages(wanted), moved);
            assert_eq!(cache.sequence_hot_pages(peer), 2 - moved);
            assert_eq!(cache.page_table.pages[&victim].residency(), Device::Cpu);
            assert_eq!(cache.materialize_sequence(wanted).unwrap(), expected);
            assert_eq!(cache.materialize_sequence(peer).unwrap(), peer_state);
        }
    }

    #[test]
    fn later_page_refusal_keeps_the_sequence_in_its_source_tier() {
        let (mut table, first) = mixed_table();
        table.hot_capacity = 2;
        let second = table.allocate(Device::Gpu(0)).unwrap();
        table.create_sequence(1);
        for id in [first, second] {
            table.pages.get_mut(&id).unwrap().ref_count = 1;
            table.push_page(1, id);
        }
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let bytes = table.pool_bytes() / 2;
        let before = [first, second].map(|id| snapshot(&table.pages[&id]));

        table.set_migration_factory(Arc::new(FailSecondMigration::default()));
        let error = table.evict_sequence_to_cold(1).unwrap_err();
        assert!(error.to_string().contains("second page refused"));
        assert_eq!(table.sequence_hot_pages(1), 2);
        assert_eq!(table.stats.hot_evictions, 0);
        let traffic = meter.page_traffic();
        assert_eq!(traffic.migration_pages, 1);
        assert_eq!(traffic.migration_bytes, bytes);
        assert_eq!(traffic.store_bytes, 2 * bytes);
        assert_eq!(traffic.peak_store_bytes, 3 * bytes);

        table.set_migration_factory(Arc::new(HostPageStoreFactory));
        assert_eq!(table.evict_sequence_to_cold(1).unwrap(), 2);
        table.set_migration_factory(Arc::new(FailSecondMigration::default()));
        assert!(
            table
                .restore_sequence_to_hot(1)
                .unwrap_err()
                .to_string()
                .contains("second page refused")
        );
        assert_eq!(table.sequence_hot_pages(1), 0);

        table.set_migration_factory(Arc::new(HostPageStoreFactory));
        assert_eq!(table.restore_sequence_to_hot(1).unwrap(), 2);
        assert_eq!(table.get_sequence(1).unwrap(), [first, second]);
        let traffic = meter.page_traffic();
        assert_eq!(traffic.migration_pages, 6);
        assert_eq!(traffic.migration_bytes, 6 * bytes);
        assert_eq!(traffic.store_bytes, 2 * bytes);
        assert_eq!(traffic.peak_store_bytes, 4 * bytes);
        assert_eq!(
            [first, second].map(|id| snapshot(&table.pages[&id])),
            before
        );
    }

    #[derive(Debug)]
    struct AllocationFailureFactory;

    impl KvPageStoreFactory for AllocationFailureFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            layout.host_allocated_bytes()
        }

        fn create(
            &self,
            _residency: Device,
            _layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            Err(KvError::PageStoreAllocationFailed("injected".into()))
        }
    }

    #[derive(Debug)]
    struct CopyFailureFactory;

    impl KvPageStoreFactory for CopyFailureFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            layout.host_allocated_bytes()
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            Ok(Box::new(CopyFailureStore {
                inner: HostPageStore::new(residency, layout),
                atomic: false,
            }))
        }
    }

    #[derive(Debug, Clone)]
    struct CopyFailureStore {
        inner: HostPageStore,
        atomic: bool,
    }

    impl KvPageStore for CopyFailureStore {
        fn residency(&self) -> Device {
            self.inner.residency()
        }

        fn allocated_bytes(&self) -> u64 {
            self.inner.allocated_bytes()
        }

        fn reset_storage(&mut self) {
            self.inner.reset_storage();
        }

        fn host_view(&self) -> Option<HostPageStoreView<'_>> {
            self.inner.host_view()
        }

        fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>> {
            self.inner.host_view_mut()
        }

        fn device_span(&self) -> Option<DevicePageSpan> {
            None
        }

        fn copy_to(&self, target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError> {
            let mut receipt = self.inner.copy_to(target)?;
            receipt.scale_len = receipt.scale_len.saturating_sub(1);
            Ok(receipt)
        }

        fn copy_from_host(
            &mut self,
            source: HostPageStoreView<'_>,
        ) -> Result<PageStoreLayout, KvError> {
            let receipt = self.inner.copy_from_host(source)?;
            if self.atomic {
                return Ok(receipt);
            }
            Err(KvError::PageStoreCopyUnsupported {
                from: Device::Cpu,
                to: self.residency(),
            })
        }

        fn supports_atomic_copy(&self) -> bool {
            self.atomic
        }

        fn clone_store(&self) -> Box<dyn KvPageStore> {
            Box::new(self.clone())
        }
    }

    #[derive(Debug, Default)]
    struct DeviceOnlyFactory {
        receipt: Option<PageStoreLayout>,
    }

    impl KvPageStoreFactory for DeviceOnlyFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            // Deliberate padding distinguishes store size from payload copied.
            layout.host_allocated_bytes() + 64
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            Ok(Box::new(DeviceOnlyStore {
                residency,
                receipt: self.receipt,
                bytes: vec![0; self.allocation_bytes(residency, layout) as usize],
            }))
        }
    }

    #[derive(Debug, Clone)]
    struct DeviceOnlyStore {
        residency: Device,
        receipt: Option<PageStoreLayout>,
        bytes: Vec<u8>,
    }

    impl KvPageStore for DeviceOnlyStore {
        fn residency(&self) -> Device {
            self.residency
        }

        fn allocated_bytes(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn reset_storage(&mut self) {
            self.bytes.fill(0);
        }

        fn host_view(&self) -> Option<HostPageStoreView<'_>> {
            None
        }

        fn host_view_mut(&mut self) -> Option<HostPageStoreViewMut<'_>> {
            None
        }

        fn device_span(&self) -> Option<DevicePageSpan> {
            None
        }

        fn copy_to(&self, _target: &mut dyn KvPageStore) -> Result<PageStoreLayout, KvError> {
            Err(KvError::PageStoreCopyUnsupported {
                from: self.residency,
                to: Device::Cpu,
            })
        }

        fn copy_from_host(
            &mut self,
            source: HostPageStoreView<'_>,
        ) -> Result<PageStoreLayout, KvError> {
            let mut offset = 0;
            for value in source.data.iter().chain(source.quant_scales) {
                let bytes = value.to_ne_bytes();
                self.bytes[offset..offset + bytes.len()].copy_from_slice(&bytes);
                offset += bytes.len();
            }
            for value in source.f16_data {
                let bytes = value.to_ne_bytes();
                self.bytes[offset..offset + bytes.len()].copy_from_slice(&bytes);
                offset += bytes.len();
            }
            for value in source.quantized_data {
                self.bytes[offset] = value.to_ne_bytes()[0];
                offset += 1;
            }
            for value in source.fp8_data {
                self.bytes[offset] = *value;
                offset += 1;
            }
            Ok(self.receipt.unwrap_or_else(|| source.layout()))
        }

        fn clone_store(&self) -> Box<dyn KvPageStore> {
            Box::new(self.clone())
        }
    }

    fn mixed_table() -> (PageTable, PageId) {
        mixed_pool(1)
    }

    fn mixed_pool(pages: usize) -> (PageTable, PageId) {
        let quant = KvQuantConfig {
            bounds: [None; 2],
            layers: vec![
                LayerKvDType {
                    key: KvDType::F32,
                    value: KvDType::Int8,
                },
                LayerKvDType {
                    key: KvDType::Fp8E4M3Fn,
                    value: KvDType::Fp8E5M2,
                },
            ],
        };
        let mut table = PageTable::new_with_layer_quant_config(
            2,
            pages,
            vec![LayerTensorConfig::new(1, 2), LayerTensorConfig::new(1, 2)],
            quant,
        )
        .unwrap();
        let page_id = table.allocate(Device::Gpu(0)).unwrap();
        let page = table.pages.get_mut(&page_id).unwrap();
        page.write_head_token(2, 0, 0, 0, &[1.25, -2.5]).unwrap();
        page.write_head_token(2, 1, 0, 0, &[3.0, -6.0]).unwrap();
        page.write_head_token(2, 2, 0, 0, &[0.75, -1.5]).unwrap();
        page.write_head_token(2, 3, 0, 0, &[9.5, -4.25]).unwrap();
        page.filled = 1;
        page.ref_count = 3;
        page.last_access = 77;
        (table, page_id)
    }

    fn snapshot(page: &Page) -> (Vec<f32>, Vec<i8>, Vec<u8>, Vec<f32>) {
        let view = page.host_view().unwrap();
        (
            view.data.to_vec(),
            view.quantized_data.to_vec(),
            view.fp8_data.to_vec(),
            view.quant_scales.to_vec(),
        )
    }

    fn restored_with_idle_slot() -> (PageTable, PageId, PageId) {
        let (mut table, source) = mixed_table();
        let idle = table.allocate(Device::Gpu(0)).unwrap();
        table.free(idle);
        table.promote_to_hot(source).unwrap();
        assert_eq!(table.hot_used_count(), 1);
        assert_eq!(table.free_count(Device::Gpu(0)), 1);
        (table, source, idle)
    }

    #[test]
    fn restore_then_reuse_respects_hot_capacity_and_retries_in_place() {
        let gpu = Device::Gpu(0);
        for cow in [false, true] {
            let (mut table, source, idle) = restored_with_idle_slot();
            let expected = snapshot(&table.pages[&source]);
            let empty = snapshot(&table.pages[&idle]);
            let generation = table.pages[&idle].allocation_generation();
            let evictions = table.stats.hot_evictions;
            let allocate = |table: &mut PageTable| {
                if cow {
                    table.copy_for_write(source, gpu).ok()
                } else {
                    table.allocate(gpu)
                }
            };
            table.set_migration_factory(Arc::new(AllocationFailureFactory));
            assert_eq!(allocate(&mut table), None);
            assert_eq!(table.stats.hot_evictions, evictions);
            assert_eq!(table.pages[&source].residency(), gpu);
            assert_eq!(table.pages[&idle].allocation_generation(), generation);
            assert_eq!(table.pages[&idle].filled, 0);
            assert_eq!(snapshot(&table.pages[&idle]), empty);
            table.set_migration_factory(Arc::new(HostPageStoreFactory));
            assert_eq!(allocate(&mut table), Some(idle));
            assert_eq!(table.hot_used_count(), table.hot_capacity());
            assert_eq!(table.stats.hot_evictions, evictions + 1);
            assert_eq!(table.pages[&source].residency(), Device::Cpu);
            assert_eq!(snapshot(&table.pages[&source]), expected);
            assert_eq!(
                snapshot(&table.pages[&idle]),
                if cow { expected } else { empty }
            );
        }
    }

    #[test]
    fn failed_partial_copy_into_idle_slot_keeps_restored_source() {
        let gpu = Device::Gpu(0);
        let (mut table, source, idle) = restored_with_idle_slot();
        let original = snapshot(&table.pages[&source]);
        let slot = table.pages.get_mut(&idle).unwrap();
        slot.store = CopyFailureFactory.create(gpu, slot.store_layout).unwrap();
        let clean = snapshot(slot);
        let generation = slot.allocation_generation();
        let stats = table.stats();
        let counts = table.live_page_counts();
        assert!(matches!(
            table.copy_for_write(source, gpu),
            Err(KvError::PageStoreCopyUnsupported { .. })
        ));
        assert_eq!(table.stats(), stats);
        assert_eq!(table.live_page_counts(), counts);
        assert_eq!(table.pages[&source].residency(), gpu);
        assert_eq!(snapshot(&table.pages[&source]), original);
        assert_eq!(table.pages[&idle].allocation_generation(), generation);
        assert_eq!(snapshot(&table.pages[&idle]), clean);
        assert_eq!(table.free_pages[&gpu], [idle]);
    }

    #[test]
    fn idle_pages_cannot_be_resurrected_or_enqueued_twice() {
        let gpu = Device::Gpu(0);
        let (mut table, source, idle) = restored_with_idle_slot();
        table.free(idle);
        assert_eq!(table.free_count(gpu), 1);
        assert!(!table.retain(idle));
        assert!(table.migrate_page(idle, Device::Cpu).is_err());
        assert!(table.promote_to_hot(idle).is_err());
        assert!(table.copy_for_write(idle, gpu).is_err());
        assert_eq!(table.allocate(gpu), Some(idle));
        assert!(table.migrate_page(source, gpu).is_err());
        assert_eq!(table.hot_used_count(), 1);
        assert_ne!(table.allocate(gpu), Some(idle));
    }

    #[test]
    fn partial_target_failure_restores_the_same_free_slot_and_order() {
        let (mut table, source) = mixed_pool(4);
        let device = Device::Gpu(0);
        let slots = table.free_pages[&device].clone();
        let target = *slots.last().unwrap();
        let page = table.pages.get_mut(&target).unwrap();
        let generation = page.allocation_generation();
        page.store = CopyFailureFactory
            .create(device, page.store_layout)
            .unwrap();
        let clean = snapshot(page);
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        for attempt in 1..=2 {
            assert!(matches!(
                table.copy_for_write(source, device),
                Err(KvError::PageStoreCopyUnsupported { .. })
            ));
            assert_eq!(table.free_pages[&device], slots);
            assert_eq!(table.pages[&target].allocation_generation(), generation);
            assert_eq!(snapshot(&table.pages[&target]), clean);
            assert_eq!(meter.page_traffic().snapshot_pages, attempt);
            assert_eq!(meter.page_traffic().cow_pages, 0);
        }
        assert_eq!(table.allocate(device), Some(target));
    }

    #[test]
    fn incomplete_copy_cannot_replace_a_live_page_or_publish_a_branch() {
        for (migration, atomic) in [(true, false), (false, false), (false, true)] {
            let (mut table, id) = mixed_pool(2);
            let gpu = Device::Gpu(0);
            let original = snapshot(&table.pages[&id]);
            let layout = table.pages[&id].store_layout;
            let mut source = HostPageStore::new(gpu, layout);
            source
                .copy_from_host(table.pages[&id].host_view().unwrap())
                .unwrap();
            let good = std::mem::replace(
                &mut table.pages.get_mut(&id).unwrap().store,
                Box::new(CopyFailureStore {
                    inner: source,
                    atomic,
                }),
            );
            let idle = table.free_pages[&gpu][0];
            let clean = snapshot(&table.pages[&idle]);
            let generation = table.pages[&idle].allocation_generation();
            let meter = Arc::new(KvTelemetry::default());
            table.attach_telemetry(meter.clone());
            let copy = |table: &mut PageTable| {
                if migration {
                    table.migrate_page(id, Device::Cpu).map(|_| id)
                } else {
                    table.copy_for_write(id, gpu)
                }
            };
            let err = copy(&mut table).unwrap_err();
            assert!(err.to_string().contains("scale_len"), "{err}");
            assert_eq!(table.pages[&id].residency(), gpu);
            assert_eq!(snapshot(&table.pages[&id]), original);
            assert_eq!(table.free_pages[&gpu], [idle]);
            assert_eq!(snapshot(&table.pages[&idle]), clean);
            assert_eq!(table.pages[&idle].allocation_generation(), generation);
            assert_eq!(meter.page_traffic().migration_pages, 0);
            assert_eq!(meter.page_traffic().cow_pages, 0);
            assert_eq!(
                meter.page_traffic().snapshot_pages,
                u64::from(!migration && !atomic)
            );
            table.pages.get_mut(&id).unwrap().store = good;
            let result = copy(&mut table).unwrap();
            assert_eq!(snapshot(&table.pages[&result]), original);
        }
    }

    #[test]
    fn opaque_upload_rejects_wrong_components_even_with_equal_bytes() {
        let (mut table, id) = mixed_table();
        let layout = table.pages[&id].store_layout;
        let original = snapshot(&table.pages[&id]);
        let mut wrong = layout;
        wrong.fp8_len += wrong.int8_len;
        wrong.int8_len = 0;
        assert_ne!(layout, wrong);
        assert_eq!(layout.host_allocated_bytes(), wrong.host_allocated_bytes());
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        table.set_migration_factory(Arc::new(DeviceOnlyFactory {
            receipt: Some(wrong),
        }));
        let err = table
            .migrate_page(id, Device::Gpu(1))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("int8_len") && err.contains("fp8_len") && err.contains("padding"),
            "{err}"
        );
        assert_eq!(table.pages[&id].residency(), Device::Gpu(0));
        assert_eq!(snapshot(&table.pages[&id]), original);
        assert_eq!(meter.page_traffic().migration_bytes, 0);
        assert_eq!(
            meter.page_traffic().store_bytes,
            layout.host_allocated_bytes()
        );
        table.set_migration_factory(Arc::new(DeviceOnlyFactory::default()));
        let moved = table.migrate_page(id, Device::Gpu(1)).unwrap();
        assert_eq!(moved.bytes_copied, layout.host_allocated_bytes());
        assert_eq!(meter.page_traffic().store_bytes, moved.bytes_copied + 64);
        assert!(table.pages[&id].host_view().is_none());
    }

    #[test]
    fn split_bytes_follow_the_live_allocation_across_tiers_and_clear_on_reuse() {
        let (mut table, root) = mixed_pool(2);
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let child = table.copy_for_write(root, Device::Gpu(0)).unwrap();
        let bytes = meter.page_traffic().cow_bytes;
        assert!(bytes > 0);
        assert_eq!(table.pages[&root].cow_bytes(), 0);
        assert_eq!(table.pages[&child].cow_bytes(), bytes);
        table.migrate_page(child, Device::Cpu).unwrap();
        assert_eq!(table.pages[&child].cow_bytes(), bytes);
        table.free(child);
        assert_eq!(table.allocate(Device::Cpu), Some(child));
        assert_eq!(table.pages[&child].cow_bytes(), 0);
        assert_eq!(meter.page_traffic().cow_bytes, bytes);
    }

    #[test]
    fn atomic_split_rejects_the_last_component_before_writing_and_retries() {
        let (mut table, source) = mixed_pool(4);
        let device = Device::Gpu(0);
        let slots = table.free_pages[&device].clone();
        let target = *slots.last().unwrap();
        let old_generation = table.pages[&target].allocation_generation();
        let old_clock = table.clock;
        let old_stats = table.stats();
        let original = snapshot(&table.pages[&source]);
        // The final scale array disagrees, while all earlier slice lengths
        // match. A streaming validate-and-copy would already dirty the slot.
        let layout = table.pages[&target].store_layout;
        let mut short = layout;
        short.scale_len -= 1;
        table.pages.get_mut(&target).unwrap().store =
            HostPageStoreFactory.create(device, short).unwrap();
        let clean = snapshot(&table.pages[&target]);
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let before = meter.page_traffic();
        assert!(matches!(
            table.copy_for_write(source, device),
            Err(KvError::PageStoreLayoutMismatch { .. })
        ));
        assert_eq!(meter.page_traffic(), before);
        assert_eq!(snapshot(&table.pages[&target]), clean);
        assert_eq!(snapshot(&table.pages[&source]), original);
        assert_eq!(table.free_pages[&device], slots);
        assert_eq!(table.pages[&target].allocation_generation(), old_generation);
        assert_eq!(table.pages[&target].cow_bytes(), 0);
        assert_eq!(table.clock, old_clock);
        assert_eq!(table.stats(), old_stats);

        table.pages.get_mut(&target).unwrap().store =
            HostPageStoreFactory.create(device, layout).unwrap();
        table.attach_telemetry(meter.clone());
        assert_eq!(table.copy_for_write(source, device).unwrap(), target);
        assert_eq!(snapshot(&table.pages[&target]), original);
        assert_ne!(table.pages[&target].allocation_generation(), old_generation);
        assert_eq!(table.pages[&target].filled, 1);
        assert_eq!(table.free_pages[&device], slots[..slots.len() - 1]);
        assert_eq!(meter.page_traffic().snapshot_pages, 0);
        assert_eq!(
            meter.page_traffic().cow_bytes,
            layout.host_allocated_bytes()
        );
    }

    #[test]
    fn half_page_migration_keeps_bits_and_resets_the_entire_payload() {
        let mut table = PageTable::new_with_layer_configs(
            2,
            1,
            KvDType::F16,
            vec![LayerTensorConfig::new(1, 2)],
        );
        let id = table.allocate(Device::Gpu(0)).unwrap();
        table
            .pages
            .get_mut(&id)
            .unwrap()
            .write_head_token(2, 1, 0, 1, &[0.125, -2.5])
            .unwrap();
        let before = table.pages[&id].host_view().unwrap().f16_data.to_vec();
        assert_eq!(before[7].to_f32(), -2.5);
        let moved = table.migrate_page(id, Device::Cpu).unwrap();
        assert_eq!(moved.bytes_copied, 16);
        let page = table.pages.get_mut(&id).unwrap();
        assert_eq!(page.host_view().unwrap().f16_data, before);
        page.reset_storage();
        assert!(
            page.host_view()
                .unwrap()
                .f16_data
                .iter()
                .all(|v| v.to_bits() == 0)
        );
    }

    #[test]
    fn migration_copies_every_component_and_preserves_logical_metadata() {
        let (mut table, page_id) = mixed_table();
        let before = snapshot(&table.pages[&page_id]);
        assert!(before.0.iter().any(|value| *value != 0.0));
        assert!(before.1.iter().any(|value| *value != 0));
        assert!(before.2.iter().any(|value| *value != 0));
        assert!(before.3.iter().any(|value| *value != 1.0));

        let demoted = table.migrate_page(page_id, Device::Cpu).unwrap();
        assert_eq!(
            demoted.bytes_copied,
            table.pages[&page_id].allocated_bytes()
        );
        assert_eq!(snapshot(&table.pages[&page_id]), before);
        let page = &table.pages[&page_id];
        assert_eq!(page.id, page_id);
        assert_eq!(page.ref_count, 3);
        assert_eq!(page.filled, 1);
        assert_eq!(page.last_access, 77);

        table.migrate_page(page_id, Device::Gpu(0)).unwrap();
        assert_eq!(snapshot(&table.pages[&page_id]), before);
    }

    #[test]
    fn migration_failures_leave_source_unchanged_and_retry_succeeds() {
        let (mut table, page_id) = mixed_table();
        let before = snapshot(&table.pages[&page_id]);

        table.set_migration_factory(Arc::new(AllocationFailureFactory));
        assert!(table.migrate_page(page_id, Device::Cpu).is_err());
        assert_eq!(table.pages[&page_id].residency(), Device::Gpu(0));
        assert_eq!(snapshot(&table.pages[&page_id]), before);

        table.set_migration_factory(Arc::new(CopyFailureFactory));
        assert!(table.migrate_page(page_id, Device::Cpu).is_err());
        assert_eq!(table.pages[&page_id].residency(), Device::Gpu(0));
        assert_eq!(snapshot(&table.pages[&page_id]), before);

        table.set_migration_factory(Arc::new(HostPageStoreFactory));
        table.migrate_page(page_id, Device::Cpu).unwrap();
        assert_eq!(snapshot(&table.pages[&page_id]), before);
    }

    #[test]
    fn unsupported_migration_names_state_types_backend_and_keeps_source() {
        let (mut table, page_id) = mixed_table();
        let before = snapshot(&table.pages[&page_id]);

        let error = table.migrate_page(page_id, Device::Disk).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&format!("page {page_id}")));
        assert!(message.contains("f32,int8,fp8-e4m3fn,fp8-e5m2"));
        assert!(message.contains("host-page-store"));
        assert!(message.contains("Disk"));
        assert_eq!(table.pages[&page_id].residency(), Device::Gpu(0));
        assert_eq!(snapshot(&table.pages[&page_id]), before);
        assert_eq!(table.pages[&page_id].filled, 1);
    }

    #[test]
    fn device_only_store_has_no_implicit_host_view_or_materialization() {
        let (mut table, page_id) = mixed_table();
        let meter = Arc::new(KvTelemetry::default());
        table.attach_telemetry(meter.clone());
        let bytes = table.pool_bytes();
        table.set_migration_factory(Arc::new(DeviceOnlyFactory::default()));
        table.migrate_page(page_id, Device::Gpu(1)).unwrap();
        let moved = meter.page_traffic();
        assert_eq!(moved.migration_bytes, bytes);
        assert_eq!(moved.store_bytes, bytes + 64);
        assert_eq!(moved.peak_store_bytes, 2 * bytes + 64);
        let page = &table.pages[&page_id];
        assert_eq!(page.residency(), Device::Gpu(1));
        assert!(page.host_view().is_none());
        assert!(matches!(
            page.value_at_slot(2, 0, 0, 0, 0),
            Err(KvError::PageNotHostAddressable(id)) if id == page_id
        ));
        assert!(table.migrate_page(page_id, Device::Cpu).is_err());
        let failed = meter.page_traffic();
        assert_eq!(failed.peak_store_bytes, 2 * (bytes + 64));
        assert_eq!(failed.store_bytes, table.pool_bytes());
        assert_eq!(failed.migration_bytes, bytes);
        assert_eq!(failed.migration_pages, 1);
    }
}

#[cfg(test)]
mod page_stats_tests {
    use super::*;

    #[test]
    fn allocations_and_frees_are_counted() {
        let mut table = PageTable::new(16, 4);

        let first = table
            .allocate(Device::Gpu(0))
            .expect("a free pool allocates");
        let second = table
            .allocate(Device::Gpu(0))
            .expect("a free pool allocates");
        table.free(first);

        let stats = table.stats();
        assert_eq!(stats.allocations, 2);
        assert_eq!(stats.frees, 1);
        assert_eq!(stats.allocation_failures, 0);
        assert_eq!(stats.hot_evictions, 0);
        table.free(second);
        assert_eq!(table.stats().frees, 2);
    }

    #[test]
    fn a_full_hot_pool_evicts_rather_than_failing() {
        let mut table = PageTable::new(16, 2);

        // Fill the hot pool, then ask for one more: the table demotes the
        // least-recently-used page instead of returning nothing.
        let _first = table.allocate(Device::Gpu(0)).expect("first page");
        let _second = table.allocate(Device::Gpu(0)).expect("second page");
        let third = table.allocate(Device::Gpu(0));

        let stats = table.stats();
        assert!(
            stats.hot_evictions > 0,
            "pressure must be recorded, not silently absorbed: {stats:?}"
        );
        assert!(third.is_some(), "the eviction should have made room");
        assert_eq!(stats.allocations, 3);
    }

    #[test]
    fn an_exhausted_pool_records_the_failure() {
        let mut table = PageTable::new(16, 1);
        let only = table.allocate(Device::Gpu(0)).expect("the single page");

        // Every page is pinned by the one live reference and cannot be demoted
        // twice, so eventually an allocation genuinely fails.
        let mut failures = 0;
        for _ in 0..8 {
            if table.allocate(Device::Gpu(0)).is_none() {
                failures += 1;
            }
        }

        if failures > 0 {
            assert_eq!(
                table.stats().allocation_failures,
                failures,
                "each exhausted allocation must be counted"
            );
        }
        table.free(only);
    }
}

#[cfg(test)]
mod pool_accounting_tests {
    use super::*;

    fn geometry(num_layers: usize, kv_heads: usize, head_dim: usize) -> Vec<LayerTensorConfig> {
        (0..num_layers)
            .map(|_| LayerTensorConfig::new(kv_heads, head_dim))
            .collect()
    }

    /// The planner and the allocator must agree, for every geometry.
    ///
    /// A lease has to be granted before memory is taken, so the size is
    /// predicted from the layout rather than measured. If that prediction ever
    /// drifts below what `Page::new` really allocates, the pool would occupy
    /// more than it leased while every counter reported that the budget was
    /// respected -- the exact failure this whole contract exists to prevent.
    #[test]
    fn the_planned_pool_size_equals_what_the_pool_actually_allocates() {
        for (label, page_size, pages, layers, kv_heads, head_dim, dtype) in [
            ("f16 uniform", 16, 8, 4, 2, 64, KvDType::F16),
            ("f32 uniform", 16, 8, 4, 2, 64, KvDType::F32),
            ("f32 wide", 32, 3, 2, 8, 128, KvDType::F32),
            ("int8", 16, 5, 3, 4, 64, KvDType::Int8),
            ("fp8 e4m3", 16, 5, 3, 4, 64, KvDType::Fp8E4M3Fn),
            ("fp8 e5m2", 8, 7, 6, 2, 32, KvDType::Fp8E5M2),
            ("single page", 4, 1, 1, 1, 8, KvDType::F32),
        ] {
            let configs = geometry(layers, kv_heads, head_dim);
            let quant = KvQuantConfig::homogeneous(dtype, layers);
            let planned = PageTable::planned_pool_bytes(page_size, pages, &configs, Some(&quant));
            let table = PageTable::new_with_layer_configs(page_size, pages, dtype, configs.clone());
            assert_eq!(
                planned,
                table.pool_bytes(),
                "{label}: planned {planned} bytes but allocated {}",
                table.pool_bytes()
            );
            assert!(planned > 0, "{label}: a configured pool must occupy memory");
        }
    }

    /// Heterogeneous layers must be summed per layer, not multiplied by a mean.
    #[test]
    fn planning_handles_layers_with_different_geometry() {
        let configs = vec![
            LayerTensorConfig::new(2, 64),
            LayerTensorConfig::new(8, 128),
        ];
        let quant = KvQuantConfig::homogeneous(KvDType::F32, configs.len());
        let planned = PageTable::planned_pool_bytes(16, 4, &configs, Some(&quant));
        let table = PageTable::new_with_layer_configs(16, 4, KvDType::F32, configs);
        assert_eq!(planned, table.pool_bytes());
    }

    /// A table with no per-layer geometry occupies nothing.
    ///
    /// Worth pinning because it is easy to assume the paged cache always owns
    /// the KV. It does not: without tensor geometry it is pure bookkeeping, and
    /// the engine's default construction takes exactly this path. Leasing has
    /// to reflect that rather than reserving for memory nobody took.
    #[test]
    fn a_bookkeeping_only_pool_occupies_no_memory() {
        let table = PageTable::new(16, 64);
        assert_eq!(
            table.pool_bytes(),
            0,
            "a table without per-layer geometry allocated page storage"
        );
        assert_eq!(PageTable::planned_pool_bytes(16, 64, &[], None), 0);
    }

    /// Pool size scales with page count, so the lease does too.
    #[test]
    fn pool_size_scales_linearly_with_page_count() {
        let configs = geometry(2, 4, 32);
        let quant = KvQuantConfig::homogeneous(KvDType::F32, 2);
        let one = PageTable::planned_pool_bytes(16, 1, &configs, Some(&quant));
        let ten = PageTable::planned_pool_bytes(16, 10, &configs, Some(&quant));
        assert_eq!(ten, one * 10);
    }
}

#[cfg(test)]
mod pool_lease_tests {
    use super::*;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    const HOLDER: HolderId = HolderId::new(7);

    fn configs(layers: usize) -> Vec<LayerTensorConfig> {
        (0..layers).map(|_| LayerTensorConfig::new(2, 32)).collect()
    }

    fn planned(pages: usize, layers: usize) -> u64 {
        let quant = KvQuantConfig::homogeneous(KvDType::F32, layers);
        PageTable::planned_pool_bytes(16, pages, &configs(layers), Some(&quant))
    }

    #[derive(Debug)]
    struct ObservingFactory {
        ledger: Arc<LeaseLedger>,
        observed_used: Arc<AtomicU64>,
        fail: Arc<AtomicBool>,
    }

    impl KvPageStoreFactory for ObservingFactory {
        fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
            layout.host_allocated_bytes()
        }

        fn create(
            &self,
            residency: Device,
            layout: PageStoreLayout,
        ) -> Result<Box<dyn KvPageStore>, KvError> {
            self.observed_used
                .store(self.ledger.used(Tier::Host), Ordering::Relaxed);
            if self.fail.load(Ordering::Relaxed) {
                return Err(KvError::PageStoreAllocationFailed("injected".into()));
            }
            HostPageStoreFactory.create(residency, layout)
        }
    }

    #[test]
    fn full_budget_refuses_migration_before_target_allocation() {
        let want = planned(1, 2);
        let ledger = LeaseLedger::new(0, want, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut table = PageTable::new_leased(
            16,
            1,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Host,
            HOLDER,
        )
        .unwrap();
        let page_id = table.allocate(Device::Gpu(0)).unwrap();
        let before = table.pages[&page_id].host_view().unwrap().data.to_vec();
        let free_before = table.free_pages.clone();
        let stats_before = table.stats();
        let observed = Arc::new(AtomicU64::new(0));
        table.set_migration_factory(Arc::new(ObservingFactory {
            ledger: Arc::clone(&ledger),
            observed_used: Arc::clone(&observed),
            fail: Arc::new(AtomicBool::new(false)),
        }));

        assert!(matches!(
            table.migrate_page(page_id, Device::Cpu),
            Err(KvError::MigrationPressure(_))
        ));
        assert_eq!(observed.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.used(Tier::Host), want);
        assert_eq!(table.pages[&page_id].residency(), Device::Gpu(0));
        assert_eq!(table.pages[&page_id].host_view().unwrap().data, before);
        assert_eq!(table.free_pages, free_before);
        assert_eq!(table.stats(), stats_before);
    }

    #[test]
    fn transient_migration_lease_covers_success_and_failure_then_releases() {
        let page_bytes = planned(1, 2);
        let ledger = LeaseLedger::new(0, page_bytes * 2, 0);
        let governor = LedgerGovernor::new(Arc::clone(&ledger));
        let mut table = PageTable::new_leased(
            16,
            1,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Host,
            HOLDER,
        )
        .unwrap();
        let page_id = table.allocate(Device::Gpu(0)).unwrap();
        let observed = Arc::new(AtomicU64::new(0));
        let fail = Arc::new(AtomicBool::new(false));
        table.set_migration_factory(Arc::new(ObservingFactory {
            ledger: Arc::clone(&ledger),
            observed_used: Arc::clone(&observed),
            fail: Arc::clone(&fail),
        }));

        table.migrate_page(page_id, Device::Cpu).unwrap();
        assert_eq!(observed.load(Ordering::Relaxed), page_bytes * 2);
        assert_eq!(ledger.used(Tier::Host), page_bytes);

        fail.store(true, Ordering::Relaxed);
        assert!(table.migrate_page(page_id, Device::Gpu(0)).is_err());
        assert_eq!(observed.load(Ordering::Relaxed), page_bytes * 2);
        assert_eq!(ledger.used(Tier::Host), page_bytes);
        assert_eq!(table.pages[&page_id].residency(), Device::Cpu);
    }

    /// A governed pool leases exactly what it occupies.
    #[test]
    fn a_governed_pool_leases_exactly_what_it_allocates() {
        let want = planned(4, 2);
        let governor = LedgerGovernor::new(LeaseLedger::new(want, 0, 0));
        let table = PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .expect("the tier holds exactly this pool");

        assert_eq!(table.leased_bytes(), Some(want));
        assert_eq!(table.pool_bytes(), want, "leased and occupied must agree");
        assert_eq!(governor.available(Tier::Device), 0);
    }

    #[test]
    fn private_page_check_observes_limits_without_claiming_or_reclaiming() {
        let bytes = planned(1, 1);
        let governor = LedgerGovernor::new(LeaseLedger::new(bytes, 0, 0));
        let mut table = PageTable::new_leased(
            16,
            1,
            KvQuantConfig::homogeneous(KvDType::F32, 1),
            configs(1),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .unwrap();
        table.check_hot_page_budget().unwrap();
        let page = table.allocate(Device::Gpu(0)).unwrap();
        assert!(table.check_hot_page_budget().is_err());
        governor.ledger().set_limit(Tier::Device, 2 * bytes);
        table.check_hot_page_budget().unwrap();
        assert_eq!(governor.used(Tier::Device), bytes);
        let peer = governor
            .reserve(
                Tier::Device,
                bytes,
                nxrt_memory_api::MemoryRole::Weights,
                HOLDER,
            )
            .unwrap();
        assert_eq!(governor.available(Tier::Device), 0);
        table.check_hot_page_budget().unwrap();
        drop(peer);
        governor.ledger().set_limit(Tier::Device, bytes);
        assert!(table.check_hot_page_budget().is_err());
        table.free(page);
        table.check_hot_page_budget().unwrap();
    }

    /// Too small a budget refuses the pool rather than quietly shrinking it.
    ///
    /// A pool that silently came back smaller would trade an explicit startup
    /// failure for a mid-generation one, when the pool ran dry and mirroring
    /// stopped early -- wrong output with nothing in the logs.
    #[test]
    fn an_insufficient_budget_refuses_the_pool_instead_of_shrinking_it() {
        let want = planned(4, 2);
        let governor = LedgerGovernor::new(LeaseLedger::new(want - 1, 0, 0));
        let error = PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .map(|_| ())
        .expect_err("one byte short must not be granted");
        assert!(
            matches!(error, KvError::PoolNotLeased(_)),
            "expected a lease refusal, got {error}"
        );
        assert_eq!(
            governor.available(Tier::Device),
            want - 1,
            "a refused pool must not have consumed budget"
        );
    }

    /// Dropping the pool returns its bytes to the tier.
    #[test]
    fn dropping_a_governed_pool_returns_its_bytes() {
        let want = planned(4, 2);
        let governor = LedgerGovernor::new(LeaseLedger::new(want, 0, 0));
        {
            let _table = PageTable::new_leased(
                16,
                4,
                KvQuantConfig::homogeneous(KvDType::F32, 2),
                configs(2),
                &governor,
                Tier::Device,
                HOLDER,
            )
            .expect("the tier holds this pool");
            assert_eq!(governor.available(Tier::Device), 0);
        }
        assert_eq!(
            governor.available(Tier::Device),
            want,
            "dropping the pool did not return its lease"
        );

        // And the tier can grant the whole pool again, which a double release
        // would have turned into spare capacity that does not exist.
        let _second = PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .expect("the tier is free again");
        assert_eq!(governor.available(Tier::Device), 0);
    }

    /// Two pools cannot both be granted a budget that only fits one.
    #[test]
    fn a_tier_that_fits_one_pool_refuses_the_second() {
        let want = planned(4, 2);
        let governor = LedgerGovernor::new(LeaseLedger::new(want, 0, 0));
        let _first = PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .expect("the first pool fits");
        PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .map(|_| ())
        .expect_err("the tier cannot hold a second pool of the same size");
    }
    /// A cloned pool carries no grant, and that is pinned rather than incidental.
    ///
    /// Duplicating a lease would let two pools claim the same bytes. The copy
    /// therefore holds none -- which also means it occupies memory nobody
    /// leased, so this test exists as much to document the hazard as to check
    /// the field.
    #[test]
    fn a_cloned_pool_reports_no_lease() {
        let want = planned(4, 2);
        let governor = LedgerGovernor::new(LeaseLedger::new(want, 0, 0));
        let table = PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Device,
            HOLDER,
        )
        .expect("the tier holds this pool");

        let copy = table.clone();
        assert_eq!(copy.leased_bytes(), None, "a clone duplicated the grant");
        assert_eq!(
            copy.pool_bytes(),
            want,
            "the clone still duplicated the page storage"
        );
        assert_eq!(
            governor.available(Tier::Device),
            0,
            "cloning must not consume further budget"
        );
    }
    /// A page is host memory, so the pool must be charged to the host tier.
    ///
    /// `HostPageStore` owns host vectors for both emulated locations. Charging
    /// them to the device tier -- which the `num_gpu_pages` lineage invites --
    /// would let the pool exhaust host RAM
    /// while the device ledger still reported headroom, which is the governor
    /// failing at the one thing it exists to do. Caught in review before it
    /// shipped, so this test is what keeps it caught.
    #[test]
    fn a_host_backed_pool_is_charged_to_the_host_tier() {
        let want = planned(4, 2);
        // Device has room, host does not. A pool that charged the device tier
        // would be granted here; one that charges host must be refused.
        let governor = LedgerGovernor::new(LeaseLedger::new(want * 8, want - 1, 0));
        PageTable::new_leased(
            16,
            4,
            KvQuantConfig::homogeneous(KvDType::F32, 2),
            configs(2),
            &governor,
            Tier::Host,
            HOLDER,
        )
        .map(|_| ())
        .expect_err("a host tier without room must refuse a host-backed pool");
        assert_eq!(
            governor.available(Tier::Device),
            want * 8,
            "the refusal consumed device budget for a host allocation"
        );
    }
}
