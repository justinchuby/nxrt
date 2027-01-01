use super::*;
use crate::{
    DevicePageSpan, HostPageStoreView, HostPageStoreViewMut, KvPageStore, KvPageStoreFactory,
    PageStoreLayout,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

#[derive(Debug)]
struct ToggleCopyFactory {
    max_padding: u64,
    fail_copy: Arc<AtomicBool>,
}

impl KvPageStoreFactory for ToggleCopyFactory {
    fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
        layout.host_allocated_bytes() + self.max_padding
    }

    fn create(
        &self,
        residency: Device,
        layout: PageStoreLayout,
    ) -> Result<Box<dyn KvPageStore>, KvError> {
        Ok(Box::new(ToggleCopyStore {
            padding: vec![0; if residency == Device::Cpu { 64 } else { 0 }],
            residency,
            data: vec![0.0; layout.f32_len],
            quantized_data: vec![0; layout.int8_len],
            f16_data: vec![half::f16::ZERO; layout.f16_len],
            fp8_data: vec![0; layout.fp8_len],
            quant_scales: vec![1.0; layout.scale_len],
            fail_copy: Arc::clone(&self.fail_copy),
        }))
    }
}

#[derive(Debug, Clone)]
struct ToggleCopyStore {
    padding: Vec<u8>,
    residency: Device,
    data: Vec<f32>,
    quantized_data: Vec<i8>,
    f16_data: Vec<half::f16>,
    fp8_data: Vec<u8>,
    quant_scales: Vec<f32>,
    fail_copy: Arc<AtomicBool>,
}

impl KvPageStore for ToggleCopyStore {
    fn residency(&self) -> Device {
        self.residency
    }

    fn allocated_bytes(&self) -> u64 {
        (self.padding.len()
            + self.data.len() * std::mem::size_of::<f32>()
            + self.quantized_data.len()
            + self.f16_data.len() * std::mem::size_of::<half::f16>()
            + self.fp8_data.len()
            + self.quant_scales.len() * std::mem::size_of::<f32>()) as u64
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
        if self.fail_copy.load(Ordering::Relaxed) {
            return Err(KvError::PageStoreCopyUnsupported {
                from: self.residency,
                to: target.residency(),
            });
        }
        target.copy_from_host(self.host_view().unwrap())
    }

    fn copy_from_host(
        &mut self,
        source: HostPageStoreView<'_>,
    ) -> Result<PageStoreLayout, KvError> {
        self.data.copy_from_slice(source.data);
        self.quantized_data.copy_from_slice(source.quantized_data);
        self.f16_data.copy_from_slice(source.f16_data);
        self.fp8_data.copy_from_slice(source.fp8_data);
        self.quant_scales.copy_from_slice(source.quant_scales);
        Ok(source.layout())
    }

    fn clone_store(&self) -> Box<dyn KvPageStore> {
        Box::new(self.clone())
    }
}

#[derive(Debug)]
struct LeaseTrackedFactory {
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
    observed_copy_used: Arc<AtomicU64>,
    observed_snapshot_drop_used: Arc<AtomicU64>,
    fail_copy: Arc<AtomicBool>,
}

impl KvPageStoreFactory for LeaseTrackedFactory {
    fn allocation_bytes(&self, _residency: Device, layout: PageStoreLayout) -> u64 {
        layout.host_allocated_bytes()
    }

    fn create(
        &self,
        residency: Device,
        layout: PageStoreLayout,
    ) -> Result<Box<dyn KvPageStore>, KvError> {
        Ok(Box::new(LeaseTrackedStore {
            residency,
            data: vec![0.0; layout.f32_len],
            quantized_data: vec![0; layout.int8_len],
            f16_data: vec![half::f16::ZERO; layout.f16_len],
            fp8_data: vec![0; layout.fp8_len],
            quant_scales: vec![1.0; layout.scale_len],
            ledger: Arc::clone(&self.ledger),
            observed_copy_used: Arc::clone(&self.observed_copy_used),
            observed_snapshot_drop_used: Arc::clone(&self.observed_snapshot_drop_used),
            fail_copy: Arc::clone(&self.fail_copy),
            snapshot: false,
        }))
    }
}

#[derive(Debug)]
struct LeaseTrackedStore {
    residency: Device,
    data: Vec<f32>,
    quantized_data: Vec<i8>,
    f16_data: Vec<half::f16>,
    fp8_data: Vec<u8>,
    quant_scales: Vec<f32>,
    ledger: Arc<nxrt_memory_governor::LeaseLedger>,
    observed_copy_used: Arc<AtomicU64>,
    observed_snapshot_drop_used: Arc<AtomicU64>,
    fail_copy: Arc<AtomicBool>,
    snapshot: bool,
}

impl Drop for LeaseTrackedStore {
    fn drop(&mut self) {
        if self.snapshot {
            self.observed_snapshot_drop_used.store(
                self.ledger.used(nxrt_memory_api::Tier::Host),
                Ordering::Relaxed,
            );
        }
    }
}

impl KvPageStore for LeaseTrackedStore {
    fn residency(&self) -> Device {
        self.residency
    }

    fn allocated_bytes(&self) -> u64 {
        (self.data.len() * std::mem::size_of::<f32>()
            + self.quantized_data.len()
            + self.f16_data.len() * std::mem::size_of::<half::f16>()
            + self.fp8_data.len()
            + self.quant_scales.len() * std::mem::size_of::<f32>()) as u64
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
        self.observed_copy_used.store(
            self.ledger.used(nxrt_memory_api::Tier::Host),
            Ordering::Relaxed,
        );
        // Simulate a backend that reports failure after writing the bytes.
        let receipt = target.copy_from_host(self.host_view().unwrap())?;
        if self.fail_copy.load(Ordering::Relaxed) {
            return Err(KvError::PageStoreCopyUnsupported {
                from: self.residency,
                to: target.residency(),
            });
        }
        Ok(receipt)
    }

    fn copy_from_host(
        &mut self,
        source: HostPageStoreView<'_>,
    ) -> Result<PageStoreLayout, KvError> {
        self.data.copy_from_slice(source.data);
        self.quantized_data.copy_from_slice(source.quantized_data);
        self.f16_data.copy_from_slice(source.f16_data);
        self.fp8_data.copy_from_slice(source.fp8_data);
        self.quant_scales.copy_from_slice(source.quant_scales);
        Ok(source.layout())
    }

    fn clone_store(&self) -> Box<dyn KvPageStore> {
        Box::new(Self {
            residency: self.residency,
            data: self.data.clone(),
            quantized_data: self.quantized_data.clone(),
            f16_data: self.f16_data.clone(),
            fp8_data: self.fp8_data.clone(),
            quant_scales: self.quant_scales.clone(),
            ledger: Arc::clone(&self.ledger),
            observed_copy_used: Arc::clone(&self.observed_copy_used),
            observed_snapshot_drop_used: Arc::clone(&self.observed_snapshot_drop_used),
            fail_copy: Arc::clone(&self.fail_copy),
            snapshot: true,
        })
    }
}
use crate::{
    KvComponentPolicy, KvDType, KvKind, KvQuantAxis, KvQuantPolicy, LayerPrecisionRule,
    PageTensorConfig,
};

fn config() -> PageTensorConfig {
    PageTensorConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 3,
        page_size: 2,
        dtype: KvDType::F32,
    }
}

fn layers(base: f32) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..2)
        .map(|layer| {
            let key = (0..6)
                .map(|i| base + layer as f32 * 100.0 + i as f32)
                .collect();
            let value = (0..6)
                .map(|i| base + layer as f32 * 100.0 + 50.0 + i as f32)
                .collect();
            (key, value)
        })
        .collect()
}

fn borrowed_layers(data: &[(Vec<f32>, Vec<f32>)]) -> Vec<LayerKv<'_>> {
    data.iter()
        .map(|(key, value)| LayerKv { key, value })
        .collect()
}

fn small_config(dtype: KvDType) -> PageTensorConfig {
    PageTensorConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 4,
        page_size: 1,
        dtype,
    }
}

fn two_head_config(dtype: KvDType) -> PageTensorConfig {
    PageTensorConfig {
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 4,
        page_size: 1,
        dtype,
    }
}

fn small_layers(values: [f32; 4]) -> Vec<(Vec<f32>, Vec<f32>)> {
    vec![(values.to_vec(), values.map(|value| value + 10.0).to_vec())]
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tolerance,
            "idx {idx}: actual {actual}, expected {expected}, diff {diff}, tolerance {tolerance}"
        );
    }
}

/// Two layers with different geometry: sliding-style (head_dim 8) and
/// full-style (head_dim 16), also with different `num_kv_heads`.
fn heterogeneous_layer_configs() -> Vec<LayerTensorConfig> {
    vec![LayerTensorConfig::new(2, 8), LayerTensorConfig::new(3, 16)]
}

/// Build one token of per-layer K/V for `heterogeneous_layer_configs`,
/// filling each scalar with a deterministic, per-(token, layer, index) value.
fn hetero_token(configs: &[LayerTensorConfig], token: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    configs
        .iter()
        .enumerate()
        .map(|(layer, geom)| {
            let per_layer = geom.f32_len_per_token(KvKind::Key);
            let key = (0..per_layer)
                .map(|i| (token * 1000 + layer * 100 + i) as f32)
                .collect::<Vec<f32>>();
            let value = (0..geom.f32_len_per_token(KvKind::Value))
                .map(|i| (token * 1000 + layer * 100 + i) as f32 + 500.)
                .collect();
            (key, value)
        })
        .collect()
}

/// Expected head-major `[num_kv_heads, num_tokens, head_dim]` per-layer
/// buffer for a set of input tokens (key selects .0, value selects .1).
fn expected_head_major(
    configs: &[LayerTensorConfig],
    tokens: &[Vec<(Vec<f32>, Vec<f32>)>],
    layer: usize,
    want_value: bool,
) -> Vec<f32> {
    let geom = configs[layer];
    let width = geom.width(if want_value {
        KvKind::Value
    } else {
        KvKind::Key
    });
    let num_tokens = tokens.len();
    let mut out = vec![0.0; geom.num_kv_heads * num_tokens * width];
    for (t, token) in tokens.iter().enumerate() {
        let (key, value) = &token[layer];
        let src = if want_value { value } else { key };
        for head in 0..geom.num_kv_heads {
            for dim in 0..width {
                let dst = (head * num_tokens + t) * width + dim;
                out[dst] = src[head * width + dim];
            }
        }
    }
    out
}

fn asymmetric_layers() -> Vec<LayerTensorConfig> {
    vec![
        LayerTensorConfig::with_widths(2, 3, 5),
        LayerTensorConfig::with_widths(3, 4, 2),
    ]
}

fn assert_materialized_order(cache: &PagedKvCache, seq: SequenceId, order: &[f32]) {
    let materialized = cache.materialize_sequence(seq).unwrap();
    assert_eq!(materialized.sequence_len, order.len());
    for layer_idx in 0..2 {
        let expected = order.iter().map(|base| layers(*base)).collect::<Vec<_>>();
        let mut expected_k = Vec::new();
        let mut expected_v = Vec::new();
        for head in 0..2 {
            for token in &expected {
                expected_k.extend_from_slice(&token[layer_idx].0[head * 3..head * 3 + 3]);
                expected_v.extend_from_slice(&token[layer_idx].1[head * 3..head * 3 + 3]);
            }
        }
        assert_eq!(materialized.layers[layer_idx].key, expected_k);
        assert_eq!(materialized.layers[layer_idx].value, expected_v);
    }
}

fn padded_cache(
    pages: usize,
    budget: u64,
) -> (PagedKvCache, Arc<nxrt_memory_governor::LeaseLedger>) {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    let ledger = LeaseLedger::new(0, budget, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let cache = PagedKvCache::new_leased(
        2,
        KvQuantConfig::homogeneous(KvDType::F32, 1),
        vec![LayerTensorConfig::new(1, 4)],
        pages,
        &governor,
        Tier::Host,
        HolderId::new(110),
    )
    .unwrap();
    (cache, ledger)
}

fn governed_tracked_cow(
    fail_copy: bool,
) -> (
    PagedKvCache,
    SequenceId,
    Arc<nxrt_memory_governor::LeaseLedger>,
    u64,
    Arc<AtomicU64>,
    Arc<AtomicU64>,
) {
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryLedger};

    let config = PageTensorConfig {
        page_size: 2,
        ..small_config(KvDType::F32)
    };
    let layer_configs = vec![LayerTensorConfig::new(config.num_kv_heads, config.head_dim)];
    let quant = KvQuantConfig::homogeneous(KvDType::F32, 1);
    let pool_bytes = PageTable::planned_pool_bytes(2, 2, &layer_configs, Some(&quant));
    let page_bytes = pool_bytes / 2;
    // Permit only the reusable destination's rollback snapshot.
    let ledger = LeaseLedger::new(0, pool_bytes + page_bytes, 0);
    let governor = MemoryLedger::new(Arc::clone(&ledger));
    let mut cache = PagedKvCache::new_leased(
        2,
        quant,
        layer_configs,
        2,
        &governor,
        Tier::Host,
        HolderId::new(101),
    )
    .unwrap();
    let source = cache.create_sequence();
    cache
        .append_token_kv(
            source,
            &borrowed_layers(&small_layers([1.0, 2.0, 3.0, 4.0])),
        )
        .unwrap();
    let forked = cache.fork(source, 1).unwrap();
    let shared = cache.page_table.get_sequence(source).unwrap()[0];
    let observed_copy = Arc::new(AtomicU64::new(0));
    let observed_drop = Arc::new(AtomicU64::new(0));
    let fail = Arc::new(AtomicBool::new(false));
    cache
        .page_table
        .set_migration_factory(Arc::new(LeaseTrackedFactory {
            ledger: Arc::clone(&ledger),
            observed_copy_used: Arc::clone(&observed_copy),
            observed_snapshot_drop_used: Arc::clone(&observed_drop),
            fail_copy: Arc::clone(&fail),
        }));
    cache
        .page_table
        .migrate_page(shared, Device::Gpu(1))
        .unwrap();
    observed_copy.store(0, Ordering::Relaxed);
    observed_drop.store(0, Ordering::Relaxed);
    fail.store(fail_copy, Ordering::Relaxed);
    (
        cache,
        forked,
        ledger,
        pool_bytes,
        observed_copy,
        observed_drop,
    )
}

fn full_page_config(dtype: KvDType, page_size: usize) -> PageTensorConfig {
    PageTensorConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 4,
        page_size,
        dtype,
    }
}

/// Sixteen tokens whose per-token magnitude spans six orders of magnitude.
/// Token 0 deliberately carries `1.061` in its first channel — the value Chew
/// showed drifting under the old dequantize-whole-page / requantize-whole-page
/// append. With a single page-wide scale driven by the largest token, token 0
/// collapses toward zero (~100% error); per-token scales keep it exact.
fn spread_magnitude_tokens() -> Vec<Vec<(Vec<f32>, Vec<f32>)>> {
    (0..16)
        .map(|i| {
            let magnitude = if i == 0 { 1.061 } else { 2.0_f32.powi(i + 6) };
            let key = vec![
                magnitude,
                magnitude * 0.9,
                -magnitude * 0.8,
                magnitude * 0.95,
            ];
            let value = vec![
                magnitude * 1.1,
                -magnitude,
                magnitude * 0.85,
                magnitude * 0.7,
            ];
            vec![(key, value)]
        })
        .collect()
}

fn assert_relative_error_bounded(actual: &[f32], expected: &[f32], max_relative: f32) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let relative = if *expected == 0.0 {
            actual.abs()
        } else {
            (actual - expected).abs() / expected.abs()
        };
        assert!(
            relative <= max_relative,
            "idx {idx}: actual {actual}, expected {expected}, relative {relative}, bound {max_relative}"
        );
    }
}

mod budget;
mod fork;
mod pages;
mod precision;
mod sinks;
mod tiering;
