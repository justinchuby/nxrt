//! Helpers to build owning-buffer-backed views for kernel unit tests.

use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, compute_contiguous_strides};

/// Dense fixed-width fixture materialized with padded, reversed or packed
/// origins. Input shapes are positive and source bytes are canonical dense.
pub(crate) struct Repacked {
    backing: Vec<u128>,
    shape: Vec<usize>,
    strides: Vec<i64>,
    base: usize,
    offset: usize,
    dtype: DataType,
}
impl Repacked {
    pub(crate) fn new(source: &Owned, mode: usize) -> Self {
        let shape = source.shape.clone();
        let width = source.dtype.byte_size();
        let mut strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        if matches!(mode, 1..=3 | 5) {
            let mut step = if mode == 2 { 2 } else { 1 };
            for (axis, &dim) in shape.iter().enumerate().rev() {
                strides[axis] = step;
                step = step * dim as i64 + 3;
            }
        }
        let extent = shape
            .iter()
            .zip(&strides)
            .map(|(&d, &s)| (d - 1) * s as usize)
            .sum::<usize>();
        let offset = if mode == 3 {
            extent * width
        } else if mode == 5 {
            (shape[0] - 1) * strides[0] as usize * width
        } else {
            0
        };
        if mode == 3 {
            strides.iter_mut().for_each(|s| *s = -*s);
        }
        if mode == 5 {
            strides[0] = -strides[0];
        }
        let base = usize::from(mode == 4);
        let len = (extent + 1) * width + base;
        let mut backing = vec![0xccccccccccccccccccccccccccccccccu128; len.div_ceil(16)];
        let storage = unsafe {
            std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), backing.len() * 16)
        };
        for (logical, value) in source.bytes.chunks_exact(width).enumerate() {
            let mut n = logical;
            let mut at = (offset + base) as i64;
            for (axis, &dim) in shape.iter().enumerate().rev() {
                let coordinate = n % dim;
                n /= dim;
                at += coordinate as i64 * strides[axis] * width as i64;
            }
            let at = at as usize;
            storage[at..at + width].copy_from_slice(value);
        }
        Self {
            backing,
            shape,
            strides,
            base,
            offset,
            dtype: source.dtype,
        }
    }
    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(unsafe { self.backing.as_ptr().cast::<u8>().add(self.base).cast() }),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(self.offset)
    }
}

pub trait InitialWorkspaceForTest {
    fn initial_requirement(self) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceRequirement>;
}
impl InitialWorkspaceForTest for nxrt_ep_api::WorkspaceExecutionPreparation {
    fn initial_requirement(self) -> nxrt_ep_api::Result<nxrt_ep_api::WorkspaceRequirement> {
        match self {
                Self::Ready(requirement) => Ok(requirement),
                Self::HostAdmission(minimum) => Ok(minimum.requirement()),
                Self::Bind(_) => Err(nxrt_ep_api::EpError::KernelFailed("test geometry requires a bound workspace refinement; resolve its prefix with a real owner".into())),
            }
    }
}

pub trait PreparedTestKernel: nxrt_ep_api::Kernel {
    fn execute_prepared(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
    ) -> nxrt_ep_api::Result<()>;
}
fn execute_test_kernel(
    kernel: &dyn nxrt_ep_api::Kernel,
    inputs: &[nxrt_ep_api::TensorView],
    outputs: &mut [nxrt_ep_api::TensorMut],
) -> nxrt_ep_api::Result<()> {
    use nxrt_ep_api::{ExecutionProvider, WorkspaceAdmissionRequest, WorkspaceTightFloor};
    let metadata = inputs
        .iter()
        .map(|input| nxrt_ep_api::TensorMetadata::new(input.dtype, input.shape, !input.is_absent()))
        .collect::<Vec<_>>();
    let output_metadata = outputs
        .iter()
        .map(nxrt_ep_api::OutputMetadata::from_view)
        .collect::<Vec<_>>();
    let preparation = kernel.workspace_requirement_for_execution(
        inputs,
        outputs,
        &metadata,
        &output_metadata,
        None,
    )?;
    let provider = matches!(
        preparation,
        nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
    )
    .then(|| crate::CpuExecutionProvider::new().unwrap());
    let host = provider
        .as_ref()
        .and_then(|provider| provider.synchronous_host_workspace())
        .map(|service| service.execution_proof());
    let mut backing = Vec::<u128>::new();
    let resolved = preparation.resolve_execution(kernel, inputs, host, WorkspaceTightFloor::Unresolved, |request| {
            if let WorkspaceAdmissionRequest::Upgrade { .. } = request {
                return Ok((!backing.is_empty()).then(|| nxrt_ep_api::WorkspaceView::new(nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),backing.len()*16)));
            }
            let WorkspaceAdmissionRequest::Fit(requirement) = request else {
                return Err(nxrt_ep_api::EpError::KernelFailed("test Vec workspace has no governed tight-replacement service; use a real CPU pool fixture to test retirement".into()));
            };
            assert!(requirement.alignment <= std::mem::align_of::<u128>());
            backing.resize((requirement.capacity.preferred() as usize).div_ceil(16), 0);
            Ok((!backing.is_empty()).then(|| nxrt_ep_api::WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()), backing.len() * 16)))
        })?;
    kernel.execute_in_context(
        inputs,
        outputs,
        nxrt_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
    )
}
impl<T: nxrt_ep_api::Kernel> PreparedTestKernel for T {
    fn execute_prepared(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        execute_test_kernel(self, inputs, outputs)
    }
}
impl PreparedTestKernel for dyn nxrt_ep_api::Kernel + '_ {
    fn execute_prepared(
        &self,
        inputs: &[nxrt_ep_api::TensorView],
        outputs: &mut [nxrt_ep_api::TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        execute_test_kernel(self, inputs, outputs)
    }
}

#[test]
fn prepared_test_adapter_keeps_host_admission_guard_through_success_error_and_unwind() {
    use nxrt_ep_api::{
        HostAdmissionAttempt, HostAdmissionDecision, HostAdmissionRequirement, HostWorkspaceOffer,
        Kernel, TensorMetadata, WorkspaceExecutionPreparation, WorkspaceRequirement,
    };
    struct Probe {
        pending: std::cell::Cell<bool>,
        discarded: std::cell::Cell<usize>,
        exit: u8,
    }
    impl Kernel for Probe {
        fn workspace_requirement_for_execution(
            &self,
            _: &[TensorView],
            _: &[TensorMut],
            _: &[TensorMetadata<'_>],
            _: &[nxrt_ep_api::OutputMetadata<'_>],
            _: Option<nxrt_ep_api::WorkspacePreparation>,
        ) -> nxrt_ep_api::Result<WorkspaceExecutionPreparation> {
            Ok(WorkspaceExecutionPreparation::HostAdmission(
                HostAdmissionRequirement::new(WorkspaceRequirement {
                    capacity: nxrt_ep_api::CapacityRange::exact(16),
                    alignment: 16,
                    ..WorkspaceRequirement::NONE
                })?,
            ))
        }
        fn prepare_host_workspace_admission(
            &self,
            _: &[TensorView],
            offer: HostWorkspaceOffer,
            _: HostAdmissionAttempt,
        ) -> nxrt_ep_api::Result<HostAdmissionDecision> {
            assert_eq!(offer.bytes(), 16);
            assert!(offer.tight_target().is_none());
            assert!(!self.pending.replace(true));
            Ok(HostAdmissionDecision::Ready)
        }
        fn discard_host_workspace_admission(&self) {
            assert!(self.pending.replace(false));
            self.discarded.set(self.discarded.get() + 1);
        }
        fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
            panic!("test adapter bypassed its workspace execution route")
        }
        fn execute_in_context(
            &self,
            _: &[TensorView],
            _: &mut [TensorMut],
            kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
        ) -> nxrt_ep_api::Result<()> {
            let workspace = kernel_execution_context.workspace();

            assert!(
                self.pending.get(),
                "cleanup guard must remain live through execution"
            );
            assert_eq!(workspace.unwrap().bytes(), 16);
            match self.exit {
                0 => Ok(()),
                1 => Err(nxrt_ep_api::EpError::KernelFailed(
                    "injected test adapter execution refusal".into(),
                )),
                _ => panic!("injected test adapter execution unwind"),
            }
        }
    }
    for exit in 0..3 {
        let probe = Probe {
            pending: std::cell::Cell::new(false),
            discarded: std::cell::Cell::new(0),
            exit,
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let kernel: &dyn Kernel = &probe;
            kernel.execute_prepared(&[], &mut [])
        }));
        match exit {
            0 => result.unwrap().unwrap(),
            1 => assert!(
                result
                    .unwrap()
                    .unwrap_err()
                    .to_string()
                    .contains("execution refusal")
            ),
            _ => assert!(result.is_err()),
        }
        assert!(!probe.pending.get());
        assert_eq!(probe.discarded.get(), 1);
    }
}

/// Observe real issuer callbacks, including zero-byte requests, while
/// keeping the ledger's pressure/retry protocol intact.
#[derive(Clone)]
pub struct RecordingGovernor(std::sync::Arc<RecordingBooks>);
#[derive(Debug)]
struct RecordingBooks {
    governor: nxrt_memory_governor::MemoryLedger,
    claims: std::sync::atomic::AtomicUsize,
    releases: std::sync::atomic::AtomicUsize,
}
impl RecordingGovernor {
    pub fn new(host_bytes: u64) -> Self {
        Self(std::sync::Arc::new(RecordingBooks {
            governor: nxrt_memory_governor::MemoryLedger::new(
                nxrt_memory_governor::LeaseLedger::new(0, host_bytes, 0),
            ),
            claims: std::sync::atomic::AtomicUsize::new(0),
            releases: std::sync::atomic::AtomicUsize::new(0),
        }))
    }
    pub fn new_host(host_bytes: u64) -> Self {
        Self(std::sync::Arc::new(RecordingBooks {
            governor: nxrt_memory_governor::MemoryLedger::new(
                nxrt_memory_governor::LeaseLedger::new_for_device(
                    nxrt_memory_api::DeviceKey::HOST,
                    0,
                    host_bytes,
                    0,
                ),
            ),
            claims: std::sync::atomic::AtomicUsize::new(0),
            releases: std::sync::atomic::AtomicUsize::new(0),
        }))
    }
    /// Probe the actual test issuer; MemoryLease deliberately skips a
    /// zero-byte drop, so that wrapper cannot falsify this counter itself.
    pub fn probe_zero_release(&self) {
        nxrt_memory_governor::LeaseAccounting::release(
            self.0.as_ref(),
            nxrt_memory_api::Tier::Host,
            0,
        );
    }
    pub fn claims(&self) -> usize {
        self.0.claims.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn releases(&self) -> usize {
        self.0.releases.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn weight_memory(
        &self,
        holder: nxrt_memory_governor::HolderId,
    ) -> crate::DerivedWeightMemory {
        crate::DerivedWeightMemory::governed(self, holder).unwrap()
    }
}
impl nxrt_memory_governor::LeaseAccounting for RecordingBooks {
    fn authority_id(&self) -> Option<nxrt_memory_governor::MemoryAuthorityId> {
        Some(nxrt_memory_governor::MemoryAuthority::authority_id(
            &self.governor,
            nxrt_memory_api::Tier::Host,
        ))
    }
    fn try_claim(
        &self,
        tier: nxrt_memory_api::Tier,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> std::result::Result<(), nxrt_memory_api::MemoryError> {
        self.claims
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.governor.ledger().try_claim(tier, bytes, role)
    }
    fn release(&self, tier: nxrt_memory_api::Tier, bytes: u64) {
        self.releases
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        nxrt_memory_governor::LeaseAccounting::release(
            self.governor.ledger().as_ref(),
            tier,
            bytes,
        );
    }
}
impl nxrt_memory_governor::MemoryAuthority for RecordingGovernor {
    fn authority_id(&self, tier: nxrt_memory_api::Tier) -> nxrt_memory_governor::MemoryAuthorityId {
        self.0.governor.authority_id(tier)
    }
    fn reserve(
        &self,
        tier: nxrt_memory_api::Tier,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
        holder: nxrt_memory_governor::HolderId,
    ) -> std::result::Result<nxrt_memory_governor::MemoryLease, nxrt_memory_api::MemoryError> {
        nxrt_memory_governor::LeaseAccounting::try_claim(self.0.as_ref(), tier, bytes, role)?;
        Ok(nxrt_memory_governor::MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            self.0.clone(),
        ))
    }
    fn available(&self, tier: nxrt_memory_api::Tier) -> u64 {
        self.0.governor.available(tier)
    }
    fn used(&self, tier: nxrt_memory_api::Tier) -> u64 {
        self.0.governor.used(tier)
    }
    fn pressure_registry(
        &self,
        tier: nxrt_memory_api::Tier,
    ) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.0.governor.pressure_registry(tier)
    }
}

/// A dense f32 buffer plus the shape/stride metadata a view needs.
#[derive(Debug)]
pub struct Owned {
    pub bytes: Vec<u8>,
    pub shape: Vec<usize>,
    pub strides: Vec<i64>,
    pub dtype: DataType,
}

impl Owned {
    pub fn f32(shape: &[usize], data: &[f32]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Float32,
        }
    }

    pub fn f64(shape: &[usize], data: &[f64]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Float64,
        }
    }

    pub fn i64(shape: &[usize], data: &[i64]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Int64,
        }
    }

    pub fn i32(shape: &[usize], data: &[i32]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Int32,
        }
    }

    /// An f16 buffer built by rounding `data` (given in f32) to half.
    pub fn f16(shape: &[usize], data: &[f32]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Float16,
        }
    }

    /// An f16 buffer built from raw 16-bit patterns (for adversarial
    /// NaN/inf/denormal cases that must survive without f32-reinterpret).
    pub fn f16_bits(shape: &[usize], bits: &[u16]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Float16,
        }
    }

    /// A bf16 buffer built by rounding `data` (given in f32) to bfloat16.
    pub fn bf16(shape: &[usize], data: &[f32]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::BFloat16,
        }
    }

    /// A bf16 buffer built from raw 16-bit patterns.
    pub fn bf16_bits(shape: &[usize], bits: &[u16]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let mut bytes = Vec::with_capacity(bits.len() * 2);
        for &b in bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::BFloat16,
        }
    }

    /// A u8 buffer.
    pub fn u8(shape: &[usize], data: &[u8]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        Self {
            bytes: data.to_vec(),
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Uint8,
        }
    }

    pub fn bool_(shape: &[usize], data: &[bool]) -> Self {
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        let bytes = data.iter().map(|&b| b as u8).collect();
        Self {
            bytes,
            shape: shape.to_vec(),
            strides,
            dtype: DataType::Bool,
        }
    }

    /// A zero-filled f32 output buffer of `shape`.
    pub fn zeros_f32(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::f32(shape, &vec![0.0; n])
    }

    /// A zero-filled output buffer of `shape` with element type `dtype`.
    pub fn zeros(dtype: DataType, shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        let strides = compute_contiguous_strides(shape)
            .expect("fixture shape has representable contiguous strides");
        Self {
            bytes: vec![0u8; dtype.storage_bytes(n)],
            shape: shape.to_vec(),
            strides,
            dtype,
        }
    }

    /// Override strides/shape to expose the same bytes as a strided view
    /// (e.g. a transpose without copying).
    pub fn with_view(mut self, shape: &[usize], strides: &[i64]) -> Self {
        self.shape = shape.to_vec();
        self.strides = strides.to_vec();
        self
    }

    pub fn view(&self) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(self.bytes.as_ptr() as *const std::ffi::c_void),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
    }

    pub fn view_mut(&mut self) -> TensorMut<'_> {
        TensorMut::new(
            DevicePtrMut(self.bytes.as_mut_ptr() as *mut std::ffi::c_void),
            self.dtype,
            &self.shape,
            &self.strides,
            DeviceId::cpu(),
        )
    }

    pub fn to_f32(&self) -> Vec<f32> {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn to_f64(&self) -> Vec<f64> {
        self.bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }

    pub fn to_i64(&self) -> Vec<i64> {
        self.bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
    }

    pub fn to_i32(&self) -> Vec<i32> {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub fn to_bool(&self) -> Vec<bool> {
        self.bytes.iter().map(|&b| b != 0).collect()
    }

    /// Widen an f16 buffer to f32 for comparison.
    pub fn to_f16_as_f32(&self) -> Vec<f32> {
        self.bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    }

    /// The raw 16-bit patterns of an f16/bf16 buffer (to assert no
    /// f32-reinterpret corruption of NaN/inf/denormal inputs).
    pub fn to_u16_bits(&self) -> Vec<u16> {
        self.bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    /// Widen a bf16 buffer to f32 for comparison.
    pub fn to_bf16_as_f32(&self) -> Vec<f32> {
        self.bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    }

    pub fn to_u8(&self) -> Vec<u8> {
        self.bytes.clone()
    }
}
