//! Backend-independent proposal graph ownership and transactional KV state.
#![allow(clippy::arc_with_non_send_sync)]
use nxrt_metadata::ProposalCacheMode;
use nxrt_mobius::proposal::CachePair;
use nxrt_model_io::{
    DataType, ModelIoError, Result, TensorInfo, Value, interop::ProposerGraphExecution,
};
use std::{collections::HashMap, sync::Arc};

/// Immutable cache ownership captured from one actual head runner. Graph
/// kernels and recurrent hidden state require their own enclosing boundary.
#[derive(Clone)]
pub struct ProposalSnapshot {
    origin: Arc<()>,
    kv: Arc<HashMap<String, Arc<Value>>>,
    len: usize,
}
/// A retained tensor view deliberately does not expose Value's mutable methods.
pub struct ProposalTensorView<'a> {
    pub(crate) value: &'a Value,
}
impl ProposalTensorView<'_> {
    pub fn shape(&self) -> &[i64] {
        self.value.shape()
    }
    pub fn dtype(&self) -> DataType {
        self.value.dtype()
    }
    pub fn as_raw_bytes(&self) -> Result<&[u8]> {
        self.value.as_raw_bytes()
    }
}
impl ProposalSnapshot {
    pub fn shares_runner_origin(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.origin, &other.origin)
    }
    pub fn shares_cache_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.origin, &other.origin) && Arc::ptr_eq(&self.kv, &other.kv)
    }
    pub fn tensors(&self) -> impl Iterator<Item = (&str, ProposalTensorView<'_>)> {
        self.kv.iter().map(|(name, value)| {
            (
                name.as_str(),
                ProposalTensorView {
                    value: value.as_ref(),
                },
            )
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn payload_bytes(&self) -> Result<u64> {
        self.kv.values().try_fold(0u64, |total, value| {
            let bytes = u64::try_from(value.as_raw_bytes()?.len()).map_err(|_| {
                ModelIoError::InvalidArgument(
                    "proposal retained tensor bytes exceed the portable byte range; use a smaller cache"
                        .into(),
                )
            })?;
            total.checked_add(bytes).ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "proposal retained cache byte count overflows; restore a smaller prefix".into(),
                )
            })
        })
    }

    pub fn tensor(&self, name: &str) -> Option<ProposalTensorView<'_>> {
        self.kv.get(name).map(|value| ProposalTensorView {
            value: value.as_ref(),
        })
    }
}

/// Mask and position ports are optional, even for heads with past tensors.
pub(crate) struct StepInputs<'a> {
    pub(crate) total: usize,
    mask: Option<(&'a str, Value)>,
    positions: Option<(&'a str, Value)>,
    kv: Vec<(String, Arc<Value>)>,
}
impl StepInputs<'_> {
    pub(crate) fn extend<'a>(&'a self, inputs: &mut Vec<(&'a str, &'a Value)>) {
        for (name, value) in self.mask.iter().chain(self.positions.iter()) {
            inputs.push((*name, value));
        }
        inputs.extend(
            self.kv
                .iter()
                .map(|(name, value)| (name.as_str(), value.as_ref())),
        );
    }
}

/// One admitted graph and one independent cursor. The binding type determines
/// which input and output contracts are available for each forward pass.
pub struct ProposalSession<'a, H> {
    pub(crate) head: H,
    pub(crate) session: Box<dyn ProposerGraphExecution + 'a>,
    mode: ProposalCacheMode,
    pub(crate) batch_size: i64,
    pub(crate) kv_pairs: Vec<CachePair>,
    kv_len: usize,
    current_kv: Arc<HashMap<String, Arc<Value>>>,
    empty_kv: Arc<HashMap<String, Arc<Value>>>,
    origin: Arc<()>,
}
impl<'a, H> ProposalSession<'a, H> {
    pub(crate) fn bind(
        session: Box<dyn ProposerGraphExecution + 'a>,
        head: H,
        mode: ProposalCacheMode,
        batch_size: i64,
        kv_pairs: Vec<CachePair>,
    ) -> Self {
        let empty_kv = Arc::new(HashMap::new());
        Self {
            session,
            head,
            mode,
            batch_size,
            kv_pairs,
            current_kv: empty_kv.clone(),
            empty_kv,
            origin: Arc::new(()),
            kv_len: 0,
        }
    }
    /// Call only after validating all non-cache outputs. Failed forwards
    /// must leave both the previous cache and its cursor intact.
    pub(crate) fn commit_cache(
        &mut self,
        total: usize,
        next: HashMap<String, Arc<Value>>,
    ) -> Result<()> {
        if self.mode == ProposalCacheMode::GrowCache {
            let candidate = self.import_past(total, next)?;
            self.current_kv = candidate.kv;
            self.kv_len = candidate.len;
        }
        Ok(())
    }
    /// Recognize the exact declared cache binding already owned by this runner.
    pub fn owns_cache_binding(&self, input: &str, output: &str, axis: usize) -> bool {
        self.kv_pairs
            .iter()
            .any(|pair| pair.past == input && pair.present == output && pair.seq_axis == axis)
    }
    /// Actual configured batch rows used by this head runner.
    pub fn batch_size(&self) -> i64 {
        self.batch_size
    }
    /// Exact loaded graph contracts for explicitly declared recurrence bindings.
    pub fn input_metadata(&self) -> &[TensorInfo] {
        self.session.inputs()
    }
    /// Exact loaded output contracts, including explicit recurrent outputs.
    pub fn output_metadata(&self) -> &[TensorInfo] {
        self.session.outputs()
    }

    /// Selected draft-cache strategy.
    pub fn mode(&self) -> ProposalCacheMode {
        self.mode
    }

    /// Share immutable cache backing; this does not capture graph kernels.
    /// Native retained owners must retain the admission for this exact map.
    pub fn snapshot_past(&self) -> ProposalSnapshot {
        ProposalSnapshot {
            origin: Arc::clone(&self.origin),
            kv: Arc::clone(&self.current_kv),
            len: self.kv_len,
        }
    }

    /// Validate before modifying live state, using each declared cache port's
    /// actual dtype, rank and sequence axis rather than a fixed layout.
    pub fn validate_past(&self, snapshot: &ProposalSnapshot) -> Result<()> {
        if !Arc::ptr_eq(&self.origin, &snapshot.origin) {
            return Err(ModelIoError::InvalidArgument("proposal cache belongs to another loaded head/provider; restore through its original runner or a complete validated portable import".into()));
        }
        if self.mode == ProposalCacheMode::HiddenThreaded && snapshot.len != 0 {
            return Err(ModelIoError::InvalidArgument("proposal hidden-threaded cache has a nonzero retained cursor; restore its complete hidden/graph boundary instead".into()));
        }
        let expected = if snapshot.len == 0 || self.mode == ProposalCacheMode::HiddenThreaded {
            0
        } else {
            self.kv_pairs.len()
        };
        if snapshot.kv.len() != expected {
            return Err(ModelIoError::InvalidArgument("proposal cache inventory differs from its materialized cursor; restore a complete cache boundary".into()));
        }
        let len = i64::try_from(snapshot.len).map_err(|_| {
            ModelIoError::InvalidArgument(
                "proposal cache cursor exceeds signed tensor dimensions; restore a smaller prefix"
                    .into(),
            )
        })?;
        for pair in &self.kv_pairs {
            if snapshot.len == 0 {
                continue;
            }
            let value = snapshot.kv.get(&pair.past).ok_or_else(|| ModelIoError::InvalidArgument(format!("proposal retained cache is missing declared tensor '{}'; restore the complete inventory", pair.past)))?;
            if value.dtype() != pair.input.dtype
                || value.shape().len() != pair.input.shape.len()
                || value.shape().get(pair.seq_axis) != Some(&len)
                || pair.input.shape.iter().enumerate().any(|(axis, &dim)| {
                    axis != pair.seq_axis && dim >= 0 && value.shape()[axis] != dim
                })
            {
                return Err(ModelIoError::InvalidArgument(format!(
                    "proposal cache '{}' shape/dtype/cursor differs from its declared head port; restore an intact boundary",
                    pair.past
                )));
            }
        }
        Ok(())
    }

    /// Exact loaded bindings for portable preflight; callers must not infer
    /// sequence axes or tensor names from naming conventions at import time.
    pub fn cache_inputs(&self) -> impl Iterator<Item = (&str, DataType, &[i64], usize)> {
        self.kv_pairs.iter().map(|pair| {
            (
                pair.past.as_str(),
                pair.input.dtype,
                pair.input.shape.as_slice(),
                pair.seq_axis,
            )
        })
    }
    /// Build a detached, validated same-runner snapshot without installing it.
    /// The caller retains admission for the map/Value descriptors; each Value
    /// must retain its actual immutable payload owner independently.
    pub fn import_past(
        &self,
        len: usize,
        tensors: HashMap<String, Arc<Value>>,
    ) -> Result<ProposalSnapshot> {
        let snapshot = ProposalSnapshot {
            origin: Arc::clone(&self.origin),
            kv: Arc::new(tensors),
            len,
        };
        self.validate_past(&snapshot)?;
        Ok(snapshot)
    }
    /// Same-runner restoration shares the original immutable map and Values.
    pub fn restore_past(&mut self, snapshot: &ProposalSnapshot) -> Result<()> {
        self.validate_past(snapshot)?;
        self.current_kv = Arc::clone(&snapshot.kv);
        self.kv_len = snapshot.len;
        Ok(())
    }

    /// Current head KV length (always 0 in [`ProposalCacheMode::HiddenThreaded`]).
    pub fn past_len(&self) -> usize {
        self.kv_len
    }

    /// Drop head KV state and reset the cursor.
    pub fn reset(&mut self) {
        self.current_kv = Arc::clone(&self.empty_kv);
        self.kv_len = 0;
    }

    /// Rewind the head cache to `target_len` (verify/reject support).
    ///
    /// Only meaningful for [`ProposalCacheMode::GrowCache`]; in
    /// [`ProposalCacheMode::HiddenThreaded`] the cache is empty so this only
    /// validates `target_len == 0`.
    pub fn rewind(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.kv_len {
            return Err(ModelIoError::InvalidArgument(format!(
                "cannot rewind proposal cache from {} to larger length {}",
                self.kv_len, target_len
            )));
        }
        if target_len == self.kv_len {
            return Ok(());
        }
        if target_len == 0 {
            self.reset();
            return Ok(());
        }
        let mut rewound = HashMap::with_capacity(self.current_kv.len());
        for pair in &self.kv_pairs {
            let value = self.current_kv.get(&pair.past).ok_or_else(|| {
                ModelIoError::InvalidArgument(format!("missing proposal KV tensor '{}'", pair.past))
            })?;
            let mut shape = value.shape().to_vec();
            shape[pair.seq_axis] = i64::try_from(target_len)
                .map_err(|_| ModelIoError::InvalidArgument("rewind length exceeds i64".into()))?;
            let prefix_is_contiguous = shape.iter().take(pair.seq_axis).all(|&dim| dim == 1);
            if !prefix_is_contiguous {
                return Err(ModelIoError::InvalidArgument(
                    "proposal KV rewind requires a leading batch of 1".into(),
                ));
            }
            rewound.insert(
                pair.past.clone(),
                Arc::new(Value::alias_with_shape(Arc::clone(value), &shape)?),
            );
        }
        self.current_kv = Arc::new(rewound);
        self.kv_len = target_len;
        Ok(())
    }

    /// Construct a separate provider-bound capsule without mutating the live head.
    /// The caller admits all tensor and map storage before entering this method.
    pub fn import_past_snapshot(
        &self,
        len: usize,
        tensors: Vec<(String, Value)>,
    ) -> Result<ProposalSnapshot> {
        let mut kv = HashMap::new();
        kv.try_reserve(tensors.len()).map_err(|error| ModelIoError::InvalidArgument(format!("proposal imported cache map allocation failed after admission: {error}; release Host headroom or restore a smaller frame")))?;
        for (name, value) in tensors {
            if !self.kv_pairs.iter().any(|pair| pair.past == name) || kv.contains_key(&name) {
                return Err(ModelIoError::InvalidArgument(format!(
                    "proposal imported cache '{name}' is undeclared or duplicated; restore the original complete cache inventory"
                )));
            }
            kv.insert(name, Arc::new(value));
        }
        self.import_past(len, kv)
    }
    pub(crate) fn step_inputs<'p>(
        &self,
        rows: usize,
        start: i64,
        mask_port: Option<&'p str>,
        position_port: Option<&'p str>,
    ) -> Result<StepInputs<'p>> {
        let overflow = || {
            ModelIoError::InvalidArgument(format!(
                "proposal extent exceeds the addressable range for {} previous rows, {rows} new rows and position {start}, shorten the sequence or correct the position",
                self.kv_len
            ))
        };
        let total = self.kv_len.checked_add(rows).ok_or_else(overflow)?;
        let width = i64::try_from(rows).map_err(|_| overflow())?;
        let end = i64::try_from(total).map_err(|_| overflow())?;
        let batch = usize::try_from(self.batch_size).map_err(|_| overflow())?;
        start.checked_add(width - 1).ok_or_else(overflow)?;
        let allocate = |columns: usize| -> Result<Vec<i64>> {
            let mut data = Vec::new();
            data.try_reserve_exact(batch.checked_mul(columns).ok_or_else(overflow)?)
                .map_err(|err|ModelIoError::InvalidArgument(format!("cannot allocate proposal input [{batch}, {columns}]: {err}, shorten the sequence")))?;
            Ok(data)
        };
        let mask = if let Some(port) = mask_port {
            let mut data = allocate(total)?;
            data.resize(batch * total, 1);
            Some((port, Value::from_slice_i64(&data, &[self.batch_size, end])?))
        } else {
            None
        };
        let positions = if let Some(port) = position_port {
            let mut data = allocate(rows)?;
            for _ in 0..batch {
                data.extend((0..width).map(|i| start + i));
            }
            Some((
                port,
                Value::from_slice_i64(&data, &[self.batch_size, width])?,
            ))
        } else {
            None
        };
        Ok(StepInputs {
            total,
            mask,
            positions,
            kv: self.kv_inputs()?,
        })
    }
    fn kv_inputs(&self) -> Result<Vec<(String, Arc<Value>)>> {
        let mut inputs = Vec::with_capacity(self.kv_pairs.len());
        for pair in &self.kv_pairs {
            let value = if self.mode == ProposalCacheMode::GrowCache
                && let Some(value) = self.current_kv.get(&pair.past)
            {
                Arc::clone(value)
            } else {
                Arc::new(empty_past_value(
                    &pair.input,
                    pair.seq_axis,
                    self.batch_size,
                )?)
            };
            inputs.push((pair.past.clone(), value));
        }
        Ok(inputs)
    }
}

fn empty_past_value(info: &TensorInfo, seq_axis: usize, batch_size: i64) -> Result<Value> {
    let mut shape = Vec::with_capacity(info.shape.len());
    for (axis, &dim) in info.shape.iter().enumerate() {
        let value = if axis == 0 {
            batch_size
        } else if axis == seq_axis {
            0
        } else if dim > 0 {
            dim
        } else {
            return Err(ModelIoError::InvalidArgument(format!(
                "cannot infer static dimension {axis} for empty proposal KV input '{}'",
                info.name
            )));
        };
        shape.push(value);
    }
    Value::empty(&shape, info.dtype)
}
