//! Transfer an explicitly declared live prefix into a larger Host tensor.
//! Only the caller knows which rows are live and which padding is disposable.
use super::{
    FeedbackSession, Program, Result, StagedFeedback, StateInputs, Tensor, TensorState, rejected,
};
use crate::HostTensorAllocator;
use std::sync::Arc;

/// Checked physical copy for one contiguous, byte-addressable tensor.
/// This does not authorize a handoff. The caller must prove that the two
/// slots have the same meaning and that the destination seed is correct.
pub struct HostPrefixCopy<'a> {
    source: &'a Tensor,
    fill: PrefixFill<'a>,
}

// Source geometry comes from the validated logical slot. The actual bytes
// may be Host backing or a short-lived Device readback.
pub(super) struct PrefixFill<'a> {
    seed: &'a Tensor,
    outer: usize,
    live_stride: usize,
    source_stride: usize,
    target_stride: usize,
}

pub(super) enum PrefixSource<'a> {
    Borrowed(&'a [u8]),
    /// The original contiguous input occupies the first N bytes of the target.
    Staged(usize),
}

impl<'a> HostPrefixCopy<'a> {
    /// Preserve [0, live) on the growing axis, independently for every outer
    /// coordinate. All remaining elements come from the destination seed.
    pub fn plan(
        slot: &str,
        source: &'a Tensor,
        seed: &'a Tensor,
        axis: usize,
        live: usize,
    ) -> Result<Self> {
        let bytes = source.try_as_host_bytes().map_err(|e| {
            rejected(format!(
                "Host growth source for {slot:?} needs completed contiguous storage, {e}"
            ))
        })?;
        let fill = PrefixFill::plan(
            slot,
            source.dtype,
            &source.shape,
            bytes.len(),
            seed,
            axis,
            live,
        )?;
        Ok(Self { source, fill })
    }

    pub fn copied_bytes(&self) -> usize {
        self.fill.copied_bytes()
    }

    pub fn destination_bytes(&self) -> usize {
        self.fill.destination_bytes()
    }

    /// Allocate through the destination's Host authority. Never copy old padding.
    pub fn materialize(self, allocator: &HostTensorAllocator) -> Result<Tensor> {
        let source = self.source.try_as_host_bytes()?;
        let seed = self.fill.seed;
        Ok(allocator.fill(seed.dtype, seed.shape.clone(), |target| {
            self.fill.write(
                PrefixSource::Borrowed(source),
                seed.try_as_host_bytes()?,
                target,
            )?;
            Ok(())
        })?)
    }
}

impl<'a> PrefixFill<'a> {
    pub(super) fn plan(
        slot: &str,
        dtype: nxrt_ir::DataType,
        old: &[usize],
        source_bytes: usize,
        seed: &'a Tensor,
        axis: usize,
        live: usize,
    ) -> Result<Self> {
        let new = &seed.shape;
        if dtype != seed.dtype
            || dtype.byte_size() == 0
            || dtype.is_sub_byte()
            || old.len() != new.len()
            || !old
                .get(axis)
                .zip(new.get(axis))
                .is_some_and(|(&a, &b)| live <= a && a < b)
            || old
                .iter()
                .zip(new)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(rejected(format!(
                "cannot grow state {slot:?} from {dtype:?} {old:?} to {:?} {new:?} at axis {axis} with {live} live rows. Increase only that axis, keep the same byte-addressable type and supply a valid prefix",
                seed.dtype
            )));
        }
        let overflow = || {
            rejected(format!(
                "growth geometry for {slot:?} exceeds addressable bytes, reduce the requested profile"
            ))
        };
        let extent = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(overflow)
        };
        let outer = extent(&old[..axis])?;
        let row_bytes = extent(&old[axis + 1..])?
            .checked_mul(dtype.byte_size())
            .ok_or_else(overflow)?;
        let stride = |capacity: usize| capacity.checked_mul(row_bytes).ok_or_else(overflow);
        let source_stride = stride(old[axis])?;
        let target_stride = stride(new[axis])?;
        let seed_bytes = seed.try_as_host_bytes()?.len();
        for (side, actual, bytes) in [
            ("source", source_bytes, source_stride),
            ("initializer", seed_bytes, target_stride),
        ] {
            let expected = outer
                .checked_mul(bytes)
                .filter(|n| *n <= isize::MAX as usize)
                .ok_or_else(overflow)?;
            if actual != expected {
                return Err(rejected(format!(
                    "growth {side} for {slot:?} needs {expected} bytes, supply backing matching the declared shape"
                )));
            }
        }
        Ok(Self {
            seed,
            outer,
            live_stride: stride(live)?,
            source_stride,
            target_stride,
        })
    }

    pub(super) fn seed(&self) -> &'a Tensor {
        self.seed
    }
    pub(super) fn copied_bytes(&self) -> usize {
        self.outer * self.live_stride
    }
    /// Smallest contiguous read from byte zero covering every live span.
    /// Geometry was checked against the full source during planning.
    pub(super) fn readback_bytes(&self) -> usize {
        if self.outer == 0 || self.live_stride == 0 {
            0
        } else {
            (self.outer - 1) * self.source_stride + self.live_stride
        }
    }

    pub(super) fn destination_bytes(&self) -> usize {
        self.outer * self.target_stride
    }

    pub(super) fn write(
        &self,
        source: PrefixSource<'_>,
        seed: &[u8],
        target: &mut [u8],
    ) -> std::io::Result<()> {
        let valid = match source {
            PrefixSource::Borrowed(bytes) => bytes.len() == self.outer * self.source_stride,
            PrefixSource::Staged(len) => len == self.readback_bytes(),
        };
        if !valid
            || seed.len() != self.destination_bytes()
            || target.len() != self.destination_bytes()
        {
            return Err(std::io::Error::other(
                "prefix backing changed after preflight, rebuild the growth plan",
            ));
        }
        if self.live_stride == 0 {
            target.copy_from_slice(seed);
            return Ok(());
        }
        // Growth moves every span right or leaves it in place. Work from
        // the end so neither a move nor its padding destroys a later source.
        for i in (0..self.outer).rev() {
            let src = i * self.source_stride;
            let dst = i * self.target_stride;
            let live = src..src + self.live_stride;
            match source {
                PrefixSource::Borrowed(bytes) => {
                    target[dst..dst + self.live_stride].copy_from_slice(&bytes[live]);
                }
                PrefixSource::Staged(_) => target.copy_within(live, dst),
            }
            let padding = dst + self.live_stride..dst + self.target_stride;
            target[padding.clone()].copy_from_slice(&seed[padding]);
        }
        Ok(())
    }
}

/// A caller-authorized change of capacity for one logical feedback slot.
/// The initializer supplies the destination shape and every inactive element.
/// Use only for prefix storage. A wrapped ring needs explicit reordering first.
#[derive(Clone, Copy)]
pub struct PrefixGrowth<'a> {
    pub slot: &'a str,
    pub axis: usize,
    pub live: usize,
    pub initializer: &'a Tensor,
}

/// Payload counts for one migration, excluding the graph's own outputs,
/// workspace and the already existing initializers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrowthCost {
    pub copied_bytes: usize,
    pub initialized_bytes: usize,
    pub borrowed_bytes: usize,
}

/// Prepared, private transition. The target reads unchanged slots directly
/// from the old immutable bundle. Dropping the plan has no side effects.
pub struct FeedbackGrowth<'a> {
    session: &'a mut FeedbackSession,
    base: &'a TensorState,
    changes: Vec<Option<HostPrefixCopy<'a>>>,
    cost: GrowthCost,
}

impl FeedbackSession {
    /// Check every slot against this executor before allocating any state.
    /// An AtMost extent permits a shape, but only an explicit prefix declaration
    /// permits replacing padding. The scheduler chooses the destination.
    pub fn plan_growth<'a>(
        &'a mut self,
        base: &'a TensorState,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<FeedbackGrowth<'a>> {
        if prefixes.is_empty() {
            return Err(rejected(
                "no growing slots supplied, use ordinary feedback staging for matching profiles"
                    .into(),
            ));
        }
        self.plan_profile(base, prefixes)
    }

    // Moving a writer can also use the existing profile with no new storage.
    pub(super) fn plan_profile<'a>(
        &'a mut self,
        base: &'a TensorState,
        prefixes: &[PrefixGrowth<'a>],
    ) -> Result<FeedbackGrowth<'a>> {
        if !Arc::ptr_eq(&self.spec.0, &base.spec.0) {
            return Err(rejected(
                "foreign feedback source, bind both executors with the same TensorStateSpec".into(),
            ));
        }
        let mut changes = Vec::new();
        if !prefixes.is_empty() {
            changes.resize_with(self.inputs.len(), || None);
        }
        for prefix in prefixes {
            let i = self.spec.index(prefix.slot)?;
            if changes[i].is_some() {
                return Err(rejected(format!(
                    "duplicate growth for {:?}, specify each changing slot once",
                    prefix.slot
                )));
            }
            if let Program::Guarded(session) = &self.program
                && session.plan.imports_history(&self.inputs[i].0.name)
            {
                return Err(rejected(format!(
                    "guarded history {:?} uses its full extent as live data, run with the original unpadded history",
                    prefix.slot
                )));
            }
            self.spec.0.slots[i].check(prefix.initializer)?;
            changes[i] = Some(HostPrefixCopy::plan(
                prefix.slot,
                &base.values[i],
                prefix.initializer,
                prefix.axis,
                prefix.live,
            )?);
        }
        let mut cost = GrowthCost::default();
        let add = |sum: &mut usize, n| -> Result<()> {
            *sum = sum.checked_add(n).ok_or_else(|| {
                rejected("feedback growth byte count overflows, reduce the target profile".into())
            })?;
            Ok(())
        };
        self.check_slot_profiles(|i| match changes.get(i).and_then(Option::as_ref) {
            Some(copy) => copy.fill.seed,
            None => &base.values[i],
        })?;
        for (i, value) in base.values.iter().enumerate() {
            if let Some(copy) = changes.get(i).and_then(Option::as_ref) {
                add(&mut cost.copied_bytes, copy.copied_bytes())?;
                add(
                    &mut cost.initialized_bytes,
                    copy.destination_bytes() - copy.copied_bytes(),
                )?;
            } else {
                add(&mut cost.borrowed_bytes, value.try_as_host_bytes()?.len())?;
            }
        }
        Ok(FeedbackGrowth {
            session: self,
            base,
            changes,
            cost,
        })
    }
}

impl<'s> FeedbackGrowth<'s> {
    pub fn cost(&self) -> GrowthCost {
        self.cost
    }

    /// Run the first destination step with private inputs. Publish its
    /// successor with the same outer ticket as any other coupled work.
    /// No padded intermediate becomes visible, even on a failed first step.
    pub fn stage<'a>(
        self,
        inputs: impl Into<StateInputs<'a>>,
        destination_byte_limit: usize,
    ) -> Result<StagedFeedback> {
        let (session, result) = self.evaluate(inputs.into(), destination_byte_limit)?;
        session.collect_feedback(result)
    }

    pub(super) fn evaluate(
        self,
        inputs: StateInputs<'_>,
        destination_byte_limit: usize,
    ) -> Result<(&'s FeedbackSession, Vec<Tensor>)> {
        if self.changes.is_empty() {
            let result = self.session.evaluate(self.base, inputs)?;
            return Ok((self.session, result));
        }
        let required = self
            .cost
            .copied_bytes
            .checked_add(self.cost.initialized_bytes)
            .ok_or_else(|| {
                rejected("growth payload overflow, reduce the destination profile".into())
            })?;
        if required > destination_byte_limit {
            return Err(rejected(format!(
                "feedback growth needs {required} destination bytes, raise the limit from {destination_byte_limit} or select a smaller profile"
            )));
        }
        let allocator = self.session.program.session().host_tensor_allocator()?;
        let grown = self
            .changes
            .into_iter()
            .map(|change| change.map(|p| p.materialize(&allocator)).transpose())
            .collect::<Result<Vec<_>>>()?;
        let result = self.session.evaluate_slots(inputs, |i| {
            grown[i].as_ref().unwrap_or(&self.base.values[i])
        })?;
        Ok((self.session, result))
    }
}
