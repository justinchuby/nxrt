//! Transfer an explicitly declared live prefix into a resized Host tensor.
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
    /// Preserve [0, live) on the resized axis, independently for every outer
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
                "Host resize source for {slot:?} needs completed contiguous storage, {e}"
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
                .is_some_and(|(&a, &b)| a != b && live <= a.min(b))
            || old
                .iter()
                .zip(new)
                .enumerate()
                .any(|(i, (a, b))| i != axis && a != b)
        {
            return Err(rejected(format!(
                "cannot resize state {slot:?} from {dtype:?} {old:?} to {:?} {new:?} at axis {axis} with {live} live rows. Change only that axis, keep the same byte-addressable type and fit the live prefix in both profiles",
                seed.dtype
            )));
        }
        let overflow = || {
            rejected(format!(
                "resize geometry for {slot:?} exceeds addressable bytes, reduce the requested profile"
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
                    "resize {side} for {slot:?} needs {expected} bytes, supply backing matching the declared shape"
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

    /// A strided prefix can span more bytes than a smaller destination.
    /// Repack it in the same allocation after the transfer completes.
    pub(super) fn workspace_bytes(&self) -> usize {
        self.destination_bytes().max(self.readback_bytes())
    }

    pub(super) fn write(
        &self,
        source: PrefixSource<'_>,
        seed: &[u8],
        target: &mut [u8],
    ) -> std::io::Result<()> {
        let valid = match source {
            PrefixSource::Borrowed(bytes) => {
                bytes.len() == self.outer * self.source_stride
                    && target.len() == self.destination_bytes()
            }
            PrefixSource::Staged(len) => {
                len == self.readback_bytes() && target.len() == self.workspace_bytes()
            }
        };
        if !valid || seed.len() != self.destination_bytes() {
            return Err(std::io::Error::other(
                "prefix backing changed after preflight, rebuild the resize plan",
            ));
        }
        if self.live_stride == 0 {
            target.copy_from_slice(seed);
            return Ok(());
        }
        // Move towards lower addresses front to back, and towards higher
        // addresses back to front. Padding must not overwrite an unread row.
        for step in 0..self.outer {
            let i = if self.target_stride < self.source_stride {
                step
            } else {
                self.outer - 1 - step
            };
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
pub struct PrefixResize<'a> {
    pub slot: &'a str,
    pub axis: usize,
    pub live: usize,
    pub initializer: &'a Tensor,
}

/// Payload counts for one migration, excluding the graph's own outputs,
/// workspace and the already existing initializers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResizeCost {
    /// Contiguous Device traffic, including any gaps between live rows.
    pub readback_bytes: usize,
    /// Extra space beyond final inputs for strided Device reads. Each
    /// allocation stays live through the first Host forward.
    pub readback_overhead_bytes: usize,
    /// Source payload retained in the new allocation, excluding padding.
    pub copied_bytes: usize,
    pub initialized_bytes: usize,
    pub borrowed_bytes: usize,
}

/// Prepared, private transition. The target reads unchanged slots directly
/// from the old immutable bundle. Dropping the plan has no side effects.
pub struct FeedbackResize<'a> {
    session: &'a mut FeedbackSession,
    base: &'a TensorState,
    profile: InputProfile<'a>,
}

pub(super) struct InputProfile<'a> {
    pub(super) changes: Vec<Option<PrefixFill<'a>>>,
    pub(super) cost: ResizeCost,
}

// Planning needs only validated geometry. The selected source determines
// whether an unchanged field can be borrowed or needs a final Host input.
pub(super) trait ProfileSource {
    const DEVICE: bool;
    fn spec(&self) -> &super::TensorStateSpec;
    fn geometry(&self, index: usize) -> (&[usize], usize);
}

impl ProfileSource for TensorState {
    const DEVICE: bool = false;
    fn spec(&self) -> &super::TensorStateSpec {
        &self.spec
    }
    fn geometry(&self, index: usize) -> (&[usize], usize) {
        let value = &self.values[index];
        (&value.shape, value.as_bytes().len())
    }
}

impl FeedbackSession {
    /// Check every slot against this executor before allocating any state.
    /// An AtMost extent permits a shape, but only an explicit prefix declaration
    /// permits replacing padding. The scheduler chooses the destination.
    pub fn plan_resize<'a>(
        &'a mut self,
        base: &'a TensorState,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<FeedbackResize<'a>> {
        if prefixes.is_empty() {
            return Err(rejected(
                "no resized slots supplied, use ordinary feedback staging for matching profiles"
                    .into(),
            ));
        }
        let profile = self.plan_profile(base, prefixes)?;
        Ok(FeedbackResize {
            session: self,
            base,
            profile,
        })
    }

    // Moving a writer can also use the existing profile with no new storage.
    pub(super) fn plan_profile<'a, S: ProfileSource>(
        &self,
        base: &S,
        prefixes: &[PrefixResize<'a>],
    ) -> Result<InputProfile<'a>> {
        if !Arc::ptr_eq(&self.spec.0, &base.spec().0) {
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
                    "duplicate resize for {:?}, specify each changing slot once",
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
            let (shape, bytes) = base.geometry(i);
            changes[i] = Some(PrefixFill::plan(
                prefix.slot,
                self.spec.0.slots[i].dtype,
                shape,
                bytes,
                prefix.initializer,
                prefix.axis,
                prefix.live,
            )?);
        }
        let mut cost = ResizeCost::default();
        let add = |sum: &mut usize, n| -> Result<()> {
            *sum = sum.checked_add(n).ok_or_else(|| {
                rejected("feedback resize byte count overflows, reduce the target profile".into())
            })?;
            Ok(())
        };
        self.check_slot_profiles(|i| match changes.get(i).and_then(Option::as_ref) {
            Some(fill) => &fill.seed.shape,
            None => base.geometry(i).0,
        })?;
        for i in 0..self.inputs.len() {
            if let Some(fill) = changes.get(i).and_then(Option::as_ref) {
                add(&mut cost.copied_bytes, fill.copied_bytes())?;
                add(
                    &mut cost.initialized_bytes,
                    fill.destination_bytes() - fill.copied_bytes(),
                )?;
                if S::DEVICE {
                    add(&mut cost.readback_bytes, fill.readback_bytes())?;
                    add(
                        &mut cost.readback_overhead_bytes,
                        fill.workspace_bytes() - fill.destination_bytes(),
                    )?;
                }
            } else {
                let bytes = base.geometry(i).1;
                if S::DEVICE {
                    add(&mut cost.copied_bytes, bytes)?;
                    add(&mut cost.readback_bytes, bytes)?;
                } else {
                    add(&mut cost.borrowed_bytes, bytes)?;
                }
            }
        }
        Ok(InputProfile { changes, cost })
    }
}

impl FeedbackResize<'_> {
    pub fn cost(&self) -> ResizeCost {
        self.profile.cost
    }

    /// Run the first destination step with private inputs. Publish its
    /// successor with the same outer ticket as any other coupled work.
    /// No padded intermediate becomes visible, even on a failed first step.
    pub fn stage<'a>(
        self,
        inputs: impl Into<StateInputs<'a>>,
        destination_byte_limit: usize,
    ) -> Result<StagedFeedback> {
        self.profile.admit(destination_byte_limit)?;
        let result = self
            .profile
            .evaluate_host(self.session, self.base, inputs.into())?;
        self.session.collect_feedback(result)
    }
}

impl InputProfile<'_> {
    pub(super) fn destination_bytes(&self) -> Result<usize> {
        self.cost
            .copied_bytes
            .checked_add(self.cost.initialized_bytes)
            .and_then(|bytes| bytes.checked_add(self.cost.readback_overhead_bytes))
            .ok_or_else(|| {
                rejected("resize payload overflow, reduce the destination profile".into())
            })
    }

    pub(super) fn admit(&self, destination_byte_limit: usize) -> Result<()> {
        let required = self.destination_bytes()?;
        if required > destination_byte_limit {
            return Err(rejected(format!(
                "feedback transition needs {required} destination bytes, raise the limit from {destination_byte_limit} or select a smaller profile"
            )));
        }
        Ok(())
    }

    pub(super) fn evaluate_host(
        self,
        session: &mut FeedbackSession,
        base: &TensorState,
        inputs: StateInputs<'_>,
    ) -> Result<Vec<Tensor>> {
        if self.changes.is_empty() {
            return session.evaluate(base, inputs);
        }
        let allocator = session.program.session().host_tensor_allocator()?;
        let grown = self
            .changes
            .into_iter()
            .zip(&base.values)
            .map(|(change, source)| {
                change
                    .map(|fill| HostPrefixCopy { source, fill }.materialize(&allocator))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        session.evaluate_slots(inputs, |i| grown[i].as_ref().unwrap_or(&base.values[i]))
    }
}
