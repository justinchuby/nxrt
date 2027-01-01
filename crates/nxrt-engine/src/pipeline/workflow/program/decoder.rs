//! Request-scoped V3 binding for a fused Native decoder transition.
//! The participant owns KV, logits, policy and rollback. Only the accepted
//! token IDs and continuation predicate cross the program boundary.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecoderDispatch {
    /// Interpret the inlined body without loop optimizations.
    Inline,
    /// Expand the local function, then interpret its body.
    Reference,
    /// Use structural specialization after expansion.
    #[default]
    Specialize,
}

pub(crate) enum Action<'a> {
    Stage(&'a mut BlockOutput),
    Publish(&'a Tensor),
}
pub(crate) struct BlockOutput {
    pub more: bool,
    pub tokens: Vec<i64>,
}

pub(super) trait Participant {
    fn stage(&mut self, allocator: &HostTensorAllocator) -> Result<(Tensor, Tensor)>;
    fn publish(&mut self, value: &Tensor) -> Result<()>;
}

struct Driver<F> {
    width: usize,
    step: F,
}
impl<F: FnMut(Action<'_>) -> Result<()>> Participant for Driver<F> {
    fn stage(&mut self, allocator: &HostTensorAllocator) -> Result<(Tensor, Tensor)> {
        let mut out = BlockOutput {
            more: false,
            tokens: Vec::new(),
        };
        out.tokens.try_reserve_exact(self.width)?;
        (self.step)(Action::Stage(&mut out))?;
        ensure!(
            out.tokens.len() <= self.width && (!out.more || !out.tokens.is_empty()),
            "decoder exceeded its admitted block width or made no progress"
        );
        out.tokens.resize(self.width, -1);
        Ok((
            allocator.from_raw(DataType::Bool, vec![], &[u8::from(out.more)])?,
            allocator.from_i64(&[self.width], &out.tokens)?,
        ))
    }
    fn publish(&mut self, value: &Tensor) -> Result<()> {
        (self.step)(Action::Publish(value))
    }
}

use nxrt_mobius::assembly::program::DecoderTransition;
struct Contract(DecoderTransition);
impl Environment for Contract {
    fn host(&self, key: &str, id: &str, params: &Parameters) -> Outcome<Signature> {
        if key != "transition" || id != self.0.contract() || !params.is_empty() {
            return Err(Issue::Invalid(format!(
                "expected a parameter-free transition bound to {}",
                self.0.contract()
            )));
        }
        Ok(self.0.signature())
    }
}

pub(crate) fn run(
    dispatch: DecoderDispatch,
    allocator: HostTensorAllocator,
    limit: usize,
    speculative_width: Option<usize>,
    step: impl FnMut(Action<'_>) -> Result<()>,
) -> Result<()> {
    let transition = match speculative_width {
        None => DecoderTransition::Token,
        Some(capacity) => DecoderTransition::Linear {
            capacity: std::num::NonZeroUsize::new(capacity.min(limit.max(1)))
                .context("linear verification needs positive token capacity")?,
        },
    };
    let width = transition.capacity();
    let resolved = transition
        .declaration(dispatch == DecoderDispatch::Inline)?
        .resolve(&Contract(transition))?;
    let plan = resolved.program("generate")?;
    let doc = resolved.declaration().document();
    let mut state = state::Stateful::bind(doc, Names::new(), Names::new(), &allocator)?;
    let mut driver = Driver { width, step };
    let budget = Budget {
        instructions: limit
            .checked_mul(3)
            .and_then(|n| n.checked_add(1))
            .context("decoder instruction budget overflow")?,
        events: limit,
        bytes: width
            .checked_mul(8)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(limit))
            .and_then(|n| n.checked_add(9))
            .context("decoder tensor budget overflow")?,
    };
    let mut frame = execute::Frame::new(
        plan,
        &allocator,
        &[None],
        &mut [],
        &mut state,
        budget,
        &|| false,
    );
    frame.decoder = Some(&mut driver);
    frame.strategy = match dispatch {
        DecoderDispatch::Inline | DecoderDispatch::Reference => Strategy::Reference,
        DecoderDispatch::Specialize => Strategy::Specialize,
    };
    let inputs = Names::from([(
        "limit".into(),
        allocator.from_i64(&[], &[i64::try_from(limit)?])?,
    )]);
    let _span = match dispatch {
        DecoderDispatch::Inline => nxrt_tracer::prof_span!("v3.decoder.inline"),
        DecoderDispatch::Reference => nxrt_tracer::prof_span!("v3.decoder.reference"),
        DecoderDispatch::Specialize => nxrt_tracer::prof_span!("v3.decoder.specialize"),
    };
    frame.run(&doc.programs["generate"], None, inputs)?;
    Ok(())
}

/// Compare a V3 event with the exact staged IDs before any publication.
/// Linear verification pads unused lanes with -1, outside the token domain.
pub(crate) fn verify(value: &Tensor, ids: impl ExactSizeIterator<Item = i64>) -> Result<()> {
    let bytes = value.try_as_host_bytes()?;
    let lanes = bytes.chunks_exact(8);
    ensure!(
        value.dtype == DataType::Int64
            && lanes.remainder().is_empty()
            && lanes.len() >= ids.len()
            && lanes
                .zip(ids.chain(std::iter::repeat(-1)))
                .all(|(word, id)| word == id.to_ne_bytes()),
        "V3 emitted a different token block; abort before committing decoder history"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_loop_controls_publication_and_rejects_bad_progress() -> Result<()> {
        use DecoderDispatch::*;
        for dispatch in [Inline, Reference, Specialize] {
            let mut calls = 0;
            let mut emitted = vec![];
            run(
                dispatch,
                HostTensorAllocator::standalone(),
                5,
                Some(3),
                |action| {
                    match action {
                        Action::Stage(output) => {
                            calls += 1;
                            output.more = calls == 1;
                            output.tokens.extend(if output.more {
                                &[1, 2, 3][..]
                            } else {
                                &[4][..]
                            });
                        }
                        Action::Publish(t) => emitted.push(t.to_vec_i64()),
                    }
                    Ok(())
                },
            )?;
            assert_eq!(calls, 2);
            assert_eq!(emitted, [vec![1, 2, 3], vec![4, -1, -1]]);
            run(dispatch, HostTensorAllocator::standalone(), 0, None, |_| {
                bail!("zero limit reached the decoder")
            })?;
            for tokens in [vec![], vec![1, 2]] {
                let failure = run(
                    dispatch,
                    HostTensorAllocator::standalone(),
                    3,
                    None,
                    |action| {
                        let Action::Stage(output) = action else {
                            panic!("invalid step published")
                        };
                        output.more = true;
                        output.tokens = tokens.clone();
                        Ok(())
                    },
                )
                .unwrap_err();
                assert!(failure.to_string().contains("block width"), "{failure}");
            }
        }
        Ok(())
    }
}
