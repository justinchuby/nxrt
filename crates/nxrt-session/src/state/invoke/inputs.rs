//! A run borrows only references. Retained bundle fields must cross
//! the explicit ownership boundary in Input::detach.
use super::*;
use crate::{HostTensorRef, RegionInputs};

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Tensor(&'a Tensor),
    Host(&'a HostTensorRef<'a>),
}

impl<'a> Input<'a> {
    pub(super) fn host(self) -> Result<crate::HostTensorRef<'a>> {
        Ok(match self {
            Self::Tensor(value) => value.borrow_host()?,
            Self::Host(value) => *value,
        })
    }

    pub(super) fn dtype(self) -> DataType {
        match self {
            Self::Tensor(t) => t.dtype,
            Self::Host(t) => t.dtype(),
        }
    }

    pub(super) fn shape(self) -> &'a [usize] {
        match self {
            Self::Tensor(t) => &t.shape,
            Self::Host(t) => t.shape(),
        }
    }

    pub(super) fn bytes(self) -> Result<&'a [u8]> {
        Ok(match self {
            Self::Tensor(t) => t.try_as_host_bytes()?,
            Self::Host(t) => t.try_as_bytes()?,
        })
    }

    pub(super) fn fp32(self, name: &str) -> Result<&'a [f32]> {
        match self {
            Self::Tensor(t) if t.dtype == DataType::Float32 => t.try_as_slice_f32(),
            Self::Tensor(_) => None,
            Self::Host(t) => {
                return t
                    .try_as_slice_f32()
                    .map_err(|e| rejected(format!("KV row {name:?}: {e}")));
            }
        }
        .ok_or_else(|| {
            rejected(format!(
                "KV row {name:?} requires aligned Host FP32 storage"
            ))
        })
    }

    pub(super) fn detach(self, provider: &crate::Provider) -> Result<Tensor> {
        Ok(match self {
            Self::Tensor(t) => t.try_clone()?,
            Self::Host(t) => crate::HostTensorAllocator::new(Arc::clone(provider))?.from_raw(
                t.dtype(),
                t.shape().to_vec(),
                t.try_as_bytes()?,
            )?,
        })
    }
}

impl<'a> StateInputs<'a> {
    pub(super) fn iter(self) -> impl ExactSizeIterator<Item = (&'a str, Input<'a>)> {
        let len = match self {
            Self::Tensors(ts) => ts.len(),
            Self::ScopedHost(ts) => ts.len(),
        };
        (0..len).map(move |index| match self {
            Self::Tensors(ts) => (ts[index].0, Input::Tensor(ts[index].1)),
            Self::ScopedHost(ts) => (ts[index].0, Input::Host(&ts[index].1)),
        })
    }

    pub(super) fn arguments(self, capacity: usize) -> Arguments<'a> {
        match self {
            Self::Tensors(_) => Arguments::Tensors(Vec::with_capacity(capacity)),
            Self::ScopedHost(_) => Arguments::Scoped(Vec::with_capacity(capacity)),
        }
    }
}

pub(super) struct Feeds<'a> {
    pub source: StateInputs<'a>,
    pub named: HashMap<&'a str, Option<Input<'a>>>,
}

// Preserve the selected binding mode through every tensor fragment, including
// mixed fragments with public inputs, computed values and immutable fields.
pub(super) enum Arguments<'a> {
    Tensors(Vec<(&'a str, &'a Tensor)>),
    Scoped(Vec<(&'a str, HostTensorRef<'a>)>),
}

impl<'a> Arguments<'a> {
    pub(super) fn push(&mut self, name: &'a str, value: Input<'a>) -> Result<()> {
        match (self, value) {
            (Self::Tensors(args), Input::Tensor(t)) => args.push((name, t)),
            (Self::Scoped(args), Input::Tensor(t)) => args.push((name, t.borrow_host()?)),
            (Self::Scoped(args), Input::Host(t)) => args.push((name, *t)),
            (Self::Tensors(_), Input::Host(_)) => unreachable!("binding mode fixed at admission"),
        }
        Ok(())
    }

    pub(super) fn state_inputs(&self) -> StateInputs<'_> {
        match self {
            Self::Tensors(args) => StateInputs::Tensors(args),
            Self::Scoped(args) => StateInputs::ScopedHost(args),
        }
    }

    pub(super) fn region(&self) -> RegionInputs<'_> {
        match self {
            Self::Tensors(args) => RegionInputs::Tensors(args),
            Self::Scoped(args) => RegionInputs::ScopedHost(args),
        }
    }
}
