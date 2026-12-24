//! Admission of one logical input shared across graph sessions.
use super::{InvocationSession, KvOwner, KvRequirements, Result, StateValue, rejected};

/// Intersection of the graph constraints on one immutable value. An empty
/// initializer needs at least one entrypoint that can consume empty history.
/// Other entrypoints still enforce nonempty history when actually invoked.
pub struct SharedStateInput {
    owner: KvOwner,
    requirements: KvRequirements,
}

impl InvocationSession {
    pub fn shared_state_input(&self, input: &str) -> Result<SharedStateInput> {
        let (_, requirements, owner) = self.state_input(input)?;
        Ok(SharedStateInput {
            owner: owner.clone(),
            requirements,
        })
    }
}

impl SharedStateInput {
    pub fn intersect(self, other: Self) -> Result<Self> {
        if !self.owner.same_owner(&other.owner) {
            return Err(rejected(
                "different state owners, bind both inputs to the same owner".into(),
            ));
        }
        fn axis(name: &str, a: Option<usize>, b: Option<usize>) -> Result<Option<usize>> {
            if let (Some(x), Some(y)) = (a, b)
                && x != y
            {
                return Err(rejected(format!(
                    "incompatible shared state {name} dimensions {x} and {y}, bind separate slots"
                )));
            }
            Ok(a.or(b))
        }
        let (a, b) = (self.requirements, other.requirements);
        Ok(Self {
            owner: self.owner,
            requirements: KvRequirements {
                batch: axis("batch", a.batch, b.batch)?,
                heads: axis("heads", a.heads, b.heads)?,
                key_width: axis("key_width", a.key_width, b.key_width)?,
                value_width: axis("value_width", a.value_width, b.value_width)?,
                reads_input: a.reads_input && b.reads_input,
            },
        })
    }

    /// Check initializer compatibility without copying or exporting data.
    pub fn validate(&self, value: &StateValue) -> Result<()> {
        if !self.owner.owns(value) || !self.requirements.accepts(value.history()) {
            return Err(rejected(format!(
                "expected a state value from the shared owner satisfying {:?}, got {:?}",
                self.requirements,
                value.history()
            )));
        }
        Ok(())
    }

    /// Import one pair that must satisfy all consumers of this shared slot.
    pub fn initial(&self, name: &str, pair: [crate::Tensor; 2]) -> Result<StateValue> {
        let r = self.requirements;
        let owner = &self.owner;
        let ([batch, heads, length, key_width], [_, _, _, value_width]) =
            (pair[0].shape.as_slice(), pair[1].shape.as_slice())
        else {
            return Err(rejected(format!(
                "KVCache {name:?} requires rank-four key and value tensors, got {:?} and {:?}",
                pair[0].shape, pair[1].shape
            )));
        };
        let history = super::KvHistory {
            batch: *batch,
            heads: *heads,
            length: *length,
            key_width: *key_width,
            value_width: *value_width,
        };
        if !r.accepts(history) || history.length > owner.capacity().get() {
            return Err(rejected(format!(
                "KVCache {name:?} got {history:?}, supply {r:?} within capacity {}",
                owner.capacity()
            )));
        }
        owner.create(history, pair)
    }

    pub fn empty(&self) -> Result<StateValue> {
        let history = self.requirements.empty_history().ok_or_else(|| rejected(format!(
            "cannot infer an empty shared state for {:?}, require a caller-supplied initial value", self.requirements
        )))?;
        self.owner.empty(history)
    }
}
