//! Admission of one logical input shared across graph sessions.
use super::{InvocationSession, KvHistory, KvOwner, KvRequirements, Result, StateValue, rejected};
use nxrt_ir::state::KvEmptyError;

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
        let requirements = self
            .requirements
            .shared_with(other.requirements)
            .map_err(|reason| rejected(format!("{reason}, bind separate slots")))?;
        Ok(Self {
            owner: self.owner,
            requirements,
        })
    }

    /// Inspect the combined logical constraints without importing or allocating.
    pub fn requirements(&self) -> KvRequirements {
        self.requirements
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
        self.create_empty("shared input", None)
    }

    /// Supply dynamic dimensions after intersecting all consuming sessions.
    pub fn empty_with(&self, history: KvHistory) -> Result<StateValue> {
        self.create_empty("shared input", Some(history))
    }

    pub(super) fn create_empty(
        &self,
        name: &str,
        supplied: Option<KvHistory>,
    ) -> Result<StateValue> {
        let r = self.requirements;
        let history = match supplied {
            None => r.empty_history().map_err(|why| {
                let remedy = match why {
                    KvEmptyError::NeedsRows => "import a nonempty pair via initial()",
                    KvEmptyError::NeedsDimensions => {
                        "supply missing dimensions via empty_with() or import history via initial()"
                    }
                };
                rejected(format!(
                    "cannot initialize empty KVCache {name:?} with {r:?}, {why}, {remedy}"
                ))
            })?,
            Some(h) if h.length == 0 && r.accepts(h) => h,
            Some(h) => {
                return Err(rejected(format!(
                    "cannot initialize {name:?} with {h:?}, supply compatible empty dimensions for {r:?} or existing rows via initial()"
                )));
            }
        };
        self.owner.empty(history)
    }
}
