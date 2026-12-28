//! Resolve graph-local SSA edges once. The source representation belongs to
//! ingress and export. A version has no storage, slot or request identity.
use super::{HashMap, KvOp};
use std::{convert::Infallible, fmt::Debug, hash::Hash};

/// Dense identity scoped to one validated plan. A read never allocates an ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StateValueId(usize);

impl StateValueId {
    pub(super) fn index(self) -> usize {
        self.0
    }
}

#[derive(Debug)]
pub(super) struct KvEffects<S> {
    ops: Vec<KvOp<StateValueId>>,
    sources: Vec<S>,
}

enum Access {
    Read,
    Define,
}

impl<S> KvOp<S> {
    fn map_edges<T, E>(
        self,
        mut edge: impl FnMut(S, Access) -> Result<T, E>,
    ) -> Result<KvOp<T>, E> {
        Ok(match self {
            Self::Import { state, capacity } => KvOp::Import {
                state: edge(state, Access::Define)?,
                capacity,
            },
            Self::Update {
                past,
                next,
                step,
                write,
            } => KvOp::Update {
                past: edge(past, Access::Read)?,
                next: edge(next, Access::Define)?,
                step,
                write,
            },
            Self::Read { state, outputs } => KvOp::Read {
                state: edge(state, Access::Read)?,
                outputs,
            },
            Self::Attention {
                state,
                query,
                mask,
                alignment,
                options,
                scores,
                output,
            } => KvOp::Attention {
                state: edge(state, Access::Read)?,
                query,
                mask,
                alignment,
                options,
                scores,
                output,
            },
        })
    }
}

impl<S: Copy + Debug + Eq + Hash> KvEffects<S> {
    pub(super) fn resolve(input: Vec<KvOp<S>>) -> Result<Self, String> {
        let mut versions = HashMap::new();
        let mut sources = Vec::new();
        let mut ops = Vec::with_capacity(input.len());
        for (index, op) in input.into_iter().enumerate() {
            ops.push(op.map_edges(|source, access| match access {
                Access::Read => versions.get(&source).copied().ok_or_else(|| format!(
                    "KV operation {index} reads undefined state {source:?}. Bind its input or define the parent before use."
                )),
                Access::Define => {
                    let id = StateValueId(sources.len());
                    if versions.insert(source, id).is_some() {
                        return Err(format!(
                            "KV operation {index} redefines state {source:?}. Give each input and successor a distinct SSA value."
                        ));
                    }
                    sources.push(source);
                    Ok(id)
                }
            })?);
        }
        Ok(Self { ops, sources })
    }

    pub(super) fn operations(&self) -> &[KvOp<StateValueId>] {
        &self.ops
    }

    pub(super) fn source(&self, id: StateValueId) -> S {
        self.sources[id.index()]
    }

    pub(super) fn source_operations(&self) -> impl Iterator<Item = KvOp<S>> + '_ {
        self.ops.iter().map(|&op| {
            let Ok(source) = op.map_edges(|id, _| Ok::<_, Infallible>(self.source(id)));
            source
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ValueId,
        state::{KvAlignment, KvWrite},
    };

    fn branches<S: Copy>([root, a, b]: [S; 3]) -> Vec<KvOp<S>> {
        let append = |next| KvOp::Update {
            past: root,
            next,
            write: KvWrite::Append,
            step: [ValueId(11), ValueId(12)],
        };
        let read = |state, output| KvOp::Attention {
            state,
            query: ValueId(13),
            mask: None,
            alignment: KvAlignment::End,
            options: Default::default(),
            scores: None,
            output: ValueId(output),
        };
        vec![
            KvOp::Import {
                state: root,
                capacity: 16,
            },
            append(a),
            read(a, 14),
            append(b),
            read(root, 15),
            read(a, 16),
            read(b, 17),
        ]
    }

    #[test]
    fn single_value_and_tensor_pair_sources_preserve_the_same_version_edges() {
        let single = branches([ValueId(91), ValueId(4), ValueId(81)]);
        let pairs = branches([[0, 1], [8, 7], [2, 3]].map(|pair| pair.map(ValueId)));
        let a = KvEffects::resolve(single.clone()).unwrap();
        let b = KvEffects::resolve(pairs.clone()).unwrap();
        assert_eq!(a.operations(), b.operations());
        assert_eq!(a.operations(), branches([0, 1, 2].map(StateValueId)));
        assert!(a.source_operations().eq(single));
        assert!(b.source_operations().eq(pairs));
    }

    #[test]
    fn no_missing_parent_or_redefinition() {
        let [root, a, b] = [0, 1, 2].map(ValueId);
        let mut missing = branches([root, a, b]);
        missing.remove(0);
        assert!(
            KvEffects::resolve(missing)
                .unwrap_err()
                .contains("undefined state")
        );
        for duplicate in [root, a] {
            assert!(
                KvEffects::resolve(branches([root, a, duplicate]))
                    .unwrap_err()
                    .contains("redefines state")
            );
        }
    }
}
