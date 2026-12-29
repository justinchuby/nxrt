//! Score operands are reader-local. Preserve strides implied by broadcast
//! dimensions without expanding the mask to the whole score matrix.
use super::*;
use std::ops::Range;

/// A borrowed visibility mask in logical key coordinates. Each stored
/// head/query row contains ordered, disjoint half-open ranges. Missing keys
/// are false for Boolean ports or negative infinity for FP32 ports. Visible
/// keys are true or zero respectively. No physical page size is implied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvRangeMask<'a> {
    dtype: DataType,
    shape: [usize; 4],
    rows: &'a [&'a [Range<usize>]],
}

impl<'a> KvRangeMask<'a> {
    /// Supply H × U rows in head-major order for [1,H,U,L]. Singleton
    /// head and query axes broadcast. An empty row hides every key.
    pub fn new(
        dtype: DataType,
        shape: [usize; 4],
        rows: &'a [&'a [Range<usize>]],
    ) -> Result<Self, String> {
        let [batch, heads, queries, keys] = shape;
        if !matches!(dtype, DataType::Bool | DataType::Float32) {
            return Err(error(format!(
                "range mask requires Bool or Float32, got {dtype:?}"
            )));
        }
        if batch != 1
            || heads == 0
            || queries == 0
            || heads.checked_mul(queries) != Some(rows.len())
        {
            return Err(error(format!(
                "range mask {shape:?} has {} rows, supply one list per head and query in [1,H,U,L]",
                rows.len()
            )));
        }
        for (index, ranges) in rows.iter().enumerate() {
            let mut previous = 0;
            for r in *ranges {
                if r.start < previous || r.start >= r.end || r.end > keys {
                    return Err(error(format!(
                        "invalid range {r:?} in mask row {index}, supply nonempty ordered disjoint intervals within 0..{keys}"
                    )));
                }
                previous = r.end;
            }
        }
        Ok(Self { dtype, shape, rows })
    }

    /// The explicit score operand's Boolean or FP32 type.
    pub fn dtype(self) -> DataType {
        self.dtype
    }

    /// Logical mask axes before broadcasting or selecting pages.
    pub fn shape(self) -> [usize; 4] {
        self.shape
    }

    /// Stored rows in head-major order, without expanding singleton axes.
    pub fn rows(self) -> &'a [&'a [Range<usize>]] {
        self.rows
    }

    /// Resolve broadcast axes for a head and query of the bound reader.
    pub fn row(self, head: usize, query: usize) -> Option<&'a [Range<usize>]> {
        let [_, h, u, _] = self.shape;
        let i = if h == 1 { 0 } else { head };
        let j = if u == 1 { 0 } else { query };
        (i < h && j < u).then(|| self.rows[i * u + j])
    }
}

/// Borrowed score controls. Dense Boolean and additive masks use contiguous
/// [1, H or 1, U or 1, L] in chronological key order. Range masks preserve
/// these logical axes without requiring storage per key.
/// Only a scalar or a reader with explicit key broadcasting permits a stored
/// last extent of one when L exceeds one.
/// Boolean values use canonical bytes (0 hidden, 1 visible).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KvRowMask<'a> {
    /// A single little-endian INT64 from nonpad_kv_seqlen [1].
    /// Intersect with the score mask without materializing a key vector.
    ValidLength(&'a [u8; 8]),
    Boolean([usize; 4], &'a [u8]),
    Additive([usize; 4], &'a [f32]),
    /// Exact alternative encoding for an explicit mask over all logical keys.
    Ranges(KvRangeMask<'a>),
    /// Little-endian INT32 [1,L] feedback borrowed as [1,1,1,L].
    Coordinates([usize; 4], &'a [[u8; 4]]),
}

impl<'a> KvRowMask<'a> {
    pub fn padding(visible: &'a [u8]) -> Self {
        Self::Boolean([1, 1, 1, visible.len()], visible)
    }

    pub(super) fn check(
        self,
        name: &str,
        heads: usize,
        count: usize,
        length: usize,
        may_repeat: impl FnOnce() -> bool,
    ) -> Result<(), String> {
        let (shape, len) = match self {
            Self::Ranges(mask) => {
                let [_, h, u, l] = mask.shape;
                if (h == 1 || h == heads) && (u == 1 || u == count) && l == length {
                    return Ok(());
                }
                return Err(error(format!(
                    "range mask {name:?} needs [1,{heads} or 1,{count} or 1,{length}], got {:?}",
                    mask.shape
                )));
            }
            // The plan checks the value against this reader's version.
            Self::ValidLength(_) => return Ok(()),
            Self::Coordinates(shape, data) => (shape, data.len()),
            Self::Boolean(shape, data) => (shape, data.len()),
            Self::Additive(shape, data) => (shape, data.len()),
        };
        // The plan also checks symbolic equality, dtype and Boolean bytes.
        let [b, h, u, l] = shape;
        if b != 1
            || (h != 1 && h != heads)
            || (u != 1 && u != count)
            // The plan checks authorization separately for every reader.
            || (l != length && (l != 1 || !may_repeat()))
            || shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(len)
        {
            return Err(error(format!(
                "mask {name:?} needs [1,{heads} or 1,{count} or 1,L] with L={length}, got {shape:?} and {len} elements"
            )));
        }
        Ok(())
    }

    pub(super) fn binding(&self) -> Binding<'_> {
        match self {
            Self::Ranges(mask) => Binding {
                dtype: mask.dtype,
                shape: &mask.shape,
                data: None,
            },
            Self::ValidLength(data) => Binding {
                dtype: DataType::Int64,
                shape: &[1],
                data: Some(*data),
            },
            Self::Coordinates(shape, _) => Binding {
                dtype: DataType::Int32,
                shape,
                data: None,
            },
            Self::Boolean(shape, data) => Binding {
                dtype: DataType::Bool,
                shape,
                data: Some(data),
            },
            Self::Additive(shape, _) => Binding {
                dtype: DataType::Float32,
                shape,
                data: None,
            },
        }
    }
}

/// Physical key extent of an explicit operand. A provider can reserve
/// one column only when the same proof holds for every future binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMaskKeys {
    Full,
    Singleton,
    FullOrSingleton,
}

/// Chronological predicates use the observed key count L and trailing
/// query position q = L - U + i, independent of pages and position IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvIndexRule {
    /// Integer division truncates toward zero, including for negative queries.
    SameChunk { size: NonZeroUsize },
    /// Keep k < length or k <= q, then intersect with any other constraints.
    BidirectionalPrefix { length: usize },
}

/// Required score capabilities in addition to scale, softcap and visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvScoreKind {
    /// The head axis is shared only when the graph proves it is one.
    Visibility {
        shared_heads: bool,
        keys: KvMaskKeys,
    },
    /// FP32 terms after capping, with the same head broadcast contract.
    Additive {
        shared_heads: bool,
        keys: KvMaskKeys,
    },
    /// Chronological key index times the query head's slope after capping.
    Linear { masked: bool, shared_heads: bool },
    Indices {
        rule: KvIndexRule,
        masked: bool,
        shared_heads: bool,
    },
    /// A coordinate rule, optionally intersected with compact key validity.
    Positions {
        rule: KvPositionRule<()>,
        masked: bool,
        shared_heads: bool,
    },
}

/// Compare real coordinates, allowing gaps, ties and reversed order.
/// All three rules require key <= query. Only distance adds a score term.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPositionRule<S> {
    Causal,
    Prefix { prefix: i64, width: i64 },
    Distance(S),
}

impl<S> KvPositionRule<S> {
    /// Compare actual coordinates, independently of their chronological order.
    pub fn allows(&self, query: i32, key: i32) -> bool {
        key <= query
            && match *self {
                Self::Prefix { prefix, width } => {
                    i64::from(key) < prefix || i64::from(query.abs_diff(key)) < width
                }
                Self::Causal | Self::Distance(_) => true,
            }
    }

    pub(super) fn map<'a, T>(&'a self, f: impl FnOnce(&'a S) -> T) -> KvPositionRule<T> {
        match self {
            Self::Causal => KvPositionRule::Causal,
            Self::Prefix { prefix, width } => KvPositionRule::Prefix {
                prefix: *prefix,
                width: *width,
            },
            Self::Distance(slopes) => KvPositionRule::Distance(f(slopes)),
        }
    }
}

/// Checked score operand. A linear term uses one slope or one per query head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KvScore<'a> {
    Plain,
    Positions {
        keys: &'a [[u8; 4]],
        visible: Option<([usize; 4], &'a [u8])>,
        rule: KvPositionRule<&'a [f32]>,
    },
    Mask(KvRowMask<'a>),
    Indices {
        rule: KvIndexRule,
        visible: Option<([usize; 4], &'a [u8])>,
    },
    Linear {
        slopes: &'a [f32],
        visible: Option<([usize; 4], &'a [u8])>,
    },
}

pub(super) enum RowTerm {
    Linear(Box<[f32]>),
    Indices(KvIndexRule),
    Positions {
        name: String,
        rule: KvPositionRule<Box<[f32]>>,
    },
}

pub(super) enum ScoreSource {
    Plain,
    Mask {
        name: String,
        kind: KvScoreKind,
    },
    Rule {
        term: RowTerm,
        visible: Option<String>,
        shared_heads: bool,
    },
}

impl ScoreSource {
    pub(super) fn kind(&self) -> Option<KvScoreKind> {
        match self {
            Self::Plain => None,
            Self::Mask { kind, .. } => Some(*kind),
            Self::Rule {
                term,
                visible,
                shared_heads,
            } => {
                let shared_heads = *shared_heads;
                let masked = visible.is_some();
                Some(match term {
                    RowTerm::Positions { rule, .. } => KvScoreKind::Positions {
                        rule: rule.map(|_| ()),
                        masked,
                        shared_heads,
                    },
                    RowTerm::Linear(_) => KvScoreKind::Linear {
                        masked,
                        shared_heads,
                    },
                    RowTerm::Indices(rule) => KvScoreKind::Indices {
                        rule: *rule,
                        masked,
                        shared_heads,
                    },
                })
            }
        }
    }

    pub(super) fn uses(&self, input: &str) -> bool {
        match self {
            Self::Mask { name, .. } => name == input,
            Self::Rule { term, visible, .. } => {
                visible.as_deref() == Some(input)
                    || matches!(term, RowTerm::Positions { name, .. } if name == input)
            }
            Self::Plain => false,
        }
    }

    pub(super) fn prove(
        g: &Graph,
        plan: &KvPlan,
        mask: Option<ValueId>,
        inputs: &[ValueId],
        heads: usize,
    ) -> Option<Self> {
        let Some(id) = mask else {
            return Some(Self::Plain);
        };
        let direct = |id, broadcast_keys| {
            if !inputs.contains(&id) {
                return None;
            }
            let operand = g.value(id);
            let axes = plan.operand_axes(id)?;
            let shared_heads = axes[1].as_static() == Some(1);
            let keys = match (broadcast_keys, axes[3].as_static()) {
                (true, Some(1)) => KvMaskKeys::Singleton,
                (true, None) => KvMaskKeys::FullOrSingleton,
                _ => KvMaskKeys::Full,
            };
            let kind = match operand.tensor_dtype()? {
                DataType::Bool => KvScoreKind::Visibility { shared_heads, keys },
                DataType::Float32 => KvScoreKind::Additive { shared_heads, keys },
                _ => return None,
            };
            Some(Self::Mask {
                name: operand.name.clone()?,
                kind,
            })
        };
        let Some(rule) = plan.score_rule(id) else {
            return direct(id, plan.scalar_score(id));
        };
        let visible = match rule.visible {
            Some(id) if inputs.contains(&id) => Some(g.value(id).name.clone()?),
            Some(_) => return None,
            None => None,
        };
        let term = match rule.term {
            projection::ScoreTerm::Broadcast(input, target) => {
                return direct(input, plan.scalar_score(id) || target.repeats_keys());
            }
            projection::ScoreTerm::SameChunk(size) => RowTerm::Indices(KvIndexRule::SameChunk {
                size: size.try_into().ok()?,
            }),
            projection::ScoreTerm::BidirectionalPrefix(length) => {
                RowTerm::Indices(KvIndexRule::BidirectionalPrefix {
                    length: length.try_into().ok()?,
                })
            }
            projection::ScoreTerm::Positions(keys, rule) => {
                if !inputs.contains(&keys) {
                    return None;
                }
                RowTerm::Positions {
                    name: g.value(keys).name.clone()?,
                    rule: match rule {
                        KvPositionRule::Causal => KvPositionRule::Causal,
                        KvPositionRule::Prefix { prefix, width } => {
                            KvPositionRule::Prefix { prefix, width }
                        }
                        KvPositionRule::Distance(id) => {
                            KvPositionRule::Distance(slopes(g, id, heads)?)
                        }
                    },
                }
            }
            projection::ScoreTerm::Linear(scale) => RowTerm::Linear(slopes(g, scale, heads)?),
        };
        // A singleton slope may still be restricted by per-head holes.
        // Symbolic head axes cannot be specialized from one invocation.
        let shared_heads = match rule.visible {
            Some(id) => plan.operand_axes(id)?[1].as_static() == Some(1),
            None => true,
        } && match &term {
            RowTerm::Linear(slopes)
            | RowTerm::Positions {
                rule: KvPositionRule::Distance(slopes),
                ..
            } => slopes.len() == 1,
            _ => true,
        };
        Some(Self::Rule {
            term,
            visible,
            shared_heads,
        })
    }
}

fn slopes(g: &Graph, scale: ValueId, heads: usize) -> Option<Box<[f32]>> {
    // Only immutable inline parameters are available to this profile.
    // Mapped and converted weights keep their tensor path.
    let crate::WeightRef::Inline(w) = g.initializer(scale)? else {
        return None;
    };
    let [1, count, 1, 1] = w.dims[..] else {
        return None;
    };
    if (count != 1 && count != heads) || w.data.len() != count.checked_mul(4)? {
        return None;
    }
    let values = crate::read_vec_le::<f32>(&w.data).ok()?;
    values
        .iter()
        .all(|x| x.is_finite())
        .then(|| values.into_boxed_slice())
}
