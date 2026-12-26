//! Logical initialization and sharing constraints, independent of storage.
use std::num::NonZeroUsize;

/// Logical facts common to all descendants of one graph input. A graph
/// that applies attention to its input, updates a full bank, or declares a
/// positive input length requires nonempty history at invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRequirements {
    pub batch: Option<usize>,
    pub heads: Option<usize>,
    pub key_width: Option<usize>,
    pub value_width: Option<usize>,
    pub reads_input: bool,
    /// KV heads must divide every known query head count. An unknown query
    /// is checked against the concrete value at invocation.
    pub query_heads_gcd: Option<NonZeroUsize>,
}

/// Why this input cannot be initialized empty from graph facts alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KvEmptyError {
    #[error("this input requires nonempty history")]
    NeedsRows,
    #[error("the graph leaves dimensions unresolved")]
    NeedsDimensions,
}

/// The shared divisors of two head counts are exactly the divisors of
/// their GCD. Keep a constant-size constraint even across many readers.
pub(super) fn combine_heads(
    a: Option<NonZeroUsize>,
    b: Option<NonZeroUsize>,
) -> Option<NonZeroUsize> {
    let (Some(a), Some(b)) = (a, b) else {
        return a.or(b);
    };
    let (mut x, mut y) = (a.get(), b.get());
    while y != 0 {
        (x, y) = (y, x % y);
    }
    NonZeroUsize::new(x)
}

impl KvRequirements {
    pub(super) fn resolve_heads(mut self) -> Result<Self, String> {
        if let Some(common) = self.query_heads_gcd {
            if let Some(heads) = self.heads
                && (heads == 0 || common.get() % heads != 0)
            {
                return Err(format!(
                    "KV heads {heads} must divide all query head counts (GCD {common})"
                ));
            }
            if common.get() == 1 {
                self.heads = Some(1);
            }
        }
        Ok(self)
    }

    /// Combine logical geometry across entrypoints. At least one must
    /// accept an empty version to initialize empty. Each entrypoint keeps
    /// its own read precondition when called.
    pub fn shared_with(self, other: Self) -> Result<Self, String> {
        fn axis(name: &str, a: Option<usize>, b: Option<usize>) -> Result<Option<usize>, String> {
            if let (Some(x), Some(y)) = (a, b)
                && x != y
            {
                return Err(format!(
                    "incompatible shared state {name} dimensions {x} and {y}"
                ));
            }
            Ok(a.or(b))
        }
        Self {
            batch: axis("batch", self.batch, other.batch)?,
            heads: axis("heads", self.heads, other.heads)?,
            key_width: axis("key_width", self.key_width, other.key_width)?,
            value_width: axis("value_width", self.value_width, other.value_width)?,
            reads_input: self.reads_input && other.reads_input,
            query_heads_gcd: combine_heads(self.query_heads_gcd, other.query_heads_gcd),
        }
        .resolve_heads()
    }

    /// A direct reader needs real rows even if some dimensions are unknown.
    pub fn empty_history(self) -> Result<KvHistory, KvEmptyError> {
        if self.reads_input {
            return Err(KvEmptyError::NeedsRows);
        }
        let [Some(batch), Some(heads), Some(key_width), Some(value_width)] = self.dimensions()
        else {
            return Err(KvEmptyError::NeedsDimensions);
        };
        let history = KvHistory {
            batch,
            heads,
            length: 0,
            key_width,
            value_width,
        };
        self.accepts(history)
            .then_some(history)
            .ok_or(KvEmptyError::NeedsDimensions)
    }

    pub fn accepts(self, history: KvHistory) -> bool {
        let observed = [
            history.batch,
            history.heads,
            history.key_width,
            history.value_width,
        ];
        (!self.reads_input || history.length > 0)
            && history.heads != 0
            && self
                .query_heads_gcd
                .is_none_or(|h| h.get() % history.heads == 0)
            && self
                .dimensions()
                .into_iter()
                .zip(observed)
                .all(|(expected, actual)| actual > 0 && expected.is_none_or(|n| n == actual))
    }
    pub(in crate::state) fn dimensions(self) -> [Option<usize>; 4] {
        [self.batch, self.heads, self.key_width, self.value_width]
    }
}

/// Concrete geometry supplied by the owner of an immutable state version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvHistory {
    pub batch: usize,
    pub heads: usize,
    pub length: usize,
    pub key_width: usize,
    pub value_width: usize,
}
