//! Logical initialization and sharing constraints, independent of storage.
use std::num::NonZeroUsize;

/// Row precondition for importing a history. The invocation still checks
/// every graph-local shape, symbolic equality and write address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvInputRows {
    #[default]
    Any,
    NonEmpty,
    /// An indexed writer addresses the complete logical bank. Padding
    /// and visible lengths are separate operands.
    Full(NonZeroUsize),
}

impl KvInputRows {
    pub(super) fn require_nonempty(&mut self) {
        if *self == Self::Any {
            *self = Self::NonEmpty;
        }
    }

    // One shared slot may start through any of its entrypoints. Their
    // geometry must agree, but their first reads can have different needs.
    fn either(self, other: Self) -> Result<Self, String> {
        match (self, other) {
            (Self::Any, _) | (_, Self::Any) => Ok(Self::Any),
            (Self::NonEmpty, _) | (_, Self::NonEmpty) => Ok(Self::NonEmpty),
            (Self::Full(a), Self::Full(b)) if a == b => Ok(self),
            (Self::Full(a), Self::Full(b)) => {
                Err(format!("incompatible fixed KV bank sizes {a} and {b}"))
            }
        }
    }

    fn check(self, length: usize) -> Result<(), KvEmptyError> {
        match self {
            Self::Full(rows) if length != rows.get() => Err(KvEmptyError::NeedsFullBank(rows)),
            Self::NonEmpty if length == 0 => Err(KvEmptyError::NeedsRows),
            _ => Ok(()),
        }
    }
}

/// Logical facts common to all descendants of one graph input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRequirements {
    pub batch: Option<usize>,
    pub heads: Option<usize>,
    pub key_width: Option<usize>,
    pub value_width: Option<usize>,
    pub rows: KvInputRows,
    /// KV heads must divide every known query head count. An unknown query
    /// is checked against the concrete value at invocation.
    pub query_heads_gcd: Option<NonZeroUsize>,
}

/// Why this input cannot be initialized empty from graph facts alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KvEmptyError {
    #[error("this input requires nonempty history")]
    NeedsRows,
    #[error("this input requires a full bank of {0} rows")]
    NeedsFullBank(NonZeroUsize),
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
            rows: self.rows.either(other.rows)?,
            query_heads_gcd: combine_heads(self.query_heads_gcd, other.query_heads_gcd),
        }
        .resolve_heads()
    }

    /// A direct reader needs real rows even if some dimensions are unknown.
    pub fn empty_history(self) -> Result<KvHistory, KvEmptyError> {
        self.rows.check(0)?;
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
        self.matches_geometry(history)
            .then_some(history)
            .ok_or(KvEmptyError::NeedsDimensions)
    }

    /// Validate a candidate before sharing, importing or staging it. Input
    /// row count is independent of the visible prefix supplied to a reader.
    pub fn validate_history(self, history: KvHistory) -> Result<(), String> {
        self.rows
            .check(history.length)
            .map_err(|why| format!("got {} KV rows, {why}", history.length))?;
        if !self.matches_geometry(history) {
            return Err(format!(
                "got {history:?}, supply a history matching {self:?}"
            ));
        }
        Ok(())
    }

    fn matches_geometry(self, history: KvHistory) -> bool {
        let observed = [
            history.batch,
            history.heads,
            history.key_width,
            history.value_width,
        ];
        history.heads != 0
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
