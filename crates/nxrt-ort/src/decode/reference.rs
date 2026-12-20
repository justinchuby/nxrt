//! Direct, single-row ORT session for differential tests and profiling.
use super::{DecodeSession, StaticCacheDecodeSession};
use crate::{Environment, OrtError, Result, Session, SessionOptions, Value};
use std::{path::Path, sync::Arc};

enum Cache {
    Dynamic(Box<DecodeSession<'static>>),
    Fixed(Box<StaticCacheDecodeSession<'static>>),
}

/// Owns a real ORT session and its cache. The caller supplies the graph ABI,
/// chooses the tokens and tracks which prefix can be reused.
pub struct ReferenceSession {
    cache: Cache,
    _environment: Environment,
}

impl ReferenceSession {
    /// Open an already selected graph without constructing a product engine.
    pub fn open(
        model: &Path,
        io: Option<&nxrt_metadata::DecoderAbi>,
        options: SessionOptions,
    ) -> Result<Self> {
        let env = Environment::new("nxrt-reference")?;
        let session = Arc::new(Session::new(&env, model, options)?);
        let cache = if StaticCacheDecodeSession::detect(&session, io)?.is_some() {
            Cache::Fixed(Box::new(StaticCacheDecodeSession::new_owned(
                session,
                Default::default(),
                io,
            )?))
        } else {
            Cache::Dynamic(Box::new(DecodeSession::new_owned_with_io(
                session,
                Default::default(),
                io,
            )?))
        };
        Ok(Self {
            cache,
            _environment: env,
        })
    }

    /// Discard all rows after the specified prefix.
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        match &mut self.cache {
            Cache::Dynamic(d) if keep == 0 => {
                d.reset();
                Ok(())
            }
            Cache::Dynamic(d) => d.rewind(keep),
            Cache::Fixed(d) => d.rewind(keep),
        }
    }
    /// Append nonempty input and return logits including the final row.
    pub fn forward(&mut self, ids: &[i64]) -> Result<Value> {
        if ids.is_empty() {
            return Err(OrtError::InvalidArgument("empty reference input".into()));
        }
        match &mut self.cache {
            Cache::Dynamic(d) => {
                let start = d.past_len();
                let end = start + ids.len();
                let positions = (start as i64..end as i64).collect::<Vec<_>>();
                d.step(ids, &vec![1; end], &positions)
            }
            Cache::Fixed(d) if d.current_len() == 0 => {
                d.prefill(ids, &(0..ids.len() as i64).collect::<Vec<_>>())
            }
            Cache::Fixed(d) => {
                // Fixed step accepts exactly one new row, including during append.
                let mut last = None;
                for id in ids {
                    last = Some(d.step(&[*id], &[d.current_len() as i64])?);
                }
                last.ok_or_else(|| OrtError::InvalidArgument("empty static input".into()))
            }
        }
    }
}
