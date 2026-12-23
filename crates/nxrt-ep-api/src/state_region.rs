//! Opt-in synchronous Rust EP extension. A profile fixes the entire access,
//! guard, export and recovery contract. No partial region offers in v1.
//! Ordinary tensor dispatch and the plugin ABI do not use this extension.
mod chain;
mod conv;
pub use chain::{ConvChainDispatch, ConvChainOutput, ConvOperands};
pub use conv::{ConvChunk, ConvDispatch, ConvRow};

use crate::{EpError, ExecutionProvider, Result};
use nxrt_ir::{
    NodeId,
    state::{BoundKvRows, KvRowRegion},
};

pub trait StateRegion: Sized + Send + Sync + 'static {
    type Invocation<'a>;
    type Completion;
    const PROFILE: &'static str;
    fn nodes(&self) -> &[NodeId];
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>>;
    fn source<'a>(invocation: &'a Self::Invocation<'_>) -> &'a Self;
    fn validate_completion(
        invocation: &Self::Invocation<'_>,
        result: &Self::Completion,
    ) -> Result<()>;
}

/// Whole means all source nodes, ordered ports and effects of this profile.
/// Decline is a normal placement miss. Compilation or execution failure is not.
pub enum StateSupport {
    Decline(&'static str),
    Whole,
}

pub trait StateCompiler<R: StateRegion>: Send + Sync {
    /// Only immutable source facts are available. Do not create execution
    /// artifacts, touch request state or reserve resources during discovery.
    fn probe(&self, region: &R) -> StateSupport;
    /// Own every dependency required by the kernel after this call returns.
    fn compile(&self, region: &R) -> Result<Box<dyn StateKernel<R>>>;
}

pub trait StateKernel<R: StateRegion>: Send + Sync {
    /// Return only after all accesses complete, including on error. No live
    /// request, store pointer or publication right may escape this borrow.
    fn run(&self, invocation: &mut R::Invocation<'_>) -> Result<R::Completion>;
}

/// Storage provides logical FP32 rows. No physical pages, handles or
/// application identities enter the provider contract.
pub trait KvRowReader {
    fn key(&self, head: usize, position: usize) -> Result<&[f32]>;
    fn value(&self, head: usize, position: usize) -> Result<&[f32]>;
}

pub trait KvRowWriter {
    /// Stage one append privately. Only the caller can commit its successor.
    fn append(&mut self, step: [&[f32]; 2]) -> Result<&dyn KvRowReader>;
}

/// The kernel can stage exactly the declared rows, then read their successor.
/// Failed appends consume the write right too.
pub struct KvRowDispatch<'a> {
    rows: &'a BoundKvRows<'a>,
    writer: Option<&'a mut dyn KvRowWriter>,
    staged: bool,
}

impl<'a> KvRowDispatch<'a> {
    pub fn new(rows: &'a BoundKvRows<'a>, writer: &'a mut dyn KvRowWriter) -> Self {
        Self {
            rows,
            writer: Some(writer),
            staged: false,
        }
    }
    pub fn rows(&self) -> &'a BoundKvRows<'a> {
        self.rows
    }
    pub fn append(&mut self) -> Result<&dyn KvRowReader> {
        self.staged = false;
        let writer = self.writer.take().ok_or_else(|| {
            EpError::KernelFailed(
                "KV row append already attempted, dispatch one writer per step".into(),
            )
        })?;
        let reader = writer.append(self.rows.step())?;
        self.staged = true;
        Ok(reader)
    }
}

impl StateRegion for KvRowRegion {
    type Invocation<'a> = KvRowDispatch<'a>;
    type Completion = Vec<Vec<f32>>;
    const PROFILE: &'static str = "pkg.nxrt.state/v1/kv-row-f32-sync";
    fn nodes(&self) -> &[NodeId] {
        self.nodes()
    }
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>> {
        ep.kv_row_compiler()
    }
    fn source<'a>(invocation: &'a KvRowDispatch<'_>) -> &'a Self {
        invocation.rows.region()
    }
    fn validate_completion(
        invocation: &KvRowDispatch<'_>,
        result: &Self::Completion,
    ) -> Result<()> {
        let queries = invocation.rows.queries();
        if !invocation.staged
            || result.len() != queries.len()
            || result
                .iter()
                .any(|out| out.len() != invocation.rows.context_len())
        {
            return Err(EpError::KernelFailed(format!(
                "{} requires one successful append and {} complete context rows of {} elements in output order, discard this candidate",
                Self::PROFILE,
                queries.len(),
                invocation.rows.context_len()
            )));
        }
        Ok(())
    }
}
