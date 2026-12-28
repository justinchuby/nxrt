//! Opt-in Rust EP extension. A profile fixes the entire access,
//! guard, export and recovery contract. No partial region offers in v1.
//! Ordinary tensor dispatch and the plugin ABI do not use this extension.
mod feedback;
pub use feedback::{
    CompletedFeedback, FeedbackAvailability, FeedbackCapacity, FeedbackDrain, FeedbackFieldOrder,
    FeedbackOutputs, FeedbackSnapshot, FeedbackStorage, FeedbackSubmission, FixedBundleCompiler,
    FixedBundleFactory, FixedBundleKernel,
};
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
    /// Stage one append privately. Each lane is head-major [heads,rows,width].
    /// The store must opt into chunks before receiving more than one row.
    /// Only the caller can commit the successor.
    fn append(&mut self, step: [&[f32]; 2]) -> Result<&dyn KvRowReader>;
}

/// A borrowed history carries no write capability. An append can only
/// stage the checked operands and never receives the parent as its reader.
enum Access<'a> {
    Borrow(&'a dyn KvRowReader),
    Append(&'a mut dyn KvRowWriter),
}

pub struct KvRowDispatch<'a> {
    rows: &'a BoundKvRows<'a>,
    access: Option<Access<'a>>,
    acquired: bool,
}

impl<'a> KvRowDispatch<'a> {
    pub fn for_append(rows: &'a BoundKvRows<'a>, writer: &'a mut dyn KvRowWriter) -> Self {
        Self {
            rows,
            access: Some(Access::Append(writer)),
            acquired: false,
        }
    }
    pub fn for_read(rows: &'a BoundKvRows<'a>, reader: &'a dyn KvRowReader) -> Self {
        Self {
            rows,
            access: Some(Access::Borrow(reader)),
            acquired: false,
        }
    }
    pub fn rows(&self) -> &'a BoundKvRows<'a> {
        self.rows
    }

    /// Acquire the declared version once. Stage the write first only when
    /// the region reads a successor. Even failed attempts consume access.
    pub fn acquire(&mut self) -> Result<&dyn KvRowReader> {
        self.acquired = false;
        let reader = match (self.access.take(),self.rows.step()) {
            (Some(Access::Borrow(reader)),None)=>reader,
            (Some(Access::Append(writer)),Some(step))=>writer.append(step)?,
            (None,_)=>return Err(EpError::KernelFailed(
                "KV history already acquired, dispatch once per region".into()
            )),
            _=>return Err(EpError::KernelFailed(
                "KV storage access disagrees with the proven effect, provide a writer only for an append".into()
            )),
        };
        self.acquired = true;
        Ok(reader)
    }
}

impl StateRegion for KvRowRegion {
    type Invocation<'a> = KvRowDispatch<'a>;
    type Completion = Vec<Vec<f32>>;
    const PROFILE: &'static str = "kv-row-f32-sync";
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
        if !invocation.acquired
            || !result.iter().map(Vec::len).eq(invocation
                .rows
                .output_shapes()
                .map(|s| s.into_iter().product::<usize>()))
        {
            return Err(EpError::KernelFailed(format!(
                "{} requires {} and {} complete context tensors with requested log normalizers in output order, expected shapes {:?}, discard this candidate",
                Self::PROFILE,
                if invocation.rows.region().appends() {
                    "one successful append"
                } else {
                    "one history borrow"
                },
                queries.len(),
                invocation.rows.output_shapes().collect::<Vec<_>>()
            )));
        }
        Ok(())
    }
}
