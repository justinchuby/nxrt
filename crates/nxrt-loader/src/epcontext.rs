//! `com.microsoft::EPContext` node support — the load path.
//!
//! An `EPContext` node is the **on-disk / interchange form** of a compiled-EP
//! context: an ordinary ONNX contrib node (`op_type = "EPContext"`,
//! `domain = "com.microsoft"`) that either embeds a pre-compiled vendor blob
//! inline or references it in an external file. This module provides:
//!
//! * [`EpContextNode`] — a typed *view* over an ordinary IR [`Node`], parsing
//!   the EPContext attributes. No new IR node kind is introduced.
//! * [`ep_context_nodes`] — enumerate the `EPContext` nodes in a [`Graph`].
//! * [`resolve_ep_context`] — turn the `ep_cache_context` attribute into an
//!   [`EpContextBlob`] (inline bytes, or a read-only `mmap` of an external file
//!   resolved relative to the model directory).
//!
//! The loader **never interprets** the blob bytes — they are opaque vendor
//! payload handed to whichever EP claims the node's `source` key,
//! which is out of scope here (owned by the session + ep-api).

use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
pub use nxrt_ir::is_ep_context_op;
use nxrt_ir::{Attribute, Graph, Node, NodeId, ValueId};

use crate::{LoaderError, WeightStore, pathsafe::guarded_join};

/// Attribute names. Shared between the load path (this module) and the
/// dump path (`crate::writer`) so both sides key on identical strings.
pub(crate) mod attr {
    pub const MAIN_CONTEXT: &str = "main_context";
    pub const EP_CACHE_CONTEXT: &str = "ep_cache_context";
    pub const EMBED_MODE: &str = "embed_mode";
    pub const HARDWARE_ARCHITECTURE: &str = "hardware_architecture";
    pub const EP_SDK_VERSION: &str = "ep_sdk_version";
    pub const SOURCE: &str = "source";
    pub const PARTITION_NAME: &str = "partition_name";
}

/// Whether the payload lives inline in the node or in an external file.
///
/// Mirrors the `embed_mode` attribute: `1` (or absent, the default) means
/// [`Embedded`](EmbedMode::Embedded); `0` means [`ExternalFile`](EmbedMode::ExternalFile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedMode {
    /// `embed_mode = 1`: `ep_cache_context` holds the compiled blob inline.
    Embedded,
    /// `embed_mode = 0`: `ep_cache_context` holds an external file path
    /// (relative to the ONNX model file).
    ExternalFile,
}

impl EmbedMode {
    /// Decode the `embed_mode` attribute integer. Only `0` selects the external
    /// file; every other value (including the default `1`) is treated as
    /// [`Embedded`] — the fail-closed choice, since it never touches the
    /// filesystem.
    fn from_attr_int(v: i64) -> Self {
        match v {
            0 => EmbedMode::ExternalFile,
            _ => EmbedMode::Embedded,
        }
    }
}

/// Where the compiled blob physically lives after load-time resolution.
///
/// The loader treats the bytes as opaque; it never parses them.
#[derive(Debug)]
pub enum EpContextBlob<'g> {
    /// Bytes borrowed from an inline graph attribute or an admitted package mapping.
    Borrowed(&'g [u8]),
    /// `embed_mode = 0`: a read-only `mmap` of an external file resolved
    /// *relative to the model directory*. Never eagerly copied into the graph.
    External {
        /// The resolved absolute path to the external context file.
        path: PathBuf,
        /// Read-only memory map of the file's bytes.
        map: Mmap,
    },
}

impl EpContextBlob<'_> {
    /// Borrow the raw blob bytes regardless of where they live.
    pub fn bytes(&self) -> &[u8] {
        match self {
            EpContextBlob::Borrowed(b) => b,
            EpContextBlob::External { map, .. } => &map[..],
        }
    }
}

/// A typed view over a `com.microsoft::EPContext` node in the [`Graph`] IR.
/// Backed by an ordinary [`Node`] plus its attributes — no separate IR
/// node kind. Constructed via [`EpContextNode::from_node`] or enumerated with
/// [`ep_context_nodes`].
///
/// Variadic boundary tensors are read straight from the underlying node via
/// [`inputs`](EpContextNode::inputs) / [`outputs`](EpContextNode::outputs); no
/// fixed arity is assumed.
#[derive(Debug)]
pub struct EpContextNode<'g> {
    /// The id of the backing IR node.
    pub node: NodeId,
    /// `source` attribute — the EP dispatch key. `None` if absent.
    pub source: Option<&'g str>,
    /// `main_context != 0` (default `true` when the attribute is absent).
    pub main_context: bool,
    /// Embedded vs. external payload (default [`EmbedMode::Embedded`]).
    pub embed_mode: EmbedMode,
    /// `ep_sdk_version` attribute — SDK/toolchain version.
    pub sdk_version: Option<&'g str>,
    /// `hardware_architecture` attribute — opaque to the loader.
    pub hardware_architecture: Option<&'g str>,
    /// `partition_name` attribute — the ORT-partitioned graph name.
    pub partition_name: Option<&'g str>,
    /// The backing node, used to reach the variadic i/o and the raw
    /// `ep_cache_context` payload.
    inner: &'g Node,
}

impl<'g> EpContextNode<'g> {
    /// Build the typed view if `node` is a `com.microsoft::EPContext` node,
    /// otherwise `None`. Attribute parsing is defensive: missing or wrong-typed
    /// attributes fall back to the defaults rather than erroring.
    pub fn from_node(node: &'g Node) -> Option<Self> {
        if !is_ep_context_op(&node.op_type, node.domain()) {
            return None;
        }
        let a = &node.attributes;
        let main_context = a
            .get(attr::MAIN_CONTEXT)
            .and_then(Attribute::as_int)
            .map(|v| v != 0)
            .unwrap_or(true);
        let embed_mode = a
            .get(attr::EMBED_MODE)
            .and_then(Attribute::as_int)
            .map(EmbedMode::from_attr_int)
            .unwrap_or(EmbedMode::Embedded);
        Some(EpContextNode {
            node: node.id(),
            source: str_attr(node, attr::SOURCE),
            main_context,
            embed_mode,
            hardware_architecture: str_attr(node, attr::HARDWARE_ARCHITECTURE),
            sdk_version: str_attr(node, attr::EP_SDK_VERSION),
            partition_name: str_attr(node, attr::PARTITION_NAME),
            inner: node,
        })
    }

    /// Reject malformed compatibility claims before native restore. Optional
    /// attributes may be absent, but invalid encodings cannot opt out of checks.
    pub fn validate_target(&self) -> Result<(), LoaderError> {
        for name in [attr::EP_SDK_VERSION, attr::HARDWARE_ARCHITECTURE] {
            if let Some(value) = self.inner.attributes.get(name)
                && value.as_str().is_none()
            {
                return Err(LoaderError::EpContext(format!(
                    "node {:?} requires a UTF-8 string for {name}; re-export the compiled context",
                    self.node
                )));
            }
        }
        Ok(())
    }

    /// Check a self-contained wrapper strictly, including ill-typed modes
    /// that the permissive interchange reader otherwise treats as absent.
    pub fn require_embedded(&self) -> Result<(), LoaderError> {
        self.validate_target()?;
        if let Some(mode) = self.inner.attributes.get(attr::EMBED_MODE)
            && mode.as_int() != Some(1)
        {
            return Err(LoaderError::EpContext(format!(
                "EPContext node {:?} is not self-contained, re-export with embed_mode=1",
                self.node
            )));
        }
        Ok(())
    }

    /// The node's variadic input value slots (partition boundary inputs, in
    /// order). `None` slots preserve positional arity for skipped optionals.
    pub fn inputs(&self) -> &'g [Option<ValueId>] {
        self.inner.inputs()
    }

    /// The node's variadic output values (partition boundary outputs, in order).
    pub fn outputs(&self) -> &'g [Option<ValueId>] {
        self.inner.outputs()
    }

    /// The backing [`Node`].
    pub fn inner(&self) -> &'g Node {
        self.inner
    }

    fn payload(&self) -> Result<&'g [u8], LoaderError> {
        self.ep_cache_context_bytes().ok_or_else(|| {
            LoaderError::EpContext(format!(
                "EPContext node {:?} is missing the 'ep_cache_context' attribute",
                self.node
            ))
        })
    }

    fn external_location(&self) -> Result<&'g str, LoaderError> {
        std::str::from_utf8(self.payload()?).map_err(|_| {
            LoaderError::EpContext(format!(
                "EPContext node {:?}: external 'ep_cache_context' path is not valid UTF-8",
                self.node
            ))
        })
    }

    /// Model-relative sidecar owned by a primary. References carry no payload.
    pub fn sidecar(&self) -> Result<Option<&'g str>, LoaderError> {
        if self.main_context && self.embed_mode == EmbedMode::ExternalFile {
            return self.external_location().map(Some);
        }
        Ok(None)
    }

    /// Raw `ep_cache_context` bytes, if present. STRING attributes are stored in
    /// the IR as raw bytes (see `Attribute::String`), so a binary payload is
    /// never mangled by UTF-8 decoding. A `UINT8`/opaque tensor is accepted as a
    /// fallback (e.g. a hand-built graph).
    fn ep_cache_context_bytes(&self) -> Option<&'g [u8]> {
        match self.inner.attributes.get(attr::EP_CACHE_CONTEXT)? {
            Attribute::String(s) => Some(s),
            Attribute::Tensor(t) => Some(&t.data),
            _ => None,
        }
    }
}

/// Read a non-empty string attribute, returning `None` when absent, empty, or
/// not a string.
fn str_attr<'g>(node: &'g Node, name: &str) -> Option<&'g str> {
    node.attributes
        .get(name)
        .and_then(Attribute::as_str)
        .filter(|s| !s.is_empty())
}

/// Enumerate the `com.microsoft::EPContext` nodes in `graph` as typed views
/// (recognition helper). The session dispatches each one on its `source`
/// key via the `EpContextRegistry` (owned by ep-api/session).
pub fn ep_context_nodes(graph: &Graph) -> impl Iterator<Item = EpContextNode<'_>> {
    graph.nodes().values().filter_map(EpContextNode::from_node)
}

/// The [`NodeId`]s of the `EPContext` nodes in `graph`, in node-arena order.
pub fn ep_context_node_ids(graph: &Graph) -> Vec<NodeId> {
    ep_context_nodes(graph).map(|n| n.node).collect()
}

/// Resolve the payload for one `EPContext` node.
///
/// * `embed_mode = 1` → borrow the inline `ep_cache_context` bytes in
///   [`EpContextBlob::Borrowed`].
/// * `embed_mode = 0` → treat `ep_cache_context` as a path **relative to the
///   model directory** (identical policy to external-weight resolution),
///   guard it against traversal/absolute escapes, then open + `mmap` it
///   read-only into [`EpContextBlob::External`]. The bytes are never eagerly
///   copied into the graph. As with external weights, keep the backing
///   file immutable while the returned mapping is live.
pub fn resolve_ep_context<'g>(
    model_dir: &Path,
    n: &EpContextNode<'g>,
) -> Result<EpContextBlob<'g>, LoaderError> {
    match n.embed_mode {
        EmbedMode::Embedded => Ok(EpContextBlob::Borrowed(n.payload()?)),
        EmbedMode::ExternalFile => {
            let rel = n.external_location()?;
            let path = resolve_external_path(model_dir, rel)?;
            let file = File::open(&path)
                .map_err(|_| LoaderError::ExternalDataNotFound { path: path.clone() })?;
            // SAFETY: like external weights, the model's sidecar must remain
            // immutable while mapped. Mmap owns the read-only mapping and
            // remains valid after the file handle closes.
            let map = unsafe { Mmap::map(&file) }.map_err(|e| LoaderError::Mmap(e.to_string()))?;
            Ok(EpContextBlob::External { path, map })
        }
    }
}

/// Join a relative external-context path onto `model_dir`, rejecting anything
/// that escapes the model directory (path-safety).
///
/// Like external-weight resolution (`weights.rs`), this rejects absolute
/// paths, filesystem roots/prefixes, and any `..` component before joining the
/// stored location to the model directory.
fn resolve_external_path(model_dir: &Path, rel: &str) -> Result<PathBuf, LoaderError> {
    guarded_join(model_dir, rel).map_err(|reason| LoaderError::EpContextPath {
        path: rel.to_string(),
        reason,
    })
}

impl WeightStore {
    // Keep the original graph spelling as the lookup key. A projected graph
    // may renumber nodes, and a package member has no host filesystem path.
    pub(crate) fn bind_package_contexts(
        &mut self,
        graph: &Graph,
        model_dir: &Path,
    ) -> Result<(), LoaderError> {
        for node in ep_context_nodes(graph) {
            if let Some(name) = node.sidecar()? {
                node.validate_target()?;
                if self.package_contexts.contains_key(name) {
                    continue;
                }
                let path = resolve_external_path(model_dir, name)?;
                self.map_external(&path)?;
                self.package_contexts.insert(name.to_owned(), path);
            }
        }
        for child in graph
            .subgraphs()
            .values()
            .chain(graph.model_functions.values().map(|f| &f.body))
        {
            self.bind_package_contexts(child, model_dir)?;
        }
        Ok(())
    }

    /// Borrow only a declared compiled sidecar from the graph's admitted store.
    /// Never re-open a path supplied by the graph or fall back to the working directory.
    pub fn package_context_bytes(&self, name: &str) -> Result<&[u8], LoaderError> {
        self.package_contexts.get(name)
            .and_then(|path| self.mapped_file_bytes(path))
            .ok_or_else(|| LoaderError::EpContext(format!(
                "unbound EPContext sidecar {name:?}, load the graph and its store together with PackageGraphs or embed the context"
            )))
    }

    /// Resolve package primaries from the same immutable mapping used for
    /// stage identity. Standalone graphs retain model-relative file loading.
    pub fn resolve_ep_context<'a>(
        &'a self,
        model_dir: &Path,
        node: &EpContextNode<'a>,
    ) -> Result<EpContextBlob<'a>, LoaderError> {
        if self.is_package_backed() && node.embed_mode == EmbedMode::ExternalFile {
            return self
                .package_context_bytes(node.external_location()?)
                .map(EpContextBlob::Borrowed);
        }
        resolve_ep_context(model_dir, node)
    }
}
