//! Owned source declarations. No session, placement, or external data access.
use super::{OrtErrorCode, OrtStatus, guard, map_loader_error, ports::NxrtPort};
use nxrt_loader::{DeclaredPort, OnnxLoadLimits, proto::onnx};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char},
    num::NonZeroUsize,
    ptr,
};

/// Facts from the source file. No operator or execution validation is implied.
#[repr(C)]
pub struct NxrtSourceInfo {
    pub ir_version: i64,
    /// Zero for an absent or ambiguous standard-domain import.
    pub default_opset: i64,
    /// Root dense initializers and sparse values/indices only. Zero does not prove self-containment.
    pub external_initializer_tensors: usize,
    pub inputs: usize,
    pub outputs: usize,
}

/// A borrowed view valid until nxrt_release_declarations.
#[repr(C)]
pub struct NxrtDeclaredPort {
    pub port: NxrtPort,
    /// rank elements for known rank. Equal negative values share a symbol within this inspection.
    pub dimensions: *const i64,
    pub has_initializer: u8,
}

struct Port {
    name: String,
    dtype: i32,
    shape: Option<Vec<i64>>,
    initialized: bool,
}

pub struct NxrtDeclarations {
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

pub(super) fn limits(max_bytes: usize) -> OnnxLoadLimits {
    let mut limits = OnnxLoadLimits::default();
    if let Some(cap) = NonZeroUsize::new(max_bytes) {
        limits.binary_bytes = limits.binary_bytes.min(cap);
        limits.text_bytes = limits.text_bytes.min(cap);
        limits.inline_tensor_bytes = limits.inline_tensor_bytes.min(cap);
    }
    limits
}

type Failure = (OrtErrorCode, String);
fn invalid(message: &str) -> Failure {
    (OrtErrorCode::InvalidArgument, message.into())
}

#[derive(Default)]
struct Symbols {
    names: HashMap<String, i64>,
    next: i64,
}

impl Symbols {
    fn project(&mut self, source: DeclaredPort) -> Result<Port, Failure> {
        use onnx::{tensor_shape_proto::dimension::Value, type_proto::Value::TensorType};
        let mut port = Port {
            name: source.name,
            dtype: 0,
            shape: None,
            initialized: source.has_initializer,
        };
        if let Some(TensorType(tensor)) = source.declared_type.and_then(|ty| ty.value) {
            port.dtype = tensor.elem_type;
            if let Some(shape) = tensor.shape {
                let mut dims = Vec::with_capacity(shape.dim.len());
                for dim in shape.dim {
                    let value = match dim.value {
                        Some(Value::DimValue(n)) if n >= 0 => n,
                        Some(Value::DimValue(_)) => {
                            return Err(invalid(&format!(
                                "negative extent on port {:?}; use a dimension parameter for a symbolic size",
                                port.name
                            )));
                        }
                        Some(Value::DimParam(name)) if !name.is_empty() => {
                            *self.names.entry(name).or_insert_with(|| {
                                self.next -= 1;
                                self.next
                            })
                        }
                        _ => {
                            self.next -= 1;
                            self.next
                        }
                    };
                    dims.push(value);
                }
                port.shape = Some(dims);
            }
        }
        Ok(port)
    }
}

fn inspect(
    path: &std::path::Path,
    limits: &OnnxLoadLimits,
) -> Result<nxrt_loader::DeclaredGraphPorts, nxrt_loader::LoaderError> {
    #[cfg(feature = "package")]
    if nxrt_loader::archive::is_archive_path(path) {
        let (package, model) = nxrt_loader::archive::default_graph(path, limits)?;
        return package.declarations(&model, limits);
    }
    nxrt_loader::read_declared_graph_ports(path, limits)
}

/// Inspect the immutable local ONNX source without opening external tensor data.
/// A positive max_bytes tightens source and inline payload limits. Use zero for defaults.
/// Release the owned result with nxrt_release_declarations.
///
/// # Safety
/// Provide a live UTF-8 C path and separate writable info and out slots.
/// Keep the file immutable during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_inspect_model(
    path: *const c_char,
    max_bytes: usize,
    info: *mut NxrtSourceInfo,
    out: *mut *mut NxrtDeclarations,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller supplies separate writable slots.
        let (info, out) = unsafe { (info.as_mut(), out.as_mut()) };
        let out = out.ok_or_else(|| invalid("provide a declaration handle output"))?;
        *out = ptr::null_mut();
        let info = info.ok_or_else(|| invalid("provide a source info output"))?;
        if path.is_null() {
            return Err(invalid("provide a local ONNX path"));
        }
        // SAFETY: caller provides a terminated string for the duration of inspection.
        let path = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| invalid("provide a UTF-8 ONNX path"))?;
        let limits = limits(max_bytes);
        let source =
            inspect(path.as_ref(), &limits).map_err(|e| (map_loader_error(&e), e.to_string()))?;
        let mut imports = source
            .opset_imports
            .iter()
            .filter(|op| matches!(op.domain.as_str(), "" | "ai.onnx"));
        let default_opset = match (imports.next(), imports.next()) {
            (Some(op), None) => op.version,
            _ => 0,
        };
        let mut symbols = Symbols::default();
        let inputs = source
            .inputs
            .into_iter()
            .map(|p| symbols.project(p))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = source
            .outputs
            .into_iter()
            .map(|p| symbols.project(p))
            .collect::<Result<Vec<_>, _>>()?;
        *info = NxrtSourceInfo {
            ir_version: source.ir_version,
            default_opset,
            external_initializer_tensors: source.external_initializer_tensors,
            inputs: inputs.len(),
            outputs: outputs.len(),
        };
        *out = Box::into_raw(Box::new(NxrtDeclarations { inputs, outputs }));
        Ok(())
    })
}

/// Select one input (0) or output (1). Non-dense and untyped ports have type 0 and rank -1.
///
/// # Safety
/// Pass a live declaration handle and disjoint writable port.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_declared_port(
    source: *const NxrtDeclarations,
    output: i32,
    index: usize,
    out: *mut NxrtDeclaredPort,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller supplies a live handle and separate writable output.
        let (source, out) = unsafe { (source.as_ref(), out.as_mut()) };
        let source =
            source.ok_or_else(|| invalid("inspect a model before reading declarations"))?;
        let out = out.ok_or_else(|| invalid("provide a writable declared port"))?;
        let ports = match output {
            0 => &source.inputs,
            1 => &source.outputs,
            _ => return Err(invalid("select inputs with 0 or outputs with 1")),
        };
        let p = ports.get(index).ok_or_else(|| {
            invalid(&format!(
                "declared port index {index} outside 0..{}",
                ports.len()
            ))
        })?;
        *out = NxrtDeclaredPort {
            port: NxrtPort {
                name: p.name.as_ptr(),
                name_len: p.name.len(),
                data_type: p.dtype,
                rank: p.shape.as_ref().map_or(-1, |d| d.len() as i64),
            },
            dimensions: p.shape.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
            has_initializer: u8::from(p.initialized),
        };
        Ok(())
    })
}

/// Release all borrowed views and the declaration handle. Null is allowed.
///
/// # Safety
/// Supply a live, uniquely owned inspection result or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_declarations(source: *mut NxrtDeclarations) {
    if !source.is_null() {
        // SAFETY: caller transfers the unique Box from nxrt_inspect_model.
        drop(unsafe { Box::from_raw(source) });
    }
}
