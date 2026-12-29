//! Read the prepared graph's tensor facts without projecting unknown ranks into scalars.
use super::{OrtErrorCode, OrtSession, OrtStatus, guard};
use nxrt_ir::Dim;

/// Prepared graph facts, not an execution guarantee. Copy before the next session call.
#[repr(C)]
pub struct NxrtPort {
    /// Borrowed UTF-8 bytes, not NUL-terminated.
    pub name: *const u8,
    pub name_len: usize,
    /// ONNX tensor element type. Zero when unknown.
    pub data_type: i32,
    /// -1 for an unknown rank or non-tensor, 0 for a scalar.
    pub rank: i64,
}

fn invalid(message: &str) -> (OrtErrorCode, String) {
    (OrtErrorCode::InvalidArgument, message.to_owned())
}

/// Select input (0) or output (1) ports in session order.
fn ports(session: &OrtSession, output: i32) -> Result<&[nxrt_ir::ValueId], (OrtErrorCode, String)> {
    let graph = session.inner.graph();
    match output {
        0 => Ok(graph.inputs()),
        1 => Ok(graph.outputs()),
        _ => Err(invalid("select input ports with 0 or output ports with 1")),
    }
}

/// Return the number of session ports. Pass output=0 for inputs or 1 for outputs.
///
/// # Safety
/// Provide a live owner-thread session and disjoint writable output.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_session_port_count(
    session: *const OrtSession,
    output: i32,
    count: *mut usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller provides a live session and writable output.
        let (session, count) = unsafe { (session.as_ref(), count.as_mut()) };
        let session = session.ok_or_else(|| invalid("open a session before reading ports"))?;
        let count = count.ok_or_else(|| invalid("provide a writable port count"))?;
        *count = ports(session, output)?.len();
        Ok(())
    })
}

fn extent(dim: Dim) -> Result<i64, (OrtErrorCode, String)> {
    match dim {
        Dim::Static(n) => i64::try_from(n)
            .map_err(|_| invalid("port extent exceeds signed 64-bit range; check the model shape")),
        Dim::Symbolic(id) => Ok(-1 - i64::from(id.0)),
    }
}

/// Describe one port and optionally copy dimensions into a caller-owned array.
/// Pass output=0 for inputs or 1 for outputs. Query with dimensions=NULL and
/// capacity=0 first. For known rank, repeat with rank writable int64_t elements.
/// Equal negative dimensions indicate the same symbol within this session.
/// Replace them with concrete sizes before inference.
///
/// # Safety
/// Provide a live owner-thread session and a writable port. The optional dimensions
/// array must hold capacity elements. All outputs must be disjoint from each other
/// and the session. Copy name bytes before any further operation on the session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_session_port(
    session: *const OrtSession,
    output: i32,
    index: usize,
    port: *mut NxrtPort,
    dimensions: *mut i64,
    capacity: usize,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller grants borrowed session and separate output slot.
        let (session, port) = unsafe { (session.as_ref(), port.as_mut()) };
        let session = session.ok_or_else(|| invalid("open a session before reading ports"))?;
        let port = port.ok_or_else(|| invalid("provide a writable port descriptor"))?;
        let values = ports(session, output)?;
        let id = values.get(index).ok_or_else(|| {
            invalid(&format!(
                "port index {index} outside 0..{}; check nxrt_session_port_count",
                values.len()
            ))
        })?;
        let value = session.inner.graph().value(*id);
        let name = value.name.as_deref().unwrap_or_default();
        let shape = value.tensor_shape();
        let rank = shape.map_or(-1, |dims| dims.len() as i64);
        if dimensions.is_null() {
            if capacity != 0 {
                return Err(invalid(
                    "supply a dimensions buffer or pass zero capacity to query rank",
                ));
            }
        } else if let Some(shape) = shape {
            if capacity < shape.len() {
                return Err(invalid(&format!(
                    "port {name:?} requires {rank} dimension slots; received {capacity}"
                )));
            }
            for (i, dim) in shape.iter().enumerate() {
                // SAFETY: rank is bounded by the supplied array capacity.
                unsafe { dimensions.add(i).write(extent(*dim)?) };
            }
        }
        *port = NxrtPort {
            name: name.as_ptr(),
            name_len: name.len(),
            data_type: value.tensor_dtype().map_or(0, |d| d.to_onnx()),
            rank,
        };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_do_not_alias_zero_or_other_symbols() {
        assert_eq!(extent(Dim::Static(0)).unwrap(), 0);
        assert_eq!(extent(Dim::Symbolic(nxrt_ir::SymbolId(0))).unwrap(), -1);
        assert_eq!(
            extent(Dim::Symbolic(nxrt_ir::SymbolId(u32::MAX))).unwrap(),
            -4294967296
        );
    }
}
