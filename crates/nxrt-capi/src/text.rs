//! Local tokenizer bindings. No Hub access, sampling or generation policy.
use super::{OrtErrorCode, OrtStatus, OrtValue, Tensor, guard, session_err};
use std::ptr;
use tokenizers::{DecodeOptions, EncodeOptions};

/// Opaque local tokenizer. Release once with nxrt_tokenizer_release.
pub struct NxrtTokenizer(tokenizers::Tokenizer);

type Failure = (OrtErrorCode, String);

fn invalid(e: impl std::fmt::Display) -> Failure {
    (OrtErrorCode::InvalidArgument, format!("Tokenizer: {e}"))
}

// SAFETY: the caller provides a writable slot disjoint from all inputs.
unsafe fn slot<'a, T>(out: *mut *mut T) -> Result<&'a mut *mut T, Failure> {
    // SAFETY: the caller guarantees unique access for the duration of the call.
    let out = unsafe { out.as_mut() }.ok_or_else(|| invalid("provide an output slot"))?;
    *out = ptr::null_mut();
    Ok(out)
}

// SAFETY: nonempty inputs must point to a single live, aligned allocation.
unsafe fn input<'a, T>(data: *const T, count: usize) -> Result<&'a [T], Failure> {
    if count == 0 {
        return Ok(&[]);
    }
    if data.is_null() || count > isize::MAX as usize / size_of::<T>() {
        return Err(invalid("provide a valid input buffer and length"));
    }
    // SAFETY: the caller guarantees the backing storage and the span is addressable.
    Ok(unsafe { std::slice::from_raw_parts(data, count) })
}

/// Parse a trusted, caller-bounded Hugging Face tokenizer.json in memory.
/// The input may be freed after return.
///
/// # Safety
/// Supply length readable bytes and a disjoint writable output slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_tokenizer_create(
    json: *const u8,
    length: usize,
    out: *mut *mut NxrtTokenizer,
) -> *mut OrtStatus {
    // SAFETY: the caller supplies the input bytes and disjoint output slot.
    guard(|| unsafe {
        let out = slot(out)?;
        let tokenizer = tokenizers::from_bytes(input(json, length)?).map_err(invalid)?;
        *out = Box::into_raw(Box::new(NxrtTokenizer(tokenizer)));
        Ok(())
    })
}

/// Encode UTF-8 bytes (embedded NUL allowed) to an owned rank-one INT64 tensor.
/// Set add_special to 1 to request the configured postprocessor's special tokens.
/// Release the result with nxrt_release_value.
///
/// # Safety
/// Supply a live tokenizer, length readable bytes and a disjoint writable slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_tokenizer_encode(
    tokenizer: *const NxrtTokenizer,
    text: *const u8,
    length: usize,
    add_special: u8,
    out: *mut *mut OrtValue,
) -> *mut OrtStatus {
    // SAFETY: the handle, bytes and separate output satisfy the documented contract.
    guard(|| unsafe {
        let out = slot(out)?;
        let tokenizer = tokenizer
            .as_ref()
            .ok_or_else(|| invalid("missing tokenizer"))?;
        let text = std::str::from_utf8(input(text, length)?).map_err(invalid)?;
        let options = EncodeOptions::default().with_add_special_tokens(add_special != 0);
        let encoded = tokenizer.0.encode(text, &options).wait().map_err(invalid)?;
        let [row] = encoded.as_slice() else {
            return Err(invalid(
                "expected a single encoding, disable overflow or batching",
            ));
        };
        let ids: Vec<_> = row.ids().iter().map(|&id| i64::from(id)).collect();
        let inner = Tensor::from_i64(&[ids.len()], &ids).map_err(|e| session_err(e.into()))?;
        *out = Box::into_raw(Box::new(OrtValue { inner }));
        Ok(())
    })
}

/// Decode an ID sequence to an owned rank-one UINT8 tensor of exact UTF-8 bytes.
/// Set skip_special to 1 to omit special tokens. Release with nxrt_release_value.
///
/// # Safety
/// Supply a live tokenizer, count readable aligned IDs and a disjoint writable slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_tokenizer_decode(
    tokenizer: *const NxrtTokenizer,
    ids: *const i64,
    count: usize,
    skip_special: u8,
    out: *mut *mut OrtValue,
) -> *mut OrtStatus {
    // SAFETY: the handle, IDs and separate output satisfy the documented contract.
    guard(|| unsafe {
        let out = slot(out)?;
        let tokenizer = tokenizer
            .as_ref()
            .ok_or_else(|| invalid("missing tokenizer"))?;
        let ids = input(ids, count)?
            .iter()
            .map(|&id| {
                u32::try_from(id)
                    .ok()
                    .filter(|&id| tokenizer.0.id_to_token(id).is_some())
                    .ok_or_else(|| invalid(format!("ID {id} is outside the vocabulary")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let options = DecodeOptions::default().with_skip_special_tokens(skip_special != 0);
        let text = tokenizer.0.decode(&ids, &options).map_err(invalid)?;
        let inner = Tensor::from_raw(nxrt_ir::DataType::Uint8, vec![text.len()], text.as_bytes())
            .map_err(|e| session_err(e.into()))?;
        *out = Box::into_raw(Box::new(OrtValue { inner }));
        Ok(())
    })
}

/// Release a tokenizer or accept null.
///
/// # Safety
/// A non-null handle must be live, with no concurrent or subsequent users.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_tokenizer_release(tokenizer: *mut NxrtTokenizer) {
    if !tokenizer.is_null() {
        // SAFETY: ownership transfers back once.
        drop(unsafe { Box::from_raw(tokenizer) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{nxrt_release_status, nxrt_release_value};

    #[test]
    fn round_trip_and_failed_publication() {
        let json = br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"a\u0000b":1},"unk_token":"[UNK]"}}"#;
        let mut tokenizer = ptr::null_mut();
        let mut result = ptr::null_mut();
        // SAFETY: all buffers are live for the calls and handles are released once.
        unsafe {
            assert!(nxrt_tokenizer_create(json.as_ptr(), json.len(), &mut tokenizer).is_null());
            assert!(
                nxrt_tokenizer_encode(tokenizer, b"a\0b".as_ptr(), 3, 0, &mut result).is_null()
            );
            assert_eq!((*result).inner.as_bytes(), 1i64.to_le_bytes());
            nxrt_release_value(result);
            assert!(nxrt_tokenizer_decode(tokenizer, [1i64].as_ptr(), 1, 0, &mut result).is_null());
            assert_eq!((*result).inner.as_bytes(), b"a\0b");
            nxrt_release_value(result);
            for id in [-1i64, 2, i64::MAX] {
                let err = nxrt_tokenizer_decode(tokenizer, &id, 1, 0, &mut result);
                assert!(!err.is_null() && result.is_null());
                nxrt_release_status(err);
            }
            let err = nxrt_tokenizer_encode(tokenizer, [255].as_ptr(), 1, 0, &mut result);
            assert!(!err.is_null() && result.is_null());
            nxrt_release_status(err);
            assert!(nxrt_tokenizer_decode(tokenizer, ptr::null(), 0, 0, &mut result).is_null());
            nxrt_tokenizer_release(tokenizer);
            assert!((*result).inner.as_bytes().is_empty());
            nxrt_release_value(result);
            let err = nxrt_tokenizer_create(ptr::null(), 1, &mut tokenizer);
            assert!(!err.is_null() && tokenizer.is_null());
            nxrt_release_status(err);
        }
    }
}
