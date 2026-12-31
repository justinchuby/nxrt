//! Borrowed PCM windows for offline and live utterance detection.
use super::{OrtStatus, create, failed, guard, invalid};
use nxrt_engine::transcription::utterances::Utterances;

pub struct NxrtUtterances(Utterances);

#[repr(C)]
pub struct NxrtUtterance {
    pub samples: *const f32,
    pub count: usize,
    pub start: u64,
    pub end: u64,
    pub is_final: i32,
}

/// Open a mono PCM segmenter from a UTF-8 JSON policy. Limit bounds the
/// utterance in samples. The extra framing buffer holds at most packet_limit.
/// # Safety
/// Supply readable bytes and two disjoint writable output slots through return.
/// Serialize use and release of the returned handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_create_utterances(
    policy: *const u8,
    len: usize,
    rate: u32,
    limit: usize,
    packet_limit: *mut usize,
    out: *mut *mut NxrtUtterances,
) -> *mut OrtStatus {
    // SAFETY: borrowed document and output slots per contract.
    unsafe {
        create(out, || {
            let packet_limit = packet_limit
                .as_mut()
                .ok_or_else(|| invalid("provide a packet limit slot"))?;
            if policy.is_null() || len == 0 || len > isize::MAX as usize {
                return Err(invalid("provide a nonempty utterance policy document"));
            }
            let inner = Utterances::open(std::slice::from_raw_parts(policy, len), rate, limit)
                .map_err(failed)?;
            *packet_limit = inner.packet_limit();
            Ok(NxrtUtterances(inner))
        })
    }
}

/// Pass at most packet_limit samples. Zero count seals input and flushes the
/// tail. A null output samples pointer means no utterance yet. Copy the
/// returned samples before the next call or release. End includes trimmed silence.
/// # Safety
/// Exclusively borrow a live handle and distinct output slot. Supply count
/// readable aligned floats disjoint from the segmenter, or null for EOF.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_push_utterances(
    stream: *mut NxrtUtterances,
    samples: *const f32,
    count: usize,
    out: *mut NxrtUtterance,
) -> *mut OrtStatus {
    guard(|| {
        // SAFETY: caller provides disjoint live storage.
        let (Some(stream), Some(out)) = (unsafe { (stream.as_mut(), out.as_mut()) }) else {
            return Err(invalid("provide an open segmenter and utterance slot"));
        };
        let pcm = if count == 0 {
            &[][..]
        } else {
            if samples.is_null() || count > stream.0.packet_limit() {
                return Err(invalid(format!(
                    "provide up to {} samples per packet",
                    stream.0.packet_limit()
                )));
            }
            // SAFETY: the packet limit fits a reserved Vec<f32> and the caller
            // lends the packet for the duration of this call.
            unsafe { std::slice::from_raw_parts(samples, count) }
        };
        *out = match stream.0.push(pcm).map_err(failed)? {
            Some(event) => NxrtUtterance {
                samples: event.audio.as_ptr(),
                count: event.audio.len(),
                start: event.start,
                end: event.end,
                is_final: i32::from(event.is_final),
            },
            None => NxrtUtterance {
                samples: std::ptr::null(),
                count: 0,
                start: 0,
                end: 0,
                is_final: 0,
            },
        };
        Ok(())
    })
}

/// # Safety
/// Release once after all calls and borrows end. Null is accepted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_release_utterances(stream: *mut NxrtUtterances) {
    if !stream.is_null() {
        // SAFETY: sole ownership returns to Rust.
        drop(unsafe { Box::from_raw(stream) });
    }
}
