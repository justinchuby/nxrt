/* Generated from nxrt-genai-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef ONNX_GENAI_H
#define ONNX_GENAI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 Opaque handle to a loaded generation engine.
 */
typedef struct OgeEngine OgeEngine;

/*
 Opaque handle to a boxed foreign sampler.
 */
typedef struct OgeSampler OgeSampler;

/*
 C callback that selects a token id from processed logits.

 Arguments:
 * `user_data` — the pointer supplied in [`OgeSamplerVTable::user_data`].
 * `logits` / `logits_len` — the post-processor logits for the current step
   (length is the vocabulary size). Filtered-out tokens are `-inf`.
 * `generated` / `generated_len` — token ids generated so far this request.
 * `step` — 0-based decode step index.

 Returns the chosen token id. It must be a valid index into `logits`
 (`0 <= token < logits_len`); an invalid index fails generation before token publication.
 */
typedef uint32_t (*OgeSampleFn)(void *user_data,
                                const float *logits,
                                size_t logits_len,
                                const uint32_t *generated,
                                size_t generated_len,
                                size_t step);

/*
 Optional destructor for [`OgeSamplerVTable::user_data`], invoked once when the
 sampler is dropped (via `oge_sampler_free` or after generation consumes it).
 */
typedef void (*OgeFreeFn)(void *user_data);

/*
 `#[repr(C)]` description of a foreign sampler.
 */
typedef struct OgeSamplerVTable {
  /*
   Opaque state passed back to every callback. May be null.
   */
  void *user_data;
  /*
   Required token-selection callback.
   */
  OgeSampleFn sample;
  /*
   Optional NUL-terminated name (borrowed, copied on construction). May be
   null, in which case the sampler is named `"foreign"`.
   */
  const char *name;
  /*
   Optional destructor for `user_data`; null means the library never frees it.
   */
  OgeFreeFn free;
} OgeSamplerVTable;

/*
 Borrow the most recent error message for the calling thread as a
 NUL-terminated C string, or `NULL` if the last call on this thread succeeded.

 The pointer is owned by the library and valid until the next fallible call on
 the same thread. Do **not** free it.

 # Safety
 Trivially safe; returns a borrowed pointer or null.
 */
const char *oge_last_error(void);

/*
 Create a sampler from a vtable. Returns null on failure (see
 [`oge_last_error`]). Free with `oge_sampler_free`, or hand it to
 `oge_engine_generate_with_sampler`, which consumes it.

 # Safety
 Provide a non-null sample function. Keep callbacks and user data valid
 on the generation and destruction threads until the sampler is dropped.
 Callbacks must never unwind or retain borrowed arrays. A non-null name
 must be a NUL-terminated string valid through this call.
 */
struct OgeSampler *oge_sampler_new(struct OgeSamplerVTable vtable);

/*
 Free a sampler created by `oge_sampler_new` that was **not** consumed by a
 generation call. Null-tolerant. Invokes the vtable's `free`, if any.

 # Safety
 `sampler` must be null or a pointer previously returned by `oge_sampler_new`
 and not yet freed/consumed.
 */
void oge_sampler_free(struct OgeSampler *sampler);

/*
 Load a model directory into an engine. Returns null on failure (see
 [`oge_last_error`]). Free with `oge_engine_free`.

 # Safety
 `model_dir` must be a valid NUL-terminated UTF-8 path.
 */
struct OgeEngine *oge_engine_load(const char *model_dir);

/*
 Free an engine created by `oge_engine_load`. Null-tolerant.

 # Safety
 `engine` must be null or a pointer previously returned by `oge_engine_load`
 and not yet freed.
 */
void oge_engine_free(struct OgeEngine *engine);

/*
 Generate text with the engine's default sampler (greedy/categorical per the
 request options). Returns a heap `char*` (free with `oge_string_free`) or null
 on failure (see [`oge_last_error`]). `max_new_tokens == 0` keeps the request
 default.

 # Safety
 `engine` must be a valid engine pointer; `prompt` a valid NUL-terminated
 UTF-8 string.
 */
char *oge_engine_generate(struct OgeEngine *engine, const char *prompt, size_t max_new_tokens);

/*
 Generate text using a caller-supplied sampler. **Consumes `sampler`** (it is
 freed by this call, success or failure); do not use or free it afterwards.
 Returns a heap `char*` (free with `oge_string_free`) or null on failure.

 # Safety
 `engine` must be a valid engine pointer; `prompt` a valid NUL-terminated
 UTF-8 string; `sampler` a pointer from `oge_sampler_new` not yet freed/consumed.
 */
char *oge_engine_generate_with_sampler(struct OgeEngine *engine,
                                       const char *prompt,
                                       size_t max_new_tokens,
                                       struct OgeSampler *sampler);

/*
 Free a `char*` returned by any function in this library. Null-tolerant.

 # Safety
 `text` must be null or a pointer previously returned by this library and not
 yet freed.
 */
void oge_string_free(char *text);

#ifdef __cplusplus
}
#endif

#endif /* ONNX_GENAI_H */
