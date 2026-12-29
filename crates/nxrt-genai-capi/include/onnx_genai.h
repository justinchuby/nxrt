/* Generated from nxrt-genai-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef ONNX_GENAI_H
#define ONNX_GENAI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 The sole terminal outcome. Error details are available via oge_last_error.
 */
typedef enum OgeFinish {
  OGE_FINISH_ERROR = 0,
  OGE_FINISH_CANCELLED = 1,
  OGE_FINISH_MAX_TOKENS = 2,
  OGE_FINISH_EOS = 3,
  OGE_FINISH_STOP_SEQUENCE = 4,
  OGE_FINISH_LENGTH = 5,
  OGE_FINISH_INDENTATION_LIMIT = 6,
  OGE_FINISH_PREDICTION_TIME_LIMIT = 7,
  OGE_FINISH_TOOL_CALLS = 8,
  OGE_FINISH_OTHER = 9,
} OgeFinish;

/*
 Opaque handle to a loaded generation engine.
 */
typedef struct OgeEngine OgeEngine;

/*
 A single-use cancellation handle independent of engine lifetime.
 */
typedef struct OgeGeneration OgeGeneration;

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
 Unverified directory facts. Member sizes do not predict resident memory.
 */
typedef struct OgePackagePreview {
  size_t entries;
  uint64_t declared_bytes;
  uint8_t has_manifest;
  size_t metadata_documents;
} OgePackagePreview;

/*
 Borrowed incremental UTF-8, possibly empty or containing NUL. Copy before
 returning. Return zero to stop delivery, nonzero to accept another event.
 Calls are serial and synchronous. Blocking applies backpressure.
 */
typedef uint8_t (*OgeTokenFn)(void *user_data,
                              uint32_t token_id,
                              const uint8_t *text,
                              size_t text_len);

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
 Inspect an exact archive suffix of at most 256 KiB. Returns 1 on success,
 0 with oge_last_error on failure. Never use a preview as load authorization.

 # Safety
 tail must point to len readable bytes and out to separate writable storage.
 */
int32_t oge_preview_package(const uint8_t *tail,
                            size_t len,
                            uint64_t total,
                            struct OgePackagePreview *out);

/*
 Validate the default managed text workflow declarations without binding
 sessions or running kernels. Returns 1 on success, 0 with oge_last_error
 on failure. Loading revalidates the package and may still fail.

 # Safety
 path must be a valid NUL-terminated UTF-8 package path.
 */
int32_t oge_check_text_generation(const char *path);

/*
 Load a model directory or managed .nxrtpackage default text workflow.
 Returns null on failure (see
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

/*
 Allocate a fresh request for oge_engine_stream. Free with oge_generation_free.
 # Safety
 Use a live, idle engine on its owner thread.
 */
struct OgeGeneration *oge_generation_new(const struct OgeEngine *engine);

/*
 Request cancellation from any thread, even before streaming starts.
 An in-flight callback may finish. Already committed output stays committed.
 # Safety
 The request must be null or live through this call.
 */
void oge_generation_cancel(const struct OgeGeneration *request);

/*
 Release a request. Null-tolerant.
 # Safety
 Free once, after streaming and all cancellation calls have returned.
 */
void oge_generation_free(struct OgeGeneration *request);

/*
 Run one independent text request on the engine owner thread. Native
 streaming commits prefixes. Transactional workflows can defer delivery
 until turn commit. Returns exactly one terminal outcome.
 # Safety
 Use an exclusively held live engine and a fresh request created for it.
 Supply prompt_len readable UTF-8 bytes, a positive token limit and a
 callback with user_data valid for serial use by the generation thread
 through return. Never unwind, reenter or free the engine in the callback.
 Cancellation is allowed, including from the callback.
 */
enum OgeFinish oge_engine_stream(struct OgeEngine *engine,
                                 const struct OgeGeneration *request,
                                 const uint8_t *prompt,
                                 size_t prompt_len,
                                 size_t max_new_tokens,
                                 OgeTokenFn callback,
                                 void *user_data);

/*
 Stream a complete JSON array of text messages using package.prompt_template.
 Each message must contain only role (system, user or assistant) and content
 (a string). Supply 1 to 4096 messages in at most 1 MiB of UTF-8.
 # Safety
 The engine, request, input bytes and callback obey oge_engine_stream's
 lifetime, exclusivity and cancellation requirements.
 */
enum OgeFinish oge_engine_stream_chat(struct OgeEngine *engine,
                                      const struct OgeGeneration *request,
                                      const uint8_t *prompt,
                                      size_t prompt_len,
                                      size_t max_new_tokens,
                                      OgeTokenFn callback,
                                      void *user_data);

#ifdef __cplusplus
}
#endif

#endif /* ONNX_GENAI_H */
