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
