/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef NXRT_WORKFLOW_H
#define NXRT_WORKFLOW_H

#include "nxrt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum NxrtFinish {
  NXRT_FINISH_NONE = 0,
  NXRT_FINISH_MAX_TOKENS = 1,
  NXRT_FINISH_EOS = 2,
  NXRT_FINISH_STOP_SEQUENCE = 3,
  NXRT_FINISH_LENGTH = 4,
  NXRT_FINISH_INDENTATION_LIMIT = 5,
  NXRT_FINISH_PREDICTION_TIME_LIMIT = 6,
  NXRT_FINISH_TOOL_CALLS = 7,
  NXRT_FINISH_OTHER = 8,
} NxrtFinish;

typedef struct NxrtCaption NxrtCaption;

/*
 An independent UTF-8 result that can outlive the decoder.
 */
typedef struct NxrtGeneratedText NxrtGeneratedText;

typedef struct NxrtJournal NxrtJournal;

/*
 One owner-thread handle. Preparation consumes the inspection in place.
 */
typedef struct NxrtModel NxrtModel;

typedef struct NxrtPreviewLease NxrtPreviewLease;

/*
 One ordered mono PCM stream. Keep filter history until EOF.
 */
typedef struct NxrtResampler NxrtResampler;

typedef struct NxrtSampler NxrtSampler;

typedef struct NxrtStreamRun NxrtStreamRun;

typedef struct NxrtStreamWait NxrtStreamWait;

typedef struct NxrtTextStep NxrtTextStep;

typedef struct NxrtUtterances NxrtUtterances;

typedef struct NxrtWorkflow NxrtWorkflow;

/*
 Unverified archive directory facts. Declared bytes do not predict resident memory.
 */
typedef struct NxrtPackagePreview {
  size_t entries;
  uint64_t declared_bytes;
  uint8_t has_manifest;
  size_t metadata_documents;
} NxrtPackagePreview;

/*
 Choose one valid vocabulary ID from the processed logits. Borrow both
 arrays only for this invocation. The generated prefix excludes the prompt.
 */
typedef uint32_t (*NxrtSampleFn)(void *user_data,
                                 const float *logits,
                                 size_t logits_len,
                                 const uint32_t *generated,
                                 size_t generated_len,
                                 size_t step);

typedef void (*NxrtSamplerFreeFn)(void *user_data);

typedef struct NxrtSamplerVTable {
  void *user_data;
  NxrtSampleFn sample;
  const char *name;
  NxrtSamplerFreeFn free;
} NxrtSamplerVTable;

/*
 kind: 0 end, 1 materialized, 2 event, 3 revision v1, 4 commit.
 operation: 0 none, 1 append, 2 replace, 3 retract, 4 finalize.
 Sequence applies to events and revisions. Revision, lineage and base apply
 to revisions. Transaction applies to revisions and commits, baseline to commits.
 A provisional record is confirmed by the later commit in this same journal.
 */
typedef struct NxrtPublication {
  int32_t kind;
  int32_t operation;
  int32_t provisional;
  const uint8_t *output;
  size_t output_len;
  const uint8_t *stream;
  size_t stream_len;
  uint64_t sequence;
  uint64_t revision;
  uint64_t lineage;
  uint64_t base;
  uint64_t transaction;
  uint64_t baseline;
  struct NxrtValue *payload;
} NxrtPublication;

/*
 Kind 0 pending, 1 committed, 2 aborted. Reason 1 execution, 2 cancellation,
 3 commit failure. For a failed operation retrieve the cause via nxrt_stream_outcome.
 */
typedef struct NxrtDecision {
  int32_t kind;
  int32_t reason;
  uint64_t transaction;
  uint64_t baseline;
  size_t streams;
} NxrtDecision;

typedef struct NxrtBaselineCursor {
  const uint8_t *output;
  size_t output_len;
  const uint8_t *stream;
  size_t stream_len;
  uint64_t head;
  uint64_t sequence;
  uint64_t lineage;
  int32_t closed;
} NxrtBaselineCursor;

typedef struct NxrtSpeechOptions {
  uint64_t origin;
  uint32_t sample_rate;
  const char *language;
  const char *mode;
  int32_t timing;
  /*
   Set to one to convert continuous source PCM to the frontend rate.
   */
  int32_t resample;
  size_t max_window_samples;
  size_t input_items;
  size_t input_bytes;
  size_t output_items;
  size_t output_bytes;
} NxrtSpeechOptions;

typedef struct NxrtCaptionInfo {
  uint64_t context_start;
  uint64_t coverage_start;
  uint64_t end;
  uint32_t sample_rate;
  int32_t stop;
  const uint8_t *text;
  size_t text_len;
  int32_t has_timing;
  size_t units;
} NxrtCaptionInfo;

typedef struct NxrtStreamLimits {
  size_t input_items;
  size_t input_bytes;
  size_t output_items;
  size_t output_bytes;
} NxrtStreamLimits;

/*
 Peaks include leased payloads. Blocked counts measure attempts, including
 retries. Times are nanoseconds, or -1 when the interval was not observed.
 */
typedef struct NxrtStreamMetrics {
  size_t input_peak_items;
  size_t input_peak_bytes;
  uint64_t input_accepted;
  uint64_t input_blocked;
  size_t output_peak_items;
  size_t output_peak_bytes;
  uint64_t output_accepted;
  uint64_t output_blocked;
  int64_t first_publication_ns;
  int64_t cancellation_to_outcome_ns;
} NxrtStreamMetrics;

/*
 Positive bounds for rendering a package-owned conversation template.
 Optional tools_json is a NUL-terminated UTF-8 JSON tool declaration.
 */
typedef struct NxrtChatOptions {
  size_t max_rendered_bytes;
  uint64_t max_operations;
  const char *tools_json;
} NxrtChatOptions;

typedef struct NxrtStepInfo {
  /*
   1 appends a transducer delta.
   3 delivers an ID, consumed rows and optional replacement text.
   4 appends an incremental decoder fragment and delivers its token ID.
   */
  int32_t operation;
  /*
   Decoder terminal reason at status 2.
   */
  enum NxrtFinish finish;
  const uint8_t *text;
  size_t text_len;
  uint64_t elapsed_ns;
  /*
   Set on final padding steps of an append stream.
   */
  int32_t flushing;
  /*
   Token fields. Stop tokens leave the text unchanged.
   */
  uint32_t token;
  int32_t stopped;
  int32_t changed;
  size_t rows;
  size_t feedback_bytes;
} NxrtStepInfo;

typedef struct NxrtUtterance {
  const float *samples;
  size_t count;
  uint64_t start;
  uint64_t end;
  int32_t is_final;
} NxrtUtterance;

/*
 Open a CPU workflow directory or package. Null entry selects the root.
 Set capacity to zero for ordinary directory execution. A positive slot
 capacity, an explicit entry or an archive selects the managed loader
 (one slot position by default).
 Only admission and model load limits are taken from options.
 Set feedback to 1 to retain matching application input/output names
 between turns, initialized to zeros with empty symbolic dimensions.
 # Safety
 Borrow UTF-8 strings and optional options through return. Supply a writable
 out slot. Serialize all use and release on the creating thread.
 */
struct NxrtStatus *nxrt_create_workflow(const char *path,
                                        const char *entry,
                                        size_t capacity,
                                        int32_t feedback,
                                        const struct NxrtSessionOptions *options,
                                        struct NxrtWorkflow **out);

/*
 Execute one turn. Release each successful output with nxrt_release_value.
 Reset after an execution failure before reusing a sequence.
 # Safety
 Borrow an exclusive live workflow, counted arrays of UTF-8 names and
 tensor handles, and n_outputs disjoint writable slots through return.
 */
struct NxrtStatus *nxrt_run_workflow(struct NxrtWorkflow *workflow,
                                     const char *const *input_names,
                                     const struct NxrtValue *const *input_values,
                                     size_t n_inputs,
                                     const char *const *output_names,
                                     size_t n_outputs,
                                     struct NxrtValue **out_values);

/*
 Begin a new sequence while retaining compiled graphs.
 # Safety
 Borrow an exclusive live workflow for this call.
 */
struct NxrtStatus *nxrt_reset_workflow(struct NxrtWorkflow *workflow);

/*
 Read optional vocabulary size (zero when absent), EOS membership for token
 and retained feedback payload size.
 # Safety
 Borrow the workflow and three writable scalar slots through return.
 */
struct NxrtStatus *nxrt_workflow_info(const struct NxrtWorkflow *workflow,
                                      int64_t token,
                                      size_t *vocabulary,
                                      int32_t *stop,
                                      size_t *bytes);

/*
 # Safety
 Pass null or a live workflow exactly once on its owning thread.
 */
void nxrt_release_workflow(struct NxrtWorkflow *workflow);

/*
 Inspect an exact archive suffix of at most 256 KiB. Load the complete
 verified package before trusting these claims.
 # Safety
 Borrow len readable tail bytes and a disjoint writable out slot.
 */
struct NxrtStatus *nxrt_preview_package(const uint8_t *tail,
                                        size_t len,
                                        uint64_t total,
                                        struct NxrtPackagePreview *out);

/*
 Check a local package's default text generation entry without creating sessions.
 # Safety
 Borrow a NUL-terminated UTF-8 path for the duration of the call.
 */
struct NxrtStatus *nxrt_check_text_generation(const char *path);

/*
 Read bounded local workflow declarations without opening graphs or weights.
 Resolve the session device request against the managed owner. Descriptors
 expose strict exclusions, permitted fallback and workflow I/O estimates.
 Omit exact v3 driver contracts (namespace.name@revision) during inspection
 and preparation. Required omissions prevent preparation.
 # Safety
 Borrow disabled_count UTF-8 C strings (array may be null for zero).
 Borrow a UTF-8 path and optional options and provide a writable out slot.
 Serialize all use and release on the creating thread.
 */
struct NxrtStatus *nxrt_inspect_workflow_model(const char *path,
                                               const struct NxrtSessionOptions *options,
                                               const char *const *disabled_drivers,
                                               size_t disabled_count,
                                               struct NxrtModel **out);

/*
 Borrow UTF-8 JSON descriptors through model release. The bytes are not NUL terminated.
 # Safety
 Provide a live model and disjoint writable data and size slots.
 */
struct NxrtStatus *nxrt_workflow_model_descriptors(const struct NxrtModel *model,
                                                   const uint8_t **data,
                                                   size_t *size);

/*
 Prepare a tensor input contract once. A null entry selects the compatible default.
 Select nxrt.tensor, nxrt.projection, nxrt.publications or a finite task contract advertised during inspection.
 On failure release the model and inspect again.
 # Safety
 Borrow an exclusive model, a UTF-8 contract ID and optional UTF-8 entry key through return.
 */
struct NxrtStatus *nxrt_prepare_tensor_model(struct NxrtModel *model,
                                             const char *entry,
                                             const char *contract,
                                             uint32_t version);

/*
 Execute an independent finite tensor call. Release each result with nxrt_release_value.
 Null projection uses the prepared entry. A name selects a direct v3 projection
 of that entry for this call, without reopening the package.
 # Safety
 Borrow an exclusive prepared model, an optional UTF-8 projection key, counted arrays of UTF-8 names and
 live tensor handles, and n_outputs disjoint writable slots through return.
 */
struct NxrtStatus *nxrt_run_tensor_model(struct NxrtModel *workflow,
                                         const char *projection,
                                         const char *const *input_names,
                                         const struct NxrtValue *const *input_values,
                                         size_t n_inputs,
                                         const char *const *output_names,
                                         size_t n_outputs,
                                         struct NxrtValue **out_values);

/*
 # Safety
 Release a live model once on the owner thread after all calls finish, or pass null.
 */
void nxrt_release_workflow_model(struct NxrtModel *model);

/*
 Open an independent decoder directory or managed text package on a worker.
 Release the model with nxrt_release_workflow_model. This explicit decoder
 binding has no inspected tensor descriptors.
 # Safety
 Borrow a UTF-8 path and writable output slot. Serialize model calls and release.
 */
struct NxrtStatus *nxrt_open_decoder(const char *path, struct NxrtModel **out);

/*
 Start an independent decoder turn. Supply raw UTF-8 (chat = 0) or a
 complete JSON message array for the package template (chat = 1).
 Use nxrt_text_next with a stream waiter. Output credit includes held steps.
 # Safety
 Borrow an idle decoder exclusively, length readable bytes and a disjoint
 output slot until return. Release the run with nxrt_release_stream_run.
 */
struct NxrtStatus *nxrt_start_decoder(struct NxrtModel *model,
                                      const uint8_t *prompt,
                                      size_t length,
                                      int32_t chat,
                                      size_t max_new_tokens,
                                      size_t items,
                                      size_t bytes,
                                      struct NxrtStreamRun **out);

/*
 Transfer user_data on success only. The optional name is copied.
 # Safety
 Provide a writable output and a valid sample callback. Callbacks must be
 safe on the owner or releasing thread, never unwind, retain borrowed arrays
 or reenter the model. Keep callbacks and data live through destruction.
 A non-null name must point to a NUL-terminated UTF-8 string.
 */
struct NxrtStatus *nxrt_create_sampler(struct NxrtSamplerVTable table, struct NxrtSampler **out);

/*
 # Safety
 Release an unused sampler once or pass null. Generation consumes its sampler.
 */
void nxrt_release_sampler(struct NxrtSampler *sampler);

/*
 Collect one turn. A null sampler uses engine selection. A supplied sampler
 is consumed even on failure, including invalid model, prompt or output.
 # Safety
 Exclusively borrow a decoder, a UTF-8 C string and disjoint output slot.
 Transfer a fresh sampler or null. Release the result with nxrt_release_generated_text.
 */
struct NxrtStatus *nxrt_generate_decoder(struct NxrtModel *model,
                                         const char *prompt,
                                         size_t max_new_tokens,
                                         struct NxrtSampler *sampler,
                                         struct NxrtGeneratedText **out);

/*
 Borrow UTF-8 bytes, including any embedded NUL, until the result is released.
 # Safety
 Provide a live result and writable, disjoint byte pointer and length slots.
 */
struct NxrtStatus *nxrt_generated_text_bytes(const struct NxrtGeneratedText *result,
                                             const uint8_t **bytes,
                                             size_t *len);

/*
 # Safety
 Release an owned result once after reading it or pass null.
 */
void nxrt_release_generated_text(struct NxrtGeneratedText *result);

/*
 Prepare an entry that declares provisional revisions.
 # Safety
 Exclusively borrow the inspection on its owner thread. Entry is null or a live UTF-8 key.
 */
struct NxrtStatus *nxrt_prepare_preview(struct NxrtModel *model, const char *entry);

/*
 Start with complete fixed arguments. Journal and output queue limits are independent.
 # Safety
 Exclusively borrow the prepared model on its owner thread. Provide counted live
 tensor bindings with UTF-8 names and a disjoint writable output slot.
 */
struct NxrtStatus *nxrt_start_preview(struct NxrtModel *model,
                                      const struct NxrtTensorInput *feeds,
                                      size_t count,
                                      size_t journal_items,
                                      size_t journal_bytes,
                                      size_t queue_items,
                                      size_t queue_bytes,
                                      struct NxrtStreamRun **out);

/*
 Status 0 pending, 1 revision, 2 terminal. On terminal read nxrt_preview_decision.
 Names are borrowed from the lease. Release the payload separately with nxrt_release_value.
 # Safety
 Use one reader with a live run and three disjoint writable output slots.
 */
struct NxrtStatus *nxrt_preview_next(const struct NxrtStreamRun *run,
                                     struct NxrtPreviewLease **lease,
                                     struct NxrtPublication *out,
                                     int32_t *status);

/*
 # Safety
 Release a returned lease once after reading its borrowed names.
 */
void nxrt_release_preview_lease(struct NxrtPreviewLease *lease);

/*
 Read the authoritative decision even after cancelling with an outstanding lease.
 # Safety
 Borrow a live preview run and disjoint writable decision slot.
 */
struct NxrtStatus *nxrt_preview_decision(const struct NxrtStreamRun *run, struct NxrtDecision *out);

/*
 Read a zero-based rollback cursor. The run owns both names until release.
 # Safety
 Borrow a live preview run and independent writable cursor.
 */
struct NxrtStatus *nxrt_preview_cursor(const struct NxrtStreamRun *run,
                                       size_t index,
                                       struct NxrtBaselineCursor *out);

/*
 Run one independent nxrt.publications call with positive item and logical
 tensor byte limits. Success returns the committed journal in emitted order.
 # Safety
 Exclusively borrow a prepared model, readable inputs with UTF-8 names and
 live tensors and a writable out slot. Use and release on the owner thread.
 */
struct NxrtStatus *nxrt_run_publications(struct NxrtModel *model,
                                         const struct NxrtTensorInput *feeds,
                                         size_t count,
                                         size_t items,
                                         size_t bytes,
                                         struct NxrtJournal **out);

/*
 Read one record. Output and stream are UTF-8 borrowed until journal release.
 Each non-null payload is independently owned. Release it with nxrt_release_value.
 At end, subsequent reads also return kind zero.
 # Safety
 Exclusively borrow a live journal and provide a disjoint writable record.
 */
struct NxrtStatus *nxrt_next_publication(struct NxrtJournal *journal, struct NxrtPublication *out);

/*
 # Safety
 Transfer a live journal exactly once on its owner thread, or pass null.
 */
void nxrt_release_journal(struct NxrtJournal *journal);

/*
 Consume the inspection and load a reusable paired speech owner.
 # Safety
 Exclusively borrow a live inspected model on its owner thread.
 */
struct NxrtStatus *nxrt_prepare_speech(struct NxrtModel *model);

/*
 Prepare paired speech by public interface key. Null requests automatic resolution.
 # Safety
 Exclusively borrow an inspected model on the owner thread and borrow
 a null or NUL-terminated UTF-8 entry through return.
 */
struct NxrtStatus *nxrt_prepare_speech_entry(struct NxrtModel *model, const char *entry);

/*
 Start one exclusive windowed run before opening capture. Null language
 selects automatic detection and null mode selects the package default.
 # Safety
 Exclusively borrow a prepared model on its owner thread. Borrow options
 and optional UTF-8 strings through return. Provide an independent out slot.
 */
struct NxrtStatus *nxrt_start_speech(struct NxrtModel *model,
                                     const struct NxrtSpeechOptions *options,
                                     struct NxrtStreamRun **out);

/*
 Nonblocking mono f32 send. Status 1 accepts a copy, 0 would block,
 2 means closed. Retry the same packet after credit on 0.
 # Safety
 Borrow a live run, count readable aligned samples and a writable status.
 Use one ordered producer, which may run concurrently with the reader.
 */
struct NxrtStatus *nxrt_speech_send(const struct NxrtStreamRun *run,
                                    uint64_t offset,
                                    const float *samples,
                                    size_t count,
                                    int32_t *status);

/*
 Status 0 would block, 1 returns an owned caption, 2 completed,
 3 cancelled, 4 end after terminal. Failure returns an error after draining.
 # Safety
 Borrow one live run and disjoint writable slots. Use one reader.
 Release each returned caption independently even after run release.
 */
struct NxrtStatus *nxrt_speech_next(const struct NxrtStreamRun *run,
                                    struct NxrtCaption **out,
                                    int32_t *status);

/*
 Read a caption's half-open source sample intervals and UTF-8 context
 transcript. Stop 1 means end token, 2 no speech, 3 length limit.
 # Safety
 Borrow a live caption and writable output. Text expires with the caption.
 */
struct NxrtStatus *nxrt_caption_info(const struct NxrtCaption *caption,
                                     struct NxrtCaptionInfo *out);

/*
 Read one aligned unit's text and absolute half-open sample interval.
 # Safety
 Borrow a live caption and disjoint writable outputs. Text expires with the caption.
 */
struct NxrtStatus *nxrt_caption_unit(const struct NxrtCaption *caption,
                                     size_t index,
                                     uint64_t *start,
                                     uint64_t *end,
                                     const uint8_t **data,
                                     size_t *size);

/*
 # Safety
 Release one owned caption exactly once after reading its borrowed data.
 */
void nxrt_release_caption(struct NxrtCaption *caption);

/*
 Prepare the default transducer and all of its programs on one owner.
 # Safety
 Exclusively borrow an inspected model on the owner thread.
 */
struct NxrtStatus *nxrt_prepare_transducer(struct NxrtModel *model);

/*
 Prepare the transducer selected by its public interface key.
 A null entry delegates default selection to the workflow resolver.
 # Safety
 Exclusively borrow an inspected model on the owner thread and borrow
 a null or NUL-terminated UTF-8 entry through return.
 */
struct NxrtStatus *nxrt_prepare_transducer_entry(struct NxrtModel *model, const char *entry);

/*
 Start fresh at sample zero. A zero blank gap disables line breaks.
 Send contiguous PCM with nxrt_speech_send and finish with nxrt_stream_finish.
 # Safety
 Exclusively borrow the prepared model and supply live limits and a writable output.
 */
struct NxrtStatus *nxrt_start_transducer(struct NxrtModel *model,
                                         uint32_t rate,
                                         size_t max_window,
                                         size_t blank_gap,
                                         const struct NxrtStreamLimits *limits,
                                         struct NxrtStreamRun **out);

/*
 # Safety
 Supply a writable handle slot. Serialize use and release.
 */
struct NxrtStatus *nxrt_create_resampler(uint32_t source,
                                         uint32_t target,
                                         struct NxrtResampler **out);

/*
 Pass up to 65536 samples. Zero inputs flushes once at normal EOF.
 Copy the returned block before the next call or release. Discard on error.
 # Safety
 Supply a live exclusive stream, distinct writable output slots and count
 readable aligned floats (null allowed at EOF), all disjoint.
 */
struct NxrtStatus *nxrt_resample_pcm(struct NxrtResampler *stream,
                                     const float *samples,
                                     size_t count,
                                     const float **out,
                                     size_t *length);

/*
 # Safety
 Release once after all calls and borrows end. Null is accepted.
 */
void nxrt_release_resampler(struct NxrtResampler *stream);

/*
 Finish input once all packets have been sent. Repeated finish is safe.
 # Safety
 Borrow a live run and serialize with sends.
 */
struct NxrtStatus *nxrt_stream_finish(const struct NxrtStreamRun *run);

/*
 Create one independent wait and cancellation handle per task. It retains
 the control state after run release. Create before the first attempt.
 # Safety
 Borrow a live run and writable output slot.
 */
struct NxrtStatus *nxrt_stream_waiter(const struct NxrtStreamRun *run, struct NxrtStreamWait **out);

/*
 Wait after would-block. Retry the operation on wake. Never hold the model
 owner or a UI thread while waiting. Use a separate waiter per direction.
 # Safety
 Keep the waiter alive through return. Do not wait twice concurrently.
 */
struct NxrtStatus *nxrt_stream_wait(const struct NxrtStreamWait *wait);

/*
 Request cancellation from any thread, including during a wait.
 # Safety
 Retain the waiter through return.
 */
struct NxrtStatus *nxrt_stream_cancel(const struct NxrtStreamWait *wait);

/*
 # Safety
 Release once after all in-flight calls on this waiter return.
 */
void nxrt_release_stream_waiter(struct NxrtStreamWait *wait);

/*
 Abandon delivery and wait for the owner to settle. Held publications remain valid.
 # Safety
 Release once after all calls on this run return. Independent waiters remain valid.
 */
void nxrt_release_stream_run(struct NxrtStreamRun *run);

/*
 Read a summary without draining events. Status 0 pending, 2 completed,
 3 cancelled or 5 failed. On failure the error includes the worker cause.
 For speech a published end is an exclusive sample offset, never a resume checkpoint.
 # Safety
 Borrow a retained waiter and three writable, disjoint scalar slots.
 */
struct NxrtStatus *nxrt_stream_outcome(const struct NxrtStreamWait *wait,
                                       int32_t *status,
                                       int32_t *has_end,
                                       uint64_t *end);

/*
 Snapshot the run without draining publications. A waiter retained across
 run release can read the final metrics after the owner has settled.
 # Safety
 Borrow a live waiter and a disjoint writable metrics slot through return.
 */
struct NxrtStatus *nxrt_stream_metrics(const struct NxrtStreamWait *wait,
                                       struct NxrtStreamMetrics *out);

/*
 Prepare a reusable tensor session. Mode 1 maps complete calls and mode 2 uploads chunks.
 # Safety
 Exclusively borrow the inspection on its owner thread. Entry is null
 or a borrowed UTF-8 key through return.
 */
struct NxrtStatus *nxrt_prepare_tensor_stream(struct NxrtModel *model,
                                              const char *entry,
                                              int32_t mode);

/*
 Map each complete input tensor to one selected output in FIFO order.
 # Safety
 Exclusively borrow the prepared model on its owner thread. Supply live
 UTF-8 names, limits and an independent writable output for this call.
 */
struct NxrtStatus *nxrt_start_tensor_stream(struct NxrtModel *model,
                                            const char *input,
                                            const char *output,
                                            const struct NxrtStreamLimits *limits,
                                            struct NxrtStreamRun **out);

/*
 Copy one complete tensor. Status 1 accepted, 0 retry after credit, 2 closed.
 # Safety
 Borrow a live run, input and writable status through return. Serialize sends and finish.
 */
struct NxrtStatus *nxrt_stream_send_tensor(const struct NxrtStreamRun *run,
                                           const struct NxrtValue *value,
                                           int32_t *status);

/*
 Status 0 pending, 1 caller-owned tensor, 2 completed, 3 cancelled, 4 end.
 Output queue credit returns on transfer. Release returned tensors normally.
 # Safety
 Borrow a live run and two disjoint writable slots. Use a single reader.
 */
struct NxrtStatus *nxrt_stream_next_tensor(const struct NxrtStreamRun *run,
                                           struct NxrtValue **out,
                                           int32_t *status);

/*
 Upload one fixed-size data port and return one bundle after EOF.
 Use positive staging and queue limits. Output items must equal one.
 # Safety
 Exclusively borrow a mode 2 model. Provide counted live fixed tensors,
 UTF-8 input and output names, limits and an independent writable slot.
 */
struct NxrtStatus *nxrt_start_upload(struct NxrtModel *model,
                                     const char *input,
                                     const struct NxrtTensorInput *fixed,
                                     size_t count,
                                     const char *const *names,
                                     size_t outputs,
                                     size_t staging_bytes,
                                     const struct NxrtStreamLimits *limits,
                                     struct NxrtStreamRun **out);

/*
 Send a contiguous rank-one chunk at a zero-based element offset.
 Status 1 accepted, 0 retry after credit, 2 closed. Read the outcome for validation errors.
 # Safety
 Borrow live handles and a writable status through return. Serialize with finish.
 */
struct NxrtStatus *nxrt_upload_send(const struct NxrtStreamRun *run,
                                    size_t offset,
                                    const struct NxrtValue *value,
                                    int32_t *status);

/*
 Status 0 pending, 1 complete bundle in requested order, 2 completed,
 3 cancelled, 4 end. Release each returned value separately.
 # Safety
 One reader borrows the run, a writable array of count slots and a distinct status.
 */
struct NxrtStatus *nxrt_upload_next(const struct NxrtStreamRun *run,
                                    struct NxrtValue **out,
                                    size_t count,
                                    int32_t *status);

/*
 Supply a v3 generation interface on a prepared tensor program to receive
 token events. Set render_text to 1 for generated UTF-8 replacement snapshots
 or 2 to include the prompt. Use 0 for IDs only.
 Set max_new to zero to validate and finish without executing a graph.
 Pass null chat for a raw prompt. With chat options, supply a named v3
 interface and a UTF-8 JSON array of role/content messages in prompt.
 Pass a UTF-8 JSON sampling object to replace the package policy for this
 request, or zero sampling bytes to use the package policy. Include a seed
 in the sampling object for reproducible categorical selection.
 # Safety
 Borrow the NUL-terminated UTF-8 interface name, optional chat options
 and their strings, exclusive model and writable out slot. Prompt and
 nonempty sampling buffers must be readable for their declared byte lengths.
 */
struct NxrtStatus *nxrt_start_tokens(struct NxrtModel *model,
                                     const char *interface_name,
                                     const struct NxrtChatOptions *chat,
                                     const uint8_t *prompt,
                                     size_t length,
                                     const uint8_t *sampling,
                                     size_t sampling_len,
                                     int32_t render_text,
                                     size_t max_prompt,
                                     size_t max_new,
                                     size_t items,
                                     size_t bytes,
                                     struct NxrtStreamRun **out);

/*
 Like nxrt_start_tokens, with optional oriented RGB pixels. A non-null
 image requires chat options and exactly one user image part in the history.
 The stream owns a copy until the turn ends.
 # Safety
 Same requirements as nxrt_start_tokens. Borrow the optional value through return.
 */
struct NxrtStatus *nxrt_start_tokens_with_image(struct NxrtModel *model,
                                                const char *interface_name,
                                                const struct NxrtChatOptions *chat,
                                                const struct NxrtValue *image,
                                                const uint8_t *prompt,
                                                size_t length,
                                                const uint8_t *sampling,
                                                size_t sampling_len,
                                                int32_t render_text,
                                                size_t max_prompt,
                                                size_t max_new,
                                                size_t items,
                                                size_t bytes,
                                                struct NxrtStreamRun **out);

/*
 Status 0 pending, 1 step, 2 completed, 3 cancelled, 4 end.
 UTF-8 is valid until nxrt_release_text_step returns its queue credit.
 # Safety
 Borrow a live run with one reader and independent writable output slots.
 */
struct NxrtStatus *nxrt_text_next(const struct NxrtStreamRun *run,
                                  struct NxrtTextStep **out,
                                  struct NxrtStepInfo *info,
                                  int32_t *status);

/*
 # Safety
 Pass null or an owned text step exactly once after copying its text.
 */
void nxrt_release_text_step(struct NxrtTextStep *step);

/*
 Open a mono PCM segmenter from a UTF-8 JSON policy. Limit bounds the
 utterance in samples. The extra framing buffer holds at most packet_limit.
 # Safety
 Supply readable bytes and two disjoint writable output slots through return.
 Serialize use and release of the returned handle.
 */
struct NxrtStatus *nxrt_create_utterances(const uint8_t *policy,
                                          size_t len,
                                          uint32_t rate,
                                          size_t limit,
                                          size_t *packet_limit,
                                          struct NxrtUtterances **out);

/*
 Pass at most packet_limit samples. Zero count seals input and flushes the
 tail. A null output samples pointer means no utterance yet. Copy the
 returned samples before the next call or release. End includes trimmed silence.
 # Safety
 Exclusively borrow a live handle and distinct output slot. Supply count
 readable aligned floats disjoint from the segmenter, or null for EOF.
 */
struct NxrtStatus *nxrt_push_utterances(struct NxrtUtterances *stream,
                                        const float *samples,
                                        size_t count,
                                        struct NxrtUtterance *out);

/*
 # Safety
 Release once after all calls and borrows end. Null is accepted.
 */
void nxrt_release_utterances(struct NxrtUtterances *stream);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_WORKFLOW_H */
