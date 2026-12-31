/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef NXRT_CAPI_H
#define NXRT_CAPI_H

#include <stddef.h>
#include <stdint.h>

/* All strings passed as C strings are NUL-terminated UTF-8.
 * A NULL status means success. Release every owned handle exactly once.
 * Serialize session access and destruction on its owner thread. */

#ifdef __cplusplus
extern "C" {
#endif

/*
 ORT-compatible status code for the C API layer.
 */
typedef enum NxrtErrorCode {
  NXRT_OK = 0,
  NXRT_FAIL = 1,
  NXRT_INVALID_ARGUMENT = 2,
  NXRT_NO_SUCH_FILE = 3,
  NXRT_NO_MODEL = 4,
  NXRT_ENGINE_MISMATCH = 5,
  NXRT_INVALID_PROTOBUF = 6,
  NXRT_MODEL_LOADED = 7,
  NXRT_NOT_IMPLEMENTED = 8,
  NXRT_INVALID_GRAPH = 10,
  NXRT_EP_FAIL = 11,
} NxrtErrorCode;

/*
 Shared host grant. May be updated from any thread. Sessions retain their own references.
 */
typedef struct NxrtConcurrencyLimiter NxrtConcurrencyLimiter;

typedef struct NxrtDeclarations NxrtDeclarations;

typedef struct NxrtInvocation NxrtInvocation;

typedef struct NxrtResults NxrtResults;

typedef struct NxrtState NxrtState;

typedef struct NxrtStateOwner NxrtStateOwner;

/*
 Opaque session handle wrapping an [`InferenceSession`].
 */
typedef struct NxrtSession NxrtSession;

/*
 Opaque session-options handle: an ordered bag of string key/value config
 entries set via [`nxrt_add_session_config_entry`] (ORT's
 `AddSessionConfigEntry`) and consumed by [`nxrt_create_session_with_options`].

 This is the C-API path by which ORT tooling sets the `ep.context_*` options
 that drive the EPContext dump: the entries are forwarded verbatim to
 [`SessionBuilder::option`], so their parsing/validation lives in one place
 (the session layer) and the C API adds no divergent option logic.
 */
typedef struct NxrtSessionOptions NxrtSessionOptions;

/*
 An owned error status: a code plus a NUL-terminated message. Returned from
 fallible entry points as `*mut NxrtStatus` (null == success). The caller owns
 any non-null status and must free it with [`nxrt_release_status`].
 */
typedef struct NxrtStatus NxrtStatus;

/*
 Opaque tensor value handle wrapping an owned [`Tensor`].
 */
typedef struct NxrtValue NxrtValue;

/*
 Facts from the source file. No operator or execution validation is implied.
 */
typedef struct NxrtSourceInfo {
  int64_t ir_version;
  /*
   Zero for an absent or ambiguous standard-domain import.
   */
  int64_t default_opset;
  /*
   Root dense initializers and sparse values/indices only. Zero does not prove self-containment.
   */
  size_t external_initializer_tensors;
  size_t inputs;
  size_t outputs;
} NxrtSourceInfo;

/*
 Prepared graph facts, not an execution guarantee. Copy before the next session call.
 */
typedef struct NxrtPort {
  /*
   Borrowed UTF-8 bytes, not NUL-terminated.
   */
  const uint8_t *name;
  size_t name_len;
  /*
   ONNX tensor element type. Zero when unknown.
   */
  int32_t data_type;
  /*
   -1 for an unknown rank or non-tensor, 0 for a scalar.
   */
  int64_t rank;
} NxrtPort;

/*
 A borrowed view valid until nxrt_release_declarations.
 */
typedef struct NxrtDeclaredPort {
  struct NxrtPort port;
  /*
   rank elements for known rank. Equal negative values share a symbol within this inspection.
   */
  const int64_t *dimensions;
  uint8_t has_initializer;
} NxrtDeclaredPort;

/*
 Local counters for this session. Timings use monotonic nanoseconds and
 saturate at INT64_MAX. A negative value denotes an unavailable measurement.
 Cache counters reflect all executor activity, including failed executions.
 */
typedef struct NxrtSessionDiagnostics {
  /*
   Borrowed UTF-8 session device type. Copy before the next session call.
   */
  const uint8_t *device;
  size_t device_len;
  /*
   Time spent building this session, excluding SDK setup and download.
   */
  int64_t load_ns;
  /*
   Successful nxrt_run calls only. Times cover InferenceSession::run,
   excluding native argument validation and language bridge copies.
   */
  int64_t runs;
  int64_t last_run_ns;
  int64_t total_run_ns;
  int64_t cache_hits;
  int64_t cache_misses;
  int64_t prebind_hits;
  /*
   Most recent complete activation plan, not process peak memory.
   */
  int64_t planned_activation_bytes;
  /*
   Nonzero for heterogeneous placement. Device alone does not prove coverage.
   */
  int32_t mixed;
  /*
   Nonzero when some or all graph work fell back to CPU.
   */
  int32_t fallback;
} NxrtSessionDiagnostics;

/*
 Prepared graph placement. Names and reasons are borrowed UTF-8 bytes.
 Unavailable partition and transfer counts are -1. No timing opt-in required.
 */
typedef struct NxrtSessionPlacement {
  /*
   First execution region or standalone session device. Check mixed before assuming coverage.
   */
  const uint8_t *device;
  size_t device_len;
  uint32_t device_index;
  int32_t mixed;
  int64_t regions;
  int64_t transfers;
  /*
   Local explanation, empty when no CPU fallback occurred. May contain private paths.
   */
  const uint8_t *fallback_reason;
  size_t fallback_reason_len;
} NxrtSessionPlacement;

/*
 One provider assignment. Copy borrowed UTF-8 names before the next
 session operation. A plugin may dispatch internally to another device.
 */
typedef struct NxrtExecutionRegion {
  const uint8_t *provider;
  size_t provider_len;
  const uint8_t *device;
  size_t device_len;
  uint32_t device_index;
  /*
   Number of nodes before provider rewrites, or -1 without a source cover.
   */
  int64_t source_nodes;
} NxrtExecutionRegion;

typedef struct NxrtOwnerInput {
  const char *name;
  const struct NxrtStateOwner *owner;
} NxrtOwnerInput;

typedef struct NxrtTensorInput {
  const char *name;
  const struct NxrtValue *tensor;
} NxrtTensorInput;

typedef struct NxrtStateInput {
  const char *name;
  const struct NxrtState *state;
} NxrtStateInput;

/*
 Return the runtime version as a C string (`ORT`'s `GetVersionString`).

 # Safety
 The returned pointer is valid for the lifetime of the process and must not
 be freed by the caller.
 */
const char *nxrt_get_version_string(void);

/*
 Get the status code of a status. Returns [`NxrtErrorCode::Ok`] for a null
 status (which by convention means "no error").

 # Safety
 `status`, if non-null, must be a pointer returned by this library and not
 yet released.
 */
enum NxrtErrorCode nxrt_get_error_code(const struct NxrtStatus *status);

/*
 Get the NUL-terminated error message of a status. Returns an empty string
 for a null status. The pointer is valid until the status is released.

 # Safety
 `status`, if non-null, must be a pointer returned by this library and not
 yet released. The returned pointer must not be freed by the caller and must
 not be used after [`nxrt_release_status`] frees `status`.
 */
const char *nxrt_get_error_message(const struct NxrtStatus *status);

/*
 Free a status returned by this library. Null-tolerant. Must be called
 *exactly once* per non-null status.

 # Safety
 `status`, if non-null, must be a pointer returned by this library that has
 not already been released. After this call the pointer is dangling and must
 not be used again.
 */
void nxrt_release_status(struct NxrtStatus *status);

/*
 Create a session from an on-disk model path, writing an owned session handle
 to `*out` on success. Wraps [`InferenceSession::load`] (auto CPU device).

 On success returns null and `*out` holds a handle to release with
 [`nxrt_release_session`]. On error returns a status and leaves `*out` null.

 # Safety
 * `model_path` must be a non-null pointer to a NUL-terminated C string that
   is valid UTF-8.
 * `out` must be a non-null, writable, well-aligned pointer to a
   `*mut NxrtSession` slot.
 */
struct NxrtStatus *nxrt_create_session(const char *model_path, struct NxrtSession **out);

/*
 Free a session created by [`nxrt_create_session`]. Null-tolerant. Must be
 called *exactly once* per non-null session.

 # Safety
 `session`, if non-null, must be a handle from [`nxrt_create_session`] that
 has not already been released. After this call the pointer is dangling.
 */
void nxrt_release_session(struct NxrtSession *session);

/*
 Create an empty session-options handle, writing it to `*out`.

 On success returns null and `*out` holds a handle to release with
 [`nxrt_release_session_options`].

 # Safety
 `out` must be a non-null, writable, well-aligned pointer to a
 `*mut NxrtSessionOptions` slot.
 */
struct NxrtStatus *nxrt_create_session_options(struct NxrtSessionOptions **out);

/*
 Free a session-options handle from [`nxrt_create_session_options`].
 Null-tolerant. Must be called *exactly once* per non-null handle.

 # Safety
 `options`, if non-null, must be an unreleased handle from
 [`nxrt_create_session_options`]. After this call the pointer is dangling.
 */
void nxrt_release_session_options(struct NxrtSessionOptions *options);

/*
 Add a string key/value config entry to `options` (ORT's
 `AddSessionConfigEntry`). The entry is stored verbatim and only validated
 when a session is built from these options — an unknown key or invalid value
 surfaces then as `InvalidArgument` (mirroring [`SessionBuilder::build`]).

 The `ep.context_enable` / `ep.context_file_path` / `ep.context_embed_mode`
 keys reach the session's EPContext dump config this way.

 # Safety
 * `options` must be a non-null, unreleased handle from
   [`nxrt_create_session_options`].
 * `key` and `value` must be non-null pointers to NUL-terminated, valid UTF-8
   C strings.
 */
struct NxrtStatus *nxrt_add_session_config_entry(struct NxrtSessionOptions *options,
                                                 const char *key,
                                                 const char *value);

/*
 Create a session from an on-disk model path, applying the string key/value
 config entries in `options`. Each entry is forwarded to
 [`SessionBuilder::option`], so option parsing/validation is the session
 layer's (an unknown key or bad value fails here as `InvalidArgument`).

 `options` may be null, in which case this behaves like
 [`nxrt_create_session`] (no extra options).

 # Safety
 * `model_path` must be a non-null pointer to a NUL-terminated, valid UTF-8
   C string.
 * `options`, if non-null, must be an unreleased handle from
   [`nxrt_create_session_options`].
 * `out` must be a non-null, writable, well-aligned pointer to a
   `*mut NxrtSession` slot.
 */
struct NxrtStatus *nxrt_create_session_with_options(const char *model_path,
                                                    const struct NxrtSessionOptions *options,
                                                    struct NxrtSession **out);

/*
 Create an input tensor value from caller-owned bytes, copying them into an
 owned [`Tensor`]. Validates that `data_len` equals the storage size implied
 by `dtype` and `shape`.

 `data_type` is the ONNX `TensorProto.DataType` integer (e.g. 1 = FLOAT,
 7 = INT64). The bytes are interpreted little-endian, matching the runtime.

 # Safety
 * `out` must be a non-null, writable, well-aligned `*mut NxrtValue` slot.
 * `shape` must point to `rank` readable, well-aligned `i64` values (may be
   null iff `rank == 0`, denoting a scalar).
 * `data` must point to `data_len` readable bytes (may be null iff
   `data_len == 0`). The bytes are copied; the caller retains ownership.
 */
struct NxrtStatus *nxrt_create_tensor(const void *data,
                                      size_t data_len,
                                      const int64_t *shape,
                                      size_t rank,
                                      int32_t data_type,
                                      struct NxrtValue **out);

/*
 Free a value created by [`nxrt_create_tensor`] or returned from
 [`nxrt_run`]. Null-tolerant. Must be called *exactly once* per non-null
 value.

 # Safety
 `value`, if non-null, must be a handle produced by this library that has not
 already been released. After this call the pointer is dangling.
 */
void nxrt_release_value(struct NxrtValue *value);

/*
 Write the ONNX `TensorProto.DataType` integer of a value to `*out`.

 # Safety
 * `value` must be a non-null, unreleased [`NxrtValue`] handle.
 * `out` must be a non-null, writable, well-aligned `*mut i32`.
 */
struct NxrtStatus *nxrt_get_tensor_dtype(const struct NxrtValue *value, int32_t *out);

/*
 Write the rank (number of dimensions) of a value to `*out`.

 # Safety
 * `value` must be a non-null, unreleased [`NxrtValue`] handle.
 * `out` must be a non-null, writable, well-aligned `*mut usize`.
 */
struct NxrtStatus *nxrt_get_tensor_rank(const struct NxrtValue *value, size_t *out);

/*
 Copy the value's dimensions into the caller's `out_dims` buffer. `rank` must
 equal the value's rank (query it first with [`nxrt_get_tensor_rank`]); a
 mismatch is rejected as an error.

 # Safety
 * `value` must be a non-null, unreleased [`NxrtValue`] handle.
 * `out_dims` must point to `rank` writable, well-aligned `i64` slots (may be
   null iff `rank == 0`).
 */
struct NxrtStatus *nxrt_get_tensor_shape(const struct NxrtValue *value,
                                         int64_t *out_dims,
                                         size_t rank);

/*
 Expose a read-only pointer to a value's raw little-endian element bytes and
 its byte length. The pointer is valid until the value is released.
 Use memcpy for typed access. String tensors have no raw byte buffer.

 # Safety
 * `value` must be a non-null, unreleased [`NxrtValue`] handle.
 * `out_data` must be a non-null, writable `*mut *const c_void`.
 * `out_len` must be a non-null, writable `*mut usize`.
 * The returned pointer must not be used after the value is released.
 */
struct NxrtStatus *nxrt_get_tensor_data(const struct NxrtValue *value,
                                        const void **out_data,
                                        size_t *out_len);

/*
 Run inference. Binds `n_inputs` named input values, drives
 [`InferenceSession::run`], then writes `n_outputs` owned output value handles
 (selected by `output_names`) into `out_values`.

 Output order follows `output_names`: each requested name is matched against
 the model's declared outputs. On any error nothing is written to the
 caller's slots (they are pre-nulled) and all partially-produced handles are
 freed, so the caller never owns a leaked or half-initialized value.
 Release each successful result with nxrt_release_value. Results outlive the session.

 # Safety
 * `session` must be a non-null, unreleased [`NxrtSession`] handle.
 * `input_names` / `input_values` must each point to `n_inputs` readable
   elements (may be null iff `n_inputs == 0`). Each name must be a non-null
   NUL-terminated UTF-8 C string; each value a non-null unreleased
   [`NxrtValue`].
 * `output_names` must point to `n_outputs` readable non-null NUL-terminated
   UTF-8 C strings (may be null iff `n_outputs == 0`).
 * `out_values` must point to `n_outputs` writable `*mut NxrtValue` slots (may
   be null iff `n_outputs == 0`).
 */
struct NxrtStatus *nxrt_run(struct NxrtSession *session,
                            const char *const *input_names,
                            const struct NxrtValue *const *input_values,
                            size_t n_inputs,
                            const char *const *output_names,
                            size_t n_outputs,
                            struct NxrtValue **out_values);

/*
 Create a shared limit on concurrent session loads, state initialization and runs.
 Zero pauses admission. Already admitted calls retain their permits.
 # Safety
 Provide an independent writable output slot. Release once with nxrt_release_concurrency_limiter.
 */
struct NxrtStatus *nxrt_create_concurrency_limiter(uint32_t limit,
                                                   struct NxrtConcurrencyLimiter **out);

/*
 Update the grant without waiting for inference or revoking live inputs.
 # Safety
 Borrow a live handle through return.
 */
struct NxrtStatus *nxrt_set_concurrency_limit(const struct NxrtConcurrencyLimiter *host,
                                              uint32_t limit);

/*
 Snapshot admitted native calls. This does not measure queued work or resident memory.
 # Safety
 Borrow a live handle and two disjoint writable output slots through return.
 */
struct NxrtStatus *nxrt_concurrency_snapshot(const struct NxrtConcurrencyLimiter *host,
                                             uint32_t *limit,
                                             uint32_t *active);

/*
 Attach the shared grant to subsequent loads and runs using these options.
 # Safety
 Borrow options exclusively and a live host through return.
 */
struct NxrtStatus *nxrt_set_session_concurrency_limiter(struct NxrtSessionOptions *options,
                                                        const struct NxrtConcurrencyLimiter *host);

/*
 Drop the host reference without changing grants retained by sessions.
 # Safety
 Pass null or an exclusively owned live handle exactly once.
 */
void nxrt_release_concurrency_limiter(struct NxrtConcurrencyLimiter *host);

/*
 Inspect the immutable local ONNX source without opening external tensor data.
 A positive max_bytes tightens source and inline payload limits. Use zero for defaults.
 Release the owned result with nxrt_release_declarations.

 # Safety
 Provide a live UTF-8 C path and separate writable info and out slots.
 Keep the file immutable during this call.
 */
struct NxrtStatus *nxrt_inspect_model(const char *path,
                                      size_t max_bytes,
                                      struct NxrtSourceInfo *info,
                                      struct NxrtDeclarations **out);

/*
 Select one input (0) or output (1). Non-dense and untyped ports have type 0 and rank -1.

 # Safety
 Pass a live declaration handle and disjoint writable port.
 */
struct NxrtStatus *nxrt_declared_port(const struct NxrtDeclarations *source,
                                      int32_t output,
                                      size_t index,
                                      struct NxrtDeclaredPort *out);

/*
 Release all borrowed views and the declaration handle. Null is allowed.

 # Safety
 Supply a live, uniquely owned inspection result or null.
 */
void nxrt_release_declarations(struct NxrtDeclarations *source);

/*
 Enable local timing for sessions created with these options. Off by default.

 # Safety
 Supply a live, exclusively borrowed options handle.
 */
struct NxrtStatus *nxrt_enable_session_diagnostics(struct NxrtSessionOptions *options);

/*
 Tighten the default binary, text, expanded protobuf and inline tensor
 byte limits independently to at most max_bytes. Repeated calls only
 tighten limits. External mappings and execution allocations are separate.

 # Safety
 Supply a live, exclusively borrowed options handle.
 */
struct NxrtStatus *nxrt_limit_model_load_bytes(struct NxrtSessionOptions *options,
                                               size_t max_bytes);

/*
 Enable activation planning on this diagnostic session only. Use a separate
 session for timing because planning adds work to eligible eager runs.
 Read planned_activation_bytes after running. A negative value means unknown.
 Replay can retain an earlier estimate. Mixed plans have no joint estimate.

 # Safety
 Supply a live, exclusively borrowed owner-thread session.
 */
struct NxrtStatus *nxrt_enable_activation_memory_plan(struct NxrtSession *session);

/*
 Read session-local statistics without resetting them. Requires opt-in
 before session creation. No paths, model data or graph names are returned.

 # Safety
 Supply a live owner-thread session and a separate, writable output slot.
 */
struct NxrtStatus *nxrt_session_diagnostics(const struct NxrtSession *session,
                                            struct NxrtSessionDiagnostics *out);

/*
 Request a canonical NXRT device type at ordinal zero. Allow CPU fallback
 with 1, or require exclusive graph placement with 0. Omit for automatic.
 With fallback disabled the app-bundled Drift plugin also accepts
 ml_drift:opengl_es on Android or ml_drift:metal on iOS. Unknown names fail.

 # Safety
 Provide exclusive options and a live, NUL-terminated UTF-8 device name.
 */
struct NxrtStatus *nxrt_set_session_device(struct NxrtSessionOptions *options,
                                           const char *device,
                                           int32_t allow_cpu_fallback);

/*
 Copy placement before the next session operation. Never export the raw fallback reason.

 # Safety
 Supply a live owner-thread session and a separate writable output slot.
 */
struct NxrtStatus *nxrt_session_placement(const struct NxrtSession *session,
                                          struct NxrtSessionPlacement *out);

/*
 Read prepared assignments in execution order. Use the regions count from
 nxrt_session_placement. If it is -1, read index zero for the standalone
 executor. A count of zero means there are no assignments.

 # Safety
 Supply an exclusive live owner-thread session and a separate writable output.
 */
struct NxrtStatus *nxrt_session_region(struct NxrtSession *session,
                                       size_t index,
                                       struct NxrtExecutionRegion *out);

/*
 Return the number of session ports. Pass output=0 for inputs or 1 for outputs.

 # Safety
 Provide a live owner-thread session and disjoint writable output.
 */
struct NxrtStatus *nxrt_session_port_count(const struct NxrtSession *session,
                                           int32_t output,
                                           size_t *count);

/*
 Describe one port and optionally copy dimensions into a caller-owned array.
 Pass output=0 for inputs or 1 for outputs. Query with dimensions=NULL and
 capacity=0 first. For known rank, repeat with rank writable int64_t elements.
 Equal negative dimensions indicate the same symbol within this session.
 Replace them with concrete sizes before inference.

 # Safety
 Provide a live owner-thread session and a writable port. The optional dimensions
 array must hold capacity elements. All outputs must be disjoint from each other
 and the session. Copy name bytes before any further operation on the session.
 */
struct NxrtStatus *nxrt_session_port(const struct NxrtSession *session,
                                     int32_t output,
                                     size_t index,
                                     struct NxrtPort *port,
                                     int64_t *dimensions,
                                     size_t capacity);

/*
 Create an independent Host sharing authority for a qualified opaque type.
 Use pkg.nxrt.state and KVCache or TensorBundle. Provide a positive row
 capacity (ignored for bundles). Reuse the owner to authorize handoff.
 # Safety
 Provide live strings and a separate writable output. Release with nxrt_release_state_owner.
 */
struct NxrtStatus *nxrt_create_state_owner(const char *domain,
                                           const char *name,
                                           size_t capacity,
                                           struct NxrtStateOwner **out);

/*
 Open a Native CPU graph with explicit bindings, one per opaque input.
 The invocation retains its own owner references. Zero max_bytes uses
 loader defaults. Keep mapped model files immutable through last use.
 # Safety
 Provide a live path, count borrowed bindings with live names and owners,
 an optional live admission handle and an independent writable output.
 Release with nxrt_release_invocation.
 */
struct NxrtStatus *nxrt_create_invocation(const char *path,
                                          size_t max_bytes,
                                          const struct NxrtOwnerInput *owners,
                                          size_t count,
                                          const struct NxrtConcurrencyLimiter *host,
                                          struct NxrtInvocation **out);

/*
 Initialize a version when the graph proves an empty state is valid.
 # Safety
 Provide a live invocation, input name and separate writable output.
 Release the independent pin with nxrt_release_state.
 */
struct NxrtStatus *nxrt_empty_state(const struct NxrtInvocation *session,
                                    const char *name,
                                    struct NxrtState **out);

/*
 Copy named Host fields into a new fixed bundle. The input tensors remain caller-owned.
 # Safety
 Provide a live invocation, name, count borrowed named tensors and separate
 writable output. Release the independent pin with nxrt_release_state.
 */
struct NxrtStatus *nxrt_initial_fields(const struct NxrtInvocation *session,
                                       const char *name,
                                       const struct NxrtTensorInput *fields,
                                       size_t count,
                                       struct NxrtState **out);

/*
 Execute synchronously without implicit feedback. Reuse the same input
 version for independent branches. Discard results to abort publication.
 # Safety
 Borrow the invocation exclusively. Provide live named input arrays of the
 stated lengths (nullable if empty) and an independent writable output.
 Release the returned group with nxrt_release_results.
 */
struct NxrtStatus *nxrt_invoke(struct NxrtInvocation *session,
                               const struct NxrtTensorInput *tensors,
                               size_t n_tensors,
                               const struct NxrtStateInput *states,
                               size_t n_states,
                               struct NxrtResults **out);

/*
 Take an ordinary tensor once. The tensor can outlive the group and invocation.
 # Safety
 Provide exclusive results, live name and separate writable output. Release with nxrt_release_value.
 */
struct NxrtStatus *nxrt_take_tensor(struct NxrtResults *results,
                                    const char *name,
                                    struct NxrtValue **out);

/*
 Take an immutable successor once. The pin can outlive the group and invocation.
 # Safety
 Provide exclusive results, live name and separate writable output. Release with nxrt_release_state.
 */
struct NxrtStatus *nxrt_take_state(struct NxrtResults *results,
                                   const char *name,
                                   struct NxrtState **out);

/*
 Release all untaken outputs. Null is a no-op.
 # Safety
 Pass an exclusively owned live group or null.
 */
void nxrt_release_results(struct NxrtResults *p);

/*
 # Safety
 Pass an exclusively owned live state or null.
 */
void nxrt_release_state(struct NxrtState *p);

/*
 # Safety
 Pass an exclusively owned live owner or null.
 */
void nxrt_release_state_owner(struct NxrtStateOwner *p);

/*
 # Safety
 Pass an exclusively owned live invocation or null on its owner thread.
 */
void nxrt_release_invocation(struct NxrtInvocation *p);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_CAPI_H */
