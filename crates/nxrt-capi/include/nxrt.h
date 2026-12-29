#ifndef NXRT_CAPI_H
#define NXRT_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standalone Native ABI. Keep handles opaque across language boundaries.
 * Every returned non-null status is an owned error. NULL means success.
 * Release every owned handle exactly once. All release functions accept NULL.
 * Serialize access to a session and its destruction on one owner thread.
 * All string inputs are NUL-terminated UTF-8 without interior NUL bytes. */
typedef struct NxrtSession NxrtSession;
typedef struct NxrtSessionOptions NxrtSessionOptions;
typedef struct NxrtValue NxrtValue;
typedef struct NxrtStatus NxrtStatus;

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
    NXRT_EP_FAIL = 11
} NxrtErrorCode;

/* The version lives for the process lifetime. Copy an error message before
 * releasing its status. Neither string belongs to the caller. */
const char *nxrt_get_version_string(void);
NxrtErrorCode nxrt_get_error_code(const NxrtStatus *status);
const char *nxrt_get_error_message(const NxrtStatus *status);
void nxrt_release_status(NxrtStatus *status);

NxrtStatus *nxrt_create_session_options(NxrtSessionOptions **out);
NxrtStatus *nxrt_add_session_config_entry(NxrtSessionOptions *options,
                                          const char *key, const char *value);
void nxrt_release_session_options(NxrtSessionOptions *options);

/* Model paths refer to local files. Options are borrowed only during creation. */
NxrtStatus *nxrt_create_session(const char *model_path, NxrtSession **out);
NxrtStatus *nxrt_create_session_with_options(const char *model_path,
                                             const NxrtSessionOptions *options,
                                             NxrtSession **out);
void nxrt_release_session(NxrtSession *session);

/* The input bytes and shape are copied. data_type uses ONNX TensorProto
 * DataType codes. Use little-endian bytes. A scalar has rank zero and may
 * pass NULL for shape. data may be NULL only for an empty buffer. */
NxrtStatus *nxrt_create_tensor(const void *data, size_t data_len,
                               const int64_t *shape, size_t rank,
                               int32_t data_type, NxrtValue **out);
void nxrt_release_value(NxrtValue *value);
NxrtStatus *nxrt_get_tensor_dtype(const NxrtValue *value, int32_t *out);
NxrtStatus *nxrt_get_tensor_rank(const NxrtValue *value, size_t *out);
/* Provide exactly rank writable dimensions. NULL is allowed for scalars. */
NxrtStatus *nxrt_get_tensor_shape(const NxrtValue *value, int64_t *out_dims,
                                  size_t rank);
/* Bytes are borrowed until value is released. Use memcpy for typed access.
 * String tensors do not expose a raw byte buffer. */
NxrtStatus *nxrt_get_tensor_data(const NxrtValue *value, const void **out_data,
                                 size_t *out_len);

/* Synchronous. Names and input handles are borrowed through return. Each
 * input array has n_inputs entries and each output array has n_outputs.
 * Empty arrays may be NULL. Provide distinct writable slots initialized to
 * NULL in out_values. On success release each returned value independently
 * in any order. Results follow output_names, even after releasing session. */
NxrtStatus *nxrt_run(NxrtSession *session, const char *const *input_names,
                     const NxrtValue *const *input_values, size_t n_inputs,
                     const char *const *output_names, size_t n_outputs,
                     NxrtValue **out_values);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_CAPI_H */
