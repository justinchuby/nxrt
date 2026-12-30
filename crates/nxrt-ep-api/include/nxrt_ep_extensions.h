#ifndef NXRT_EP_EXTENSIONS_H
#define NXRT_EP_EXTENSIONS_H
#include <stddef.h>
#include <stdint.h>
#include "nxrt_shared_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Unified versioned nxrt extension contract layered on top of the standard
 * ONNX Runtime Plugin EP C ABI (CreateEpFactories / ReleaseEpFactory).
 *
 * Pure ORT EP plugins do not need to export this symbol. Plugins opting into
 * nxrt extensions export `nxrt_ep_query_extensions_v1`. Before calling it, the
 * host initializes `out->struct_size = sizeof(NxrtEpExtensionsV1)` and
 * `out->version = NXRT_EP_EXTENSIONS_VERSION`.
 *
 * Fail-closed rules:
 *  - Unknown capability bits outside NXRT_EP_EXT_CAP_KNOWN_MASK are rejected.
 *  - Every advertised capability bit MUST have a non-NULL callback pointer.
 *  - Future minor extensions append trailing fields gated by struct_size.
 */

#define NXRT_EP_EXTENSIONS_SYMBOL "nxrt_ep_query_extensions_v1"
#define NXRT_EP_EXTENSIONS_VERSION 1u

#define NXRT_EP_EXT_CAP_CONFIGURE_V1 (1ULL << 0)
#define NXRT_EP_EXT_CAP_GOVERNED_FACTORY_V1 (1ULL << 1)
#define NXRT_EP_EXT_CAP_CUDA_LEGACY_STREAM_FENCE_V1 (1ULL << 2)
#define NXRT_EP_EXT_CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1 (1ULL << 3)
#define NXRT_EP_EXT_CAP_RETAIN_MODEL_FUNCTION_V1 (1ULL << 4)
#define NXRT_EP_EXT_CAP_SHARED_TENSOR_ALLOCATOR_V1 (1ULL << 5)
#define NXRT_EP_EXT_CAP_QUERY_UNLOAD_READINESS_V1 (1ULL << 6)
#define NXRT_EP_EXT_CAP_DEVICE_PROBE_V1 (1ULL << 7)
#define NXRT_EP_EXT_CAP_OFFLOAD_TELEMETRY_V1 (1ULL << 8)
#define NXRT_EP_EXT_CAP_DEVICE_ARGMAX_V1 (1ULL << 9)
#define NXRT_EP_EXT_CAP_DEVICE_GRAPH_V1 (1ULL << 10)
#define NXRT_EP_EXT_CAP_CREATE_CONFIGURED_FACTORY_V1 (1ULL << 11)
#define NXRT_EP_EXT_CAP_DEVICE_RUNTIME_V1 (1ULL << 12)
#define NXRT_EP_EXT_CAP_RETAIN_CONFIGURED_MODEL_FUNCTION_V1 (1ULL << 13)
#define NXRT_EP_EXT_CAP_INDEPENDENT_COMPUTE_INFOS_V1 (1ULL << 14)
#define NXRT_EP_EXT_CAP_PROBE_DEVICE_MEMORY_V1 (1ULL << 15)
#define NXRT_EP_EXT_CAP_ORDERED_DEVICE_COMPUTE_V1 (1ULL << 16)
#define NXRT_EP_EXT_CAP_BOUND_DEVICE_GRAPH_V1 (1ULL << 17)
#define NXRT_EP_EXT_CAP_DEVICE_QUEUE_EDGE_V1 (1ULL << 18)
#define NXRT_EP_EXT_CAP_FUSION_DIAGNOSTICS_V1 (1ULL << 19)
#define NXRT_EP_EXT_CAP_KNOWN_MASK ((1ULL << 20) - 1ULL)

struct OrtApiBase;
struct OrtEpFactory;
struct OrtNodeComputeInfo;
struct OrtStatus;
struct OrtSyncStreamImpl;

typedef struct NxrtOffloadTelemetryV1 {
  uint32_t struct_size;
  uint32_t version;
  int32_t (*query_stats)(void *out_global_offload_stats);
  int32_t (*reset_stats)(void);
  int32_t (*query_pinned_hot_set)(uint64_t *keys_out, uint64_t *bytes_out);
  int32_t (*query_weight_paging_trace)(void *out_entries, size_t capacity,
                                       size_t *written_out);
} NxrtOffloadTelemetryV1;

typedef struct NxrtDeviceGraphApiV1 {
  uint32_t struct_size;
  uint32_t version;
  struct OrtStatus *(*begin_capture)(struct OrtEpFactory *factory,
                                     uint64_t owner, uint32_t slot,
                                     uint8_t has_previous,
                                     uint64_t previous_generation,
                                     uint64_t *generation_out);
  struct OrtStatus *(*end_capture)(struct OrtEpFactory *factory, uint64_t owner,
                                   uint32_t slot, uint64_t generation);
  struct OrtStatus *(*abort_capture)(struct OrtEpFactory *factory,
                                     uint64_t owner, uint32_t slot,
                                     uint64_t generation);
  struct OrtStatus *(*replay)(struct OrtEpFactory *factory, uint64_t owner,
                              uint32_t slot, uint64_t generation);
  struct OrtStatus *(*replay_segment)(struct OrtEpFactory *factory,
                                      uint64_t owner, uint32_t slot,
                                      uint64_t generation,
                                      size_t segment_index);
  struct OrtStatus *(*reset)(struct OrtEpFactory *factory, uint64_t owner,
                             uint32_t slot, uint64_t generation,
                             uint8_t *had_graph_out);
  struct OrtStatus *(*retire_owner)(struct OrtEpFactory *factory,
                                    uint64_t owner);
  struct OrtStatus *(*has_graph)(struct OrtEpFactory *factory, uint64_t owner,
                                 uint32_t slot, uint64_t generation,
                                 uint8_t *has_out);
  /* Optional complete tail. Retain the factory until releasing the handle. */
  struct OrtStatus *(*retain_executable)(struct OrtEpFactory *factory,
                                        uint64_t owner, uint32_t slot,
                                        uint64_t generation, void **executable_out);
  size_t (*executable_segment_count)(const void *executable);
  struct OrtStatus *(*replay_executable_segment)(const void *executable,
                                                 size_t segment_index);
  void (*release_executable)(void *executable);
} NxrtDeviceGraphApiV1;

#define NXRT_DEVICE_GRAPH_API_V1_BASE_SIZE \
  ((uint32_t)offsetof(NxrtDeviceGraphApiV1, retain_executable))

typedef struct NxrtDeviceRuntimeApiV1 {
  uint32_t struct_size;
  uint32_t version;
  uint32_t (*device_ordinal)(struct OrtEpFactory *factory);
  struct OrtStatus *(*allocate)(struct OrtEpFactory *factory, size_t size,
                                size_t alignment, void **out_ptr);
  struct OrtStatus *(*deallocate)(struct OrtEpFactory *factory, void *ptr,
                                  size_t size, size_t alignment);
  struct OrtStatus *(*copy_from_host)(struct OrtEpFactory *factory,
                                      const uint8_t *src, void *dst,
                                      size_t len);
  struct OrtStatus *(*copy_from_host_at)(struct OrtEpFactory *factory,
                                         const uint8_t *src, void *dst,
                                         size_t dst_offset, size_t len);
  struct OrtStatus *(*copy_to_host)(struct OrtEpFactory *factory,
                                    const void *src, uint8_t *dst, size_t len);
  struct OrtStatus *(*copy_device_to_device)(struct OrtEpFactory *factory,
                                             const void *src, size_t src_offset,
                                             void *dst, size_t dst_offset,
                                             size_t len);
  struct OrtStatus *(*sync)(struct OrtEpFactory *factory);
  uint8_t (*commits_on_demand)(struct OrtEpFactory *factory);
  size_t (*runtime_identity)(struct OrtEpFactory *factory);
  int32_t (*device_allocation_counts)(struct OrtEpFactory *factory,
                                      uint64_t *allocs_out,
                                      uint64_t *frees_out);
  struct OrtStatus *(*wait_for_deferred_releases)(
      struct OrtEpFactory *factory);
  struct OrtStatus *(*set_weight_residency_budget)(
      struct OrtEpFactory *factory, uint64_t budget_bytes,
      uint64_t *previous_out, uint8_t *has_previous_out);
} NxrtDeviceRuntimeApiV1;

typedef struct NxrtDeviceMemoryInfo {
  uint64_t free_bytes;
  uint64_t total_bytes;
} NxrtDeviceMemoryInfo;

typedef uint8_t (*NxrtRecordBoundDeviceCallsV1)(void *context);

typedef struct NxrtBoundDeviceGraphApiV1 {
  uint32_t struct_size;
  uint32_t version;
  /* Verify the exact stream and all live compiled infos, then invoke the
   * borrowed callback once without fencing. Null status and handle decline
   * without invoking it. Release consumes a successful returned handle. */
  struct OrtStatus *(*record)(struct OrtEpFactory *factory,
                              uintptr_t native_stream,
                              const struct OrtNodeComputeInfo *const *infos,
                              size_t count,
                              void *context,
                              NxrtRecordBoundDeviceCallsV1 record_calls,
                              void **executable_out);
  struct OrtStatus *(*replay)(const void *executable);
  void (*release)(void *executable);
} NxrtBoundDeviceGraphApiV1;

typedef struct NxrtEpExtensionsV1 {
  uint32_t struct_size;
  uint32_t version;
  uint64_t capabilities;

  /* CAP_CONFIGURE_V1: pre-factory configuration keys/values (0 = ok). */
  uint32_t (*configure)(const char *const *keys, const char *const *values,
                        size_t count);

  /* CAP_GOVERNED_FACTORY_V1: Native governed-memory OrtEpFactory constructor. */
  struct OrtStatus *(*create_governed_factory)(
      const void *governed_device_v1, const char *registration_name,
      const struct OrtApiBase *api_base, struct OrtEpFactory **out_factory);

  /* CAP_CUDA_LEGACY_STREAM_FENCE_V1: fence CUDA legacy stream & validate range.
   * `code` matches ORT's `OrtErrorCode` enum wire representation (unsigned int). */
  struct OrtStatus *(*cuda_legacy_stream_fence)(
      struct OrtStatus *(*create_status)(unsigned int code,
                                         const char *message),
      uint32_t ordinal, uintptr_t address, size_t bytes);

  /* CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1: stream-bound range check. */
  struct OrtStatus *(*validate_external_device_range)(
      struct OrtSyncStreamImpl *stream, uintptr_t address, size_t bytes);

  /* CAP_RETAIN_MODEL_FUNCTION_V1: pre-inline FunctionProto candidacy tag. */
  uint8_t (*retain_model_function)(const uint8_t *proto_bytes, size_t length,
                                   uint64_t opset);

  /* CAP_SHARED_TENSOR_ALLOCATOR_V1: shared dense tensor allocator (v2). */
  int32_t (*get_shared_tensor_allocator)(uint32_t version,
                                         const char *registration,
                                         NxrtSharedTensorApi *out, char *error,
                                         size_t error_capacity);

  /* CAP_QUERY_UNLOAD_READINESS_V1: report live plugin objects before dlclose. */
  int32_t (*query_unload_readiness)(uint64_t *live_objects_out);

  /* CAP_DEVICE_PROBE_V1: lightweight device availability probe (1=yes, 0=no). */
  int32_t (*probe_device_available)(uint32_t ordinal);

  /* CAP_OFFLOAD_TELEMETRY_V1: weight-offload counter/trace callback table. */
  int32_t (*query_offload_telemetry)(NxrtOffloadTelemetryV1 *out);

  /* CAP_DEVICE_ARGMAX_V1: device-resident greedy argmax on factory stream. */
  struct OrtStatus *(*device_argmax)(struct OrtEpFactory *factory,
                                     const void *logits_ptr,
                                     size_t logits_bytes, size_t elements,
                                     size_t batch, int32_t dtype_onnx,
                                     void *result_ptr, size_t result_bytes,
                                     uint32_t tie_break);

  /* CAP_DEVICE_GRAPH_V1: owned whole-step device graph capture/replay table. */
  int32_t (*query_device_graph_api)(NxrtDeviceGraphApiV1 *out);

  /* CAP_CREATE_CONFIGURED_FACTORY_V1: atomic per-factory constructor with
   * optional GovernedDeviceV1 (NULL for standard) and immutable key/value pairs. */
  struct OrtStatus *(*create_configured_factory)(
      const void *governed_device_v1, const char *registration_name,
      const struct OrtApiBase *api_base, const char *const *keys,
      const char *const *values, size_t count,
      struct OrtEpFactory **out_factory);

  /* CAP_DEVICE_RUNTIME_V1: factory-scoped device allocation/transfer/sync table. */
  int32_t (*query_device_runtime_api)(NxrtDeviceRuntimeApiV1 *out);

  /* Keeps the new callback outside the previous struct's trailing padding. */
  uint32_t reserved_configured_model_function;

  /* Standard strict-symbolic configured factory only. Borrows an encoded
   * FunctionProto and the canonical pre-factory pairs for this call. Zero
   * declines without falling back to retain_model_function. */
  uint8_t (*retain_configured_model_function)(const uint8_t *function,
                                               size_t function_len,
                                               uint64_t opset,
                                               const char *const *keys,
                                               const char *const *values,
                                               size_t count);
  uint32_t reserved_independent_compute_infos;

  /* Return 1 only if all governed Device registrations in this image preserve
   * independent ComputeInfo batches on one EP across later GetCapability,
   * Compile and release calls, including failures. */
  uint8_t (*independent_compute_infos)(void);
  uint32_t reserved_probe_device_memory;

  /* Query physical memory without creating an EP or allocating Device
   * memory. Return 0 after writing out, or nonzero with a diagnostic. */
  int32_t (*probe_device_memory)(uint32_t ordinal, NxrtDeviceMemoryInfo *out,
                                  char *error, size_t error_capacity);
  uint32_t reserved_ordered_device_compute;

  /* Metadata-only query on a live ComputeInfo from this image. Return 1
   * only when prebound Compute can queue on the exact native stream without
   * a host fence or host-provided scratch, with forwarded reads ordered
   * after producer writes and private backing retained through Flush.
   * Any other value declines. */
  uint8_t (*ordered_device_compute)(const struct OrtNodeComputeInfo *info,
                                   uintptr_t native_stream);
  uint32_t reserved_bound_device_graph;
  int32_t (*query_bound_device_graph_api)(struct NxrtBoundDeviceGraphApiV1 *out);

  uint32_t reserved_device_queue_edge;
  /* Metadata only. Return 1 to allow these ordered Computes, in order,
   * across these exact native streams in one runtime. The producer's ORT
   * notification must enqueue a device-side dependency without a Host wait.
   * Both streams must retain private work through their respective Flush,
   * including partial submission. Return any other value to decline. */
  uint8_t (*device_queue_edge)(const struct OrtNodeComputeInfo *producer,
                               uintptr_t producer_stream,
                               const struct OrtNodeComputeInfo *consumer,
                               uintptr_t consumer_stream);
  uint32_t reserved_fusion;
  /* Optional diagnostics. Query 0 returns a UTF-8 JSON array of
   * [owner,name,group,family_owner,family_name]. Before creating an EP,
   * set nxrt.fusion.v1 to {"id":N,"disabled":[[owner,name],...]}.
   * Query the unique nonzero N while that instance is alive to get
   * [counts,partitions]. Counts are [[owner,name,attempts,proposals,changed,skipped],...].
   * Partitions are ordered arrays of committed operator strings, or [] when
   * unavailable. Never include proposals or instance-specific IDs.
   * Return SIZE_MAX on failure. Return the byte count excluding any NUL.
   * Write exactly that many bytes only when out is non-null and capacity
   * suffices. The caller owns out. No pointers may be retained. */
  size_t (*fusion_diagnostics)(uint64_t id, uint8_t *out, size_t capacity);
} NxrtEpExtensionsV1;

/* Populate *out and return 0 on success, or non-zero with a NUL-terminated
 * UTF-8 diagnostic in error_buf[..error_capacity]. */
int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error_buf,
                                    size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
