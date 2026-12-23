#ifndef NXRT_RESOURCES_H
#define NXRT_RESOURCES_H
#include <stddef.h>
#include <stdint.h>

/* These handles are opaque. Consumers calling through OrtApi include their ABI header explicitly. */
typedef struct OrtGraph OrtGraph;
typedef struct OrtKernelContext OrtKernelContext;
typedef struct OrtMemoryInfo OrtMemoryInfo;
typedef struct OrtStatus OrtStatus;
#ifdef __cplusplus
extern "C" {
#endif
#define NXRT_RESOURCE_API_VERSION 1u
/* Obtain with OrtApi.GetExecutionProviderApi("nxrt", 1, &api).
 * Version 0 is namespace discovery: it returns the current table with a stable
 * readable uint32_t struct_size/version prefix. Read only that prefix until the
 * version and complete size are supported. An unknown version is an error in
 * the consumer, never evidence that the namespace or resource envelope is absent.
 * Check both version and struct_size before calling table fields.
 * These are read/retain views, never quota/admission interfaces.
 * All pointers must be live, correctly typed, aligned, and owned by this host.
 * Graph/context views expire when their callback returns. Retained-handle views
 * expire at release. Native handles are borrowed: retain the scope through ALL
 * asynchronous work and escaped data, then release after actual completion.
 * retain_scope requires the live originating Compute context. Async exports
 * keep the caller module loader handle resident to process exit, because ORT
 * has no post-callback unload handshake. This pins code, not the compiled plan.
 * Native backing/context ownership remains the lease provider's responsibility.
 * Scope clones do not grant exclusive scratch. The native binding must support
 * shared concurrent use or serialize conflicts through actual device completion.
 * Suballocations must not overlap and reset/recycle must wait for all uses.
 * Do not compare opaque pointer addresses for model identity; use same_domain.
 * Release consumes an owned handle once, even if it reports an error; NULL is OK.
 * Statuses use OrtApi.GetErrorMessage/GetErrorCode/ReleaseStatus.
 * Provider implementations must pin their native backing, source owners and
 * callback code/context through every retained scope. Retain does not add funds.
 */
typedef struct NxrtDomain NxrtDomain;
typedef struct NxrtOwnedDomain NxrtOwnedDomain;
typedef struct NxrtScope NxrtScope;
typedef struct NxrtOwnedScope NxrtOwnedScope;
typedef struct NxrtOwnedSource NxrtOwnedSource;
typedef enum NxrtFundingTier { NXRT_FUNDING_DEVICE=0, NXRT_FUNDING_HOST=1, NXRT_FUNDING_DISK=2 } NxrtFundingTier;
/* A source info view borrows original immutable bytes until its originating
 * Compute returns. Retain before escaping. present=0 is not import permission.
 * The complete backing is certified, not just the first initializer window.
 * Funding is original admission; source queries/retains never add payload quota. */
typedef struct NxrtSourceInfo {
  uint32_t struct_size;
  uint32_t present;
  uint64_t identity;
  const void* base;
  uint64_t backing_bytes;
  uint64_t view_offset;
  uint64_t view_bytes;
  uint64_t funded_bytes;
  uint32_t funding_tier;
  uint32_t funding_index;
  /* OS padding permitted for imports. Keep view validation on backing_bytes. */
  uint64_t import_backing_bytes;
} NxrtSourceInfo;
typedef enum NxrtDeviceKind {
  NXRT_DEVICE_CPU=0, NXRT_DEVICE_CUDA=1, NXRT_DEVICE_ROCM=2,
  NXRT_DEVICE_COREML=3, NXRT_DEVICE_MLX=4, NXRT_DEVICE_WEBGPU=5,
  NXRT_DEVICE_QNN=6, NXRT_DEVICE_OPENVINO=7, NXRT_DEVICE_CUSTOM=8
} NxrtDeviceKind;
typedef enum NxrtResourceClass {
  NXRT_RESOURCE_WEIGHTS=0, NXRT_RESOURCE_SESSION_WORKSPACE=1,
  NXRT_RESOURCE_KV_CACHE=2, NXRT_RESOURCE_STEP_WORKSPACE=3
} NxrtResourceClass;
typedef struct NxrtResourceSlot {
  uint32_t struct_size;
  uint8_t binding[16]; /* provider-issued ABI AND context identity */
  uint32_t device_kind; /* execution device; never implies a funding tier */
  uint32_t device_index;
  uint32_t custom_device_id; /* zero unless Custom */
  uint32_t resource_class;
} NxrtResourceSlot;
typedef struct NxrtScopeInfo {
  uint32_t struct_size;
  uint64_t identity;
  uint64_t funded_bytes; /* physical funding capacity, not VMM VA extent */
  void* native_handle;
} NxrtScopeInfo;
typedef struct NxrtResourceApi {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus* (*graph_domain)(const OrtGraph*, const NxrtDomain**);
  OrtStatus* (*retain_domain)(const NxrtDomain*, NxrtOwnedDomain**);
  OrtStatus* (*owned_domain_view)(const NxrtOwnedDomain*, const NxrtDomain**);
  OrtStatus* (*same_domain)(const NxrtDomain*, const NxrtDomain*, uint32_t*);
  OrtStatus* (*release_domain)(NxrtOwnedDomain*);
  OrtStatus* (*context_scope)(const OrtKernelContext*, const NxrtResourceSlot*, const NxrtScope**);
  OrtStatus* (*retain_scope)(const OrtKernelContext*, const NxrtScope*, NxrtOwnedScope**);
  OrtStatus* (*owned_scope_view)(const NxrtOwnedScope*, const NxrtScope**);
  OrtStatus* (*scope_info)(const NxrtScope*, NxrtScopeInfo*);
  OrtStatus* (*release_scope)(NxrtOwnedScope*);
  /* Explicit optional-envelope query. Missing requested slots remain errors;
   * consumers must never infer absence from an error string or failed lookup. */
  OrtStatus* (*context_has_resources)(const OrtKernelContext*, uint32_t*);
  OrtStatus* (*context_input_source_info)(const OrtKernelContext*, size_t, NxrtSourceInfo*);
  OrtStatus* (*retain_context_input_source)(const OrtKernelContext*, size_t, NxrtOwnedSource**);
  OrtStatus* (*owned_source_info)(const NxrtOwnedSource*, NxrtSourceInfo*);
  OrtStatus* (*release_source)(NxrtOwnedSource*);
  /* Optional trailing callback (present when struct_size includes it).
   * Reports *out = 1 iff slot `index` is backed by a host-owned immutable
   * fixed initializer whose OrtValue*, data pointer, shape, dtype, residency
   * and ExternalMmap provenance cannot change across Compute calls. */
  OrtStatus* (*context_input_is_fixed)(const OrtKernelContext*, size_t, uint32_t*);

} NxrtResourceApi;

/* Private Native capability from GetExecutionProviderApi("nxrt.device_submission", 1).
 * Only an active strict Device Compute may obtain its exact nonzero native
 * stream. Native retains the invocation State and all bound storage through
 * Flush or quarantine. The returned handle must not be reused as proof for
 * another invocation. Ordinary ORT stream lookup is not this capability. */
typedef struct NxrtDeviceSubmissionApi {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus* (*active_stream)(const OrtKernelContext*, uintptr_t*);
} NxrtDeviceSubmissionApi;

/* v2 (query the same name with version 2 only) certifies the active retained
 * slot in its originating compiled plan and on its exact stream. No members
 * may be reused to certify another call. A zero descriptor is ordinary v1.
 * The host keeps both banks and the two Compute states until retirement,
 * and quarantines them together if completion is unknown. */
typedef struct NxrtDeviceReplaySubmission {
  uintptr_t stream;
  uintptr_t plan;
  uint64_t slot;
  uint64_t generation;
} NxrtDeviceReplaySubmission;
typedef struct NxrtDeviceReplayApi {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus* (*active_slot)(const OrtKernelContext*, NxrtDeviceReplaySubmission*);
} NxrtDeviceReplayApi;

typedef struct NxrtDeviceReplayStatePair {
  size_t past;
  size_t present;
} NxrtDeviceReplayStatePair;

/* Optional Native plugin export, independent of the ORT tables.
 * Only 1 certifies every ordered compiled pair and the given positions input
 * and axis together. The exclusive allocation of each past/present pair is
 * disjoint from all other pairs and inputs. The past handle is identity only.
 * The host seals a consecutive INT64 position span at the committed end.
 * On success and failure writes are confined to those rows of each slab.
 * Success replaces the whole span before reading it. Never read the inactive
 * suffix or access any loan after completion. The query borrows its arguments
 * only for this call and cannot execute or change the plan. */
struct OrtNodeComputeInfo;
uint8_t nxrt_query_device_append_v1(const struct OrtNodeComputeInfo* info,
                                    const NxrtDeviceReplayStatePair* pairs,
                                    size_t count, size_t positions, uint32_t axis);

/* v3 (explicit version 3 lookup) acquires an already-owned scratch slot in
 * compiled order. Dtype and bytes describe the logical view, not capacity.
 * The address must not escape the certified replay recording. */
typedef struct NxrtDeviceReplayIndexSeal {
  size_t input;
  int32_t onnx_dtype;
  int64_t rows;
} NxrtDeviceReplayIndexSeal;
typedef struct NxrtDeviceReplayScratchApi {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus* (*allocate)(const OrtKernelContext*, const OrtMemoryInfo*,
                         size_t slot, int32_t dtype, size_t bytes, void**);
  /* Optional trailing callback (when present in struct_size). */
  uint8_t (*verify_index)(const OrtKernelContext*, NxrtDeviceReplayIndexSeal,
                          uintptr_t address);
} NxrtDeviceReplayScratchApi;
typedef struct NxrtDeviceReplayScratchSpec {
  size_t slot;
  size_t source_input;
  int32_t onnx_dtype;
  size_t trailing_width;
} NxrtDeviceReplayScratchSpec;

/* An optional export from the compiled plugin image:
 * uint8_t nxrt_query_retained_device_v3(const OrtNodeComputeInfo*,
 *                                      const NxrtDeviceReplayStatePair*,
 *                                      size_t pair_count,
 *                                      NxrtDeviceReplayScratchSpec* scratch,
 *                                      size_t* scratch_count,
 *                                      NxrtDeviceReplayIndexSeal*);
 * Return 1 only for the exact compiled graph-only plan and complete carry
 * boundary. scratch_count's input is writable array capacity, independent
 * of pair_count. On success it reports the length of the complete ordered
 * scratch route, which must not exceed the supplied capacity.
 * Each scratch dtype and source input determine physical capacity and runtime
 * logical bytes, optionally with a nonzero appended row width. A nonzero seal
 * requires validation of the exact signed Host staging bytes against its row
 * count. No retained allocations or Compute call may precede this authorization.
 */
#ifdef __cplusplus
}
#endif
#endif
