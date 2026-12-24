#ifndef NXRT_DEVICE_REGION_WORK_H
#define NXRT_DEVICE_REGION_WORK_H
#include <stddef.h>
#include <stdint.h>

typedef struct OrtEpGraphSupportInfo OrtEpGraphSupportInfo;
typedef struct OrtNode OrtNode;
typedef struct OrtNodeFusionOptions OrtNodeFusionOptions;
typedef struct OrtStatus OrtStatus;

#ifdef __cplusplus
extern "C" {
#endif

#define NXRT_DEVICE_REGION_WORK_API_VERSION 1u

typedef struct NxrtDeviceKernelWorkV1 {
  uint64_t bytes_moved;
  uint64_t flops;
  int32_t compute_onnx_type; /* UNDEFINED (0) is valid only for zero FLOPs. */
  uint32_t launch_count;
} NxrtDeviceKernelWorkV1;

/* Query OrtApi.GetExecutionProviderApi("nxrt.device_region_work", 1, &api).
 * Check struct_size and version. If unavailable, publish an ordinary claim.
 *
 * This callback replaces AddNodesToFuse for one claim in the current
 * GetCapability call. It copies at most 4096 work records before returning.
 * Report the complete lowering, in dispatch order, without host transfers.
 * If any work is unknown, publish an ordinary claim instead. Estimates grant
 * no authority to allocate resources or execute. All graph pointers must be
 * live handles from the same GetCapability call. Serialize all writes to the
 * same support handle, including ordinary AddNodesToFuse calls.
 */
typedef struct NxrtDeviceRegionWorkApiV1 {
  uint32_t struct_size;
  uint32_t version;
  OrtStatus *(*add_nodes_with_work)(
      OrtEpGraphSupportInfo *, const OrtNode *const *, size_t,
      const OrtNodeFusionOptions *, const NxrtDeviceKernelWorkV1 *, size_t);
} NxrtDeviceRegionWorkApiV1;

#ifdef __cplusplus
}
#endif
#endif
