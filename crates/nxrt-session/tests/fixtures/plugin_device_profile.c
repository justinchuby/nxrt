#include "onnxruntime_c_api.h"
#include "../../../nxrt-ep-api/include/nxrt_device_region_work.h"
#include "../../../nxrt-ep-api/include/nxrt_resources.h"
#include <string.h>
#include <stdlib.h>

static const OrtApi *api;
static const OrtHardwareDevice *advertised;
static int mode;
static bool dynamic_scratch;
static bool packed_projection;
static int8_t packed_codes[32];
static float compiled_weight;
static size_t copies;
static size_t feedback_allocations, feedback_local_copies;
static uintptr_t feedback_from, feedback_to;
static size_t growth_bytes;
// Observe address reuse without retaining or reading transfer payloads.
static uintptr_t growth_from, growth_to;
uintptr_t fixture_growth_from(void) { return growth_from; }
uintptr_t fixture_growth_to(void) { return growth_to; }
static size_t growth_live_allocations;
static bool refuse_second_growth_allocation;
size_t fixture_growth_live_allocations(void) { return growth_live_allocations; }
static size_t growth_fail_fence_at;
size_t fixture_growth_bytes(void) { return growth_bytes; }
static size_t staged_compute_calls;
static size_t deferred_compiles;
static bool synchronous_deferred;
static bool deferred_negates;
static bool offer_empty_claim;
void fixture_offer_empty_claim(void) { offer_empty_claim = true; }
static bool offer_neg_pair;
static bool offer_neg_pair_only_on_source;
static size_t neg_pair_confirmations;
void fixture_offer_neg_pair(void) { offer_neg_pair = true; }
void fixture_offer_neg_pair_only_on_source(void) {
    offer_neg_pair = true;
    offer_neg_pair_only_on_source = true;
}
size_t fixture_neg_pair_confirmations(void) { return neg_pair_confirmations; }
static bool offer_all_profile_nodes;
void fixture_offer_all_profile_nodes(void) { offer_all_profile_nodes = true; }
static bool offer_reordered_owned_remainder;
static int device_proposals;
void fixture_offer_reordered_owned_remainder(void) { offer_reordered_owned_remainder = true; }
static bool decline_raw_only_node;
static bool malformed_raw_only_node;
void fixture_decline_raw_only_node(uint8_t malformed) {
    decline_raw_only_node = true;
    malformed_raw_only_node = malformed != 0;
}
static bool deferred_relu;
static bool single_token_attention;
static bool reports_device_work;
static bool fail_priced_split;
static size_t priced_split_claims;
void fixture_fail_priced_split(uint8_t fail) { fail_priced_split = fail != 0; }
size_t fixture_priced_split_claims(void) { return priced_split_claims; }
static bool duplicate_deferred_claim;
void fixture_offer_duplicate_nodes(void) { duplicate_deferred_claim = true; }
static bool host_requires_single_node;
void fixture_require_single_host_node(void) { host_requires_single_node = true; }
static bool offer_retained_neg_identity;
void fixture_offer_retained_neg_identity(void) { offer_retained_neg_identity = true; }
void fixture_offer_retained_neg_identity_with_hints(void) {
    offer_retained_neg_identity = true;
    offer_all_profile_nodes = true;
}
static size_t factory_calls, capability_calls, compile_calls;
void fixture_build_stats(size_t *counts) {
    counts[0] = factory_calls;
    counts[1] = capability_calls;
    counts[2] = compile_calls;
}
static bool fail_deferred_compile;
static bool require_scope;
static uint64_t seen_scope;
uint64_t fixture_scope_identity(void) { return seen_scope; }

size_t fixture_staged_compute_calls(void) { return staged_compute_calls; }
static size_t resident_calls;
static size_t resident_uploads, resident_readbacks;
static size_t stream_creations;
static size_t retained_allocations;
static size_t append_allocations, append_upload_bytes, append_download_bytes;
// Addresses only. The fixture never dereferences a destination after CopyTensors.
static uintptr_t last_downloads[2];
static uintptr_t append_positions[2];
uintptr_t fixture_append_positions(size_t age) {
    return age < 2 ? append_positions[age] : 0;
}
uintptr_t fixture_readback_address(size_t age) {
    return age < 2 ? last_downloads[age] : 0;
}
void fixture_append_stats(size_t *counts) {
    counts[0] = append_allocations;
    counts[1] = append_upload_bytes;
    counts[2] = append_download_bytes;
    counts[3] = mode == 20 ? deferred_compiles : staged_compute_calls;
}

size_t fixture_device_stream_creations(void) { return stream_creations; }

#define CHECK(call) do { OrtStatus *s = (call); if (s) return s; } while (0)

struct PairCall {
    const float *x, *v;
    float *first, *second;
    struct ResidentStream *stream;
};

struct DeferredCall {
    const float *x;
    float *y;
    struct ResidentStream *stream;
};

static bool pair_decline, pair_feed, pair_no_local, emit_pair, restore_whole_pair;
static bool pair_revision_two;
static size_t fail_copy_at;
struct ResidentStream {
    OrtSyncStreamImpl api;
    float *pending;
    float *scratch;
    float increment;
    struct PairCall *recording;
    struct DeferredCall *deferred;
    size_t deferred_remaining;
    bool recorded, fail_flush;
};

static void *stream_handle(OrtSyncStreamImpl *stream) { return stream; }
static void stream_release(OrtSyncStreamImpl *stream) { free(stream); }
static OrtStatus *stream_flush(OrtSyncStreamImpl *stream) {
    struct ResidentStream *current = (struct ResidentStream *)stream;
    if (current->recorded) {
        current->recorded = false;
        return NULL;
    }
    if (current->fail_flush)
        return api->CreateStatus(ORT_FAIL, "fixture replay fence failed");
    float *pending = current->pending;
    if (!pending)
        return api->CreateStatus(ORT_FAIL, "fixture did not submit resident output");
    if (current->scratch) {
        *pending = *current->scratch;
        current->scratch = NULL;
    }
    if (mode == 22 || (mode == 20 && (deferred_negates || deferred_relu))) {
        *pending = deferred_relu ? (*pending > 0.0f ? *pending : 0.0f) : -*pending;
        current->pending = NULL;
        return NULL;
    }
    if (mode == 20 && (packed_projection || single_token_attention)) {
        current->pending = NULL;
        return NULL;
    }
    *pending += (mode == 18 || mode == 21) ? current->increment : 1;
    if (mode == 18 || mode == 20 || mode == 21) current->pending = NULL;
    return NULL;
}
static bool stream_aware(const OrtEpFactory *factory) { return mode == 1 || mode == 4 || mode == 5 || mode == 7 || mode == 8 || mode == 9 || mode == 10 || mode == 11 || mode == 18 || mode == 19 || mode == 20 || mode == 21 || mode == 22; }
static OrtStatus *create_stream(OrtEpFactory *factory, const OrtMemoryDevice *device,
                                const OrtKeyValuePairs *options, OrtSyncStreamImpl **out) {
    if (mode == 11 && retained_allocations)
        return api->CreateStatus(ORT_FAIL, "previous retained fixture still owns Device buffers");
    struct ResidentStream *stream = calloc(1, sizeof(*stream));
    if (!stream)
        return api->CreateStatus(ORT_FAIL, "fixture could not allocate stream");
    stream->api = (OrtSyncStreamImpl){
        .ort_version_supported = ORT_API_VERSION, .GetHandle = stream_handle,
        .Flush = stream_flush, .Release = stream_release,
    };
    *out = &stream->api;
    ++stream_creations;
    return NULL;
}

static char claimed_model_path[4096];
static unsigned batch_compiles, batch_releases, live_batch_infos, invalid_batch_release;
static OrtNodeComputeInfo *staged_infos[2];
static char first_fused_name[80];

static OrtStatus *check_model_path(const OrtGraph *graph, int allow_first_claim) {
    const ORTCHAR_T *path = NULL;
    CHECK(api->Graph_GetModelPath(graph, &path));
    if (!path || path[0] != '/' || strlen(path) >= sizeof(claimed_model_path))
        return api->CreateStatus(ORT_FAIL, "fixture expected an absolute model path");
    if (!claimed_model_path[0] && allow_first_claim)
        memcpy(claimed_model_path, path, strlen(path) + 1);
    if (strcmp(claimed_model_path, path))
        return api->CreateStatus(ORT_FAIL, "selected model path changed since discovery");
    return NULL;
}

static size_t whole_node_count(void) {
    return restore_whole_pair ? 1 : mode == 10 ? 4 : 2;
}

static OrtStatus *capability(OrtEp *ep, const OrtGraph *graph, OrtEpGraphSupportInfo *support) {
    ++capability_calls;
    if (mode == 16)
        return api->CreateStatus(ORT_FAIL, "fixture without a release callback must not reach GetCapability");
    const OrtNode *nodes[128];
    size_t count;
    OrtStatus *status = api->Graph_GetNumNodes(graph, &count);
    if (status)
        return status;
    if ((mode == 17 || mode == 19 || mode == 20)
            ? count > (offer_all_profile_nodes ? sizeof(nodes) / sizeof(nodes[0])
                : reports_device_work && deferred_relu ? 8 : 4)
            : count != whole_node_count())
        return api->CreateStatus(ORT_FAIL, "fixture received the wrong graph node count");
    if (mode == 13)
        CHECK(check_model_path(graph, 1));
    status = api->Graph_GetNodes(graph, nodes, count);
    if (status)
        return status;
    if (restore_whole_pair) {
        const char *op;
        CHECK(api->Node_GetOperatorType(nodes[0], &op));
        if (strcmp(op, "EPContext"))
            return api->CreateStatus(ORT_FAIL, "expected a single restored EPContext");
    }
    if (offer_reordered_owned_remainder) {
        OrtNodeFusionOptions owns = {ORT_API_VERSION, true};
        if (device_proposals && count >= 2) {
            const OrtNode *reversed[] = {nodes[1], nodes[0]};
            return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, reversed, 2, &owns);
        }
        if (count == 1) {
            const char *op = NULL;
            CHECK(api->Node_GetOperatorType(nodes[0], &op));
            if (!strcmp(op, "Add"))
                return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, nodes, 1, &owns);
        }
        return NULL;
    }
    if (decline_raw_only_node && count == 1) {
        const char *name = NULL;
        CHECK(api->Node_GetName(nodes[0], &name));
        if (name && !strcmp(name, "raw_only")) {
            if (malformed_raw_only_node)
                return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, NULL, 0, NULL);
            return NULL;
        }
    }
    if (offer_empty_claim)
        return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, NULL, 0, NULL);
    if (offer_neg_pair && (!offer_neg_pair_only_on_source || count > 1)) {
        const OrtNode *pair[2];
        size_t used = 0;
        for (size_t i = 0; i < count && used < 2; ++i) {
            const char *op = NULL;
            CHECK(api->Node_GetOperatorType(nodes[i], &op));
            if (!strcmp(op, "Neg"))
                pair[used++] = nodes[i];
        }
        if (used != 2)
            return NULL;
        if (count == 2) {
            ++neg_pair_confirmations;
            if (offer_neg_pair_only_on_source)
                return NULL;
        }
        return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, pair, 2, NULL);
    }
    if (reports_device_work && deferred_relu && count == 1) {
        const char *name;
        CHECK(api->Node_GetName(nodes[0], &name));
        if (name && !strcmp(name, "split_only")) {
            ++priced_split_claims;
            if (fail_priced_split)
                return api->CreateStatus(ORT_FAIL, "fixture split-only capability failure");
        }
    }
    if (duplicate_deferred_claim && count > 0) {
        const OrtNode *repeated[] = {nodes[0], nodes[0]};
        return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, repeated, 2, NULL);
    }
    if (mode == 17 && host_requires_single_node && count != 1)
        return NULL;
    if (mode == 20 && offer_retained_neg_identity) {
        const OrtNode *pair[2] = {NULL, NULL};
        const OrtNode *seed = NULL;
        const OrtNode *remainder_neg = NULL;
        for (size_t i = 0; i < count; ++i) {
            const char *name = NULL;
            CHECK(api->Node_GetName(nodes[i], &name));
            if (!name) continue;
            if (!strcmp(name, "seed")) seed = nodes[i];
            if (!strcmp(name, "paired_neg")) pair[0] = nodes[i];
            if (!strcmp(name, "paired_identity")) pair[1] = nodes[i];
            if (!strcmp(name, "remainder_neg")) remainder_neg = nodes[i];
            if (!strcmp(name, "independent") || (device_proposals && !strcmp(name, "hinted_relu")))
                CHECK(api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, &nodes[i], 1, NULL));
        }
        if (seed)
            return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, &seed, 1, NULL);
        if (remainder_neg)
            CHECK(api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, &remainder_neg, 1, NULL));
        if (pair[0] && pair[1])
            return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, pair, 2, NULL);
        return NULL;
    }
    if (mode == 17 || mode == 19 || mode == 20) {
        for (size_t i = 0; i < count; ++i) {
            const char *op = NULL;
            CHECK(api->Node_GetOperatorType(nodes[i], &op));
            if (mode == 20 && !strcmp(op, "MulMat")) {
                OrtNodeFusionOptions owns_weights = {ORT_API_VERSION, true};
                return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(
                    support, &nodes[i], 1, &owns_weights);
            }
            const char *supported = mode == 19 ? "TestAppend" :
                mode == 20 && single_token_attention ? "Attention" :
                mode == 20 ? (deferred_relu ? "Relu" : deferred_negates ? "Neg" : "Deferred") : "Add";
            if (!strcmp(op, supported)) {
                if (offer_all_profile_nodes) {
                    CHECK(api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, &nodes[i], 1, NULL));
                    continue;
                }
                if (reports_device_work) {
                    const void *table = NULL;
                    CHECK(api->GetExecutionProviderApi("nxrt.device_region_work",
                                                       NXRT_DEVICE_REGION_WORK_API_VERSION, &table));
                    const NxrtDeviceRegionWorkApiV1 *work_api = table;
                    if (!work_api || work_api->struct_size < sizeof(*work_api)
                        || work_api->version != NXRT_DEVICE_REGION_WORK_API_VERSION)
                        return api->CreateStatus(ORT_FAIL, "fixture requires v1 Device region work reporting");
                    const NxrtDeviceKernelWorkV1 work[] = {
                        {17, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, 2},
                        {11, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, 1},
                    };
                    return work_api->add_nodes_with_work(support, &nodes[i], 1, NULL, work,
                                                         sizeof(work) / sizeof(work[0]));
                }
                return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(support, &nodes[i], 1, NULL);
            }
        }
        return NULL;
    }
    if (mode == 22) {
        for (size_t i = 0; i < count; ++i)
            CHECK(api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(
                support, &nodes[i], 1, NULL));
        return NULL;
    }
    if (mode == 6) {
        const char *op = NULL;
        CHECK(api->Node_GetOperatorType(nodes[0], &op));
        if (strcmp(op, "Add"))
            return api->CreateStatus(ORT_FAIL, "staged fixture claims only Add");
    }
    OrtNodeFusionOptions options = {ORT_API_VERSION, true};
    return api->GetEpApi()->EpGraphSupportInfo_AddNodesToFuse(
        support, nodes, (mode == 2 || mode == 6) ? 1 : count,
        (mode == 3 || mode == 6 || mode == 7) ? &options : NULL);
}

static OrtStatus *create_state(OrtNodeComputeInfo *info, OrtNodeComputeContext *context, void **state) {
    *state = NULL;
    return NULL;
}

// The recorded program retains exact input/output addresses. Only replay
// submits a recorded pair. The second result is completed by Flush.
static void submit_pair(const struct PairCall *call) {
    // Preserve stream ordering for forwarded reads in an ordered submission.
    if (call->stream->pending)
        *call->stream->pending += call->stream->increment;
    *call->first = *call->v + *call->x;
    *call->second = *call->first;
    call->stream->pending = call->second;
    call->stream->increment = *call->x;
}

static OrtStatus *check_prepared_scope(OrtKernelContext *context) {
    const void *capability;
    CHECK(api->GetExecutionProviderApi("nxrt", NXRT_RESOURCE_API_VERSION, &capability));
    const NxrtResourceApi *resources = capability;
    if (!resources || resources->version != NXRT_RESOURCE_API_VERSION ||
        resources->struct_size < sizeof(*resources))
        return api->CreateStatus(ORT_FAIL, "scoped fixture needs the complete resource API v1");
    uint32_t present = 0;
    CHECK(resources->context_has_resources(context, &present));
    if (!present) return api->CreateStatus(ORT_FAIL, "missing prepared execution resources");
    NxrtResourceSlot slot = { .struct_size = sizeof(slot), .device_kind = NXRT_DEVICE_CPU,
                              .resource_class = NXRT_RESOURCE_SESSION_WORKSPACE };
    memset(slot.binding, 23, sizeof(slot.binding));
    const NxrtScope *scope;
    CHECK(resources->context_scope(context, &slot, &scope));
    NxrtScopeInfo details = { .struct_size = sizeof(details) };
    CHECK(resources->scope_info(scope, &details));
    if (details.funded_bytes != 64 || !details.native_handle ||
        *(const uint8_t *)details.native_handle != 7)
        return api->CreateStatus(ORT_FAIL, "expected the original 64-byte fixture arena");
    NxrtOwnedScope *retained;
    CHECK(resources->retain_scope(context, scope, &retained));
    CHECK(resources->release_scope(retained));
    seen_scope = details.identity;
    return NULL;
}

static OrtStatus *compute(OrtNodeComputeInfo *info, void *state, OrtKernelContext *context) {
    if (mode == 21) {
        // Two Add nodes. The larger profile reverses the output ports.
        // Keep the scalar unfinished until Flush, just as for the pair fixture.
        const OrtValue *input;
        const void *x, *v;
        void *stream, *next_x, *next_v;
        OrtValue *output;
        size_t bytes, scalar;
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        CHECK(api->GetTensorData(input, &x));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorSizeInBytes(input, &scalar));
        CHECK(api->GetTensorData(input, &v));
        if (!stream || (bytes != 16 && bytes != 32) || scalar != sizeof(float))
            return api->CreateStatus(ORT_FAIL, "expected [2,capacity] and scalar growth inputs");
        size_t index = bytes == 32;
        const int64_t shape[] = {2, (int64_t)(bytes / (2 * sizeof(float)))};
        const int64_t one[] = {1};
        CHECK(api->KernelContext_GetOutput(context, index, shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &next_x));
        CHECK(api->KernelContext_GetOutput(context, 1 - index, one, 1, &output));
        CHECK(api->GetTensorMutableData(output, &next_v));
        for (size_t i = 0; i < bytes / sizeof(float); ++i)
            ((float *)next_x)[i] = ((const float *)x)[i] + *(const float *)v;
        // A third input supplies an independent increment for v. With
        // two inputs the original recurrence doubles v at the fence.
        size_t inputs;
        CHECK(api->KernelContext_GetInputCount(context, &inputs));
        const void *increment = v;
        if (inputs == 3) {
            CHECK(api->KernelContext_GetInput(context, 2, &input));
            CHECK(api->GetTensorSizeInBytes(input, &scalar));
            if (scalar != sizeof(float))
                return api->CreateStatus(ORT_FAIL, "expected one scalar increment");
            CHECK(api->GetTensorData(input, &increment));
        }
        *(float *)next_v = *(const float *)v;
        struct ResidentStream *queue = stream;
        queue->pending = next_v;
        queue->increment = *(const float *)increment;
        queue->fail_flush = ++staged_compute_calls == growth_fail_fence_at;
        return NULL;
    }
    if (require_scope) CHECK(check_prepared_scope(context));
    if (mode == 20) {
        const OrtValue *input;
        const void *x;
        void *stream, *y;
        OrtValue *output;
        size_t bytes;
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        CHECK(api->KernelContext_GetInput(context, single_token_attention ? 2 : 0, &input));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        CHECK(api->GetTensorData(input, &x));
        if (single_token_attention) {
            // One unmasked key gives softmax weight one, so the result is V.
            const int64_t dims[] = {1, 1, 1, 1};
            if (!stream || bytes != sizeof(float))
                return api->CreateStatus(ORT_FAIL, "expected a scalar value and an ordered stream");
            CHECK(api->KernelContext_GetOutput(context, 0, dims, 4, &output));
            CHECK(api->GetTensorMutableData(output, &y));
            memcpy(y, x, bytes);
            ((struct ResidentStream *)stream)->pending = y;
            return NULL;
        }
        if (packed_projection) {
            const int64_t output_shape[] = {1, 1};
            if (bytes != 32 * sizeof(float) || !stream)
                return api->CreateStatus(ORT_FAIL, "expected one Q8_0 activation row and a stream");
            CHECK(api->KernelContext_GetOutput(context, 0, output_shape, 2, &output));
            CHECK(api->GetTensorMutableData(output, &y));
            float sum = 0;
            for (size_t i = 0; i < 32; ++i)
                sum += ((const float *)x)[i] * packed_codes[i];
            *(float *)y = sum;
            ((struct ResidentStream *)stream)->pending = y;
            return NULL;
        }
        if (!bytes || bytes % sizeof(float))
            return api->CreateStatus(ORT_FAIL, "expected a nonempty float vector");
        if ((deferred_negates || deferred_relu) && bytes != sizeof(float))
            return api->CreateStatus(ORT_FAIL, "expected one float for deferred unary dispatch");
        const int64_t shape[] = {(int64_t)(bytes / sizeof(float))};
        if (synchronous_deferred) {
            if (stream) return api->CreateStatus(ORT_FAIL, "unexpected stream for synchronous Compute");
            size_t count;
            CHECK(api->KernelContext_GetOutputCount(context, &count));
            for (size_t port = 0; port < count; ++port) {
                CHECK(api->KernelContext_GetOutput(context, port, shape, 1, &output));
                CHECK(api->GetTensorMutableData(output, &y));
                for (size_t i = 0; i < bytes / sizeof(float); ++i) {
                    float v = ((const float *)x)[i];
                    ((float *)y)[i] = deferred_relu ? (v > 0 ? v : 0) : v + (float)(port + 1);
                }
            }
            // On the second call the upstream Neg produces a positive value.
            // Ignore a refused request after writing both outputs.
            if (dynamic_scratch && *(const float *)x > 0) {
                const OrtMemoryInfo *memory;
                void *scratch = y;
                CHECK(api->GetTensorMemoryInfo(output, &memory));
                OrtStatus *status = api->KernelContext_GetScratchBuffer(context, memory, bytes, &scratch);
                if (!status) return api->CreateStatus(ORT_FAIL, "unexpected synchronous scratch");
                api->ReleaseStatus(status);
                if (scratch) return api->CreateStatus(ORT_FAIL, "stale scratch pointer");
            }
            return NULL;
        }
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &y));
        if (!stream) return api->CreateStatus(ORT_FAIL, "missing ordered stream");
        struct ResidentStream *queue = stream;
        if (queue->deferred) {
            if (!queue->deferred_remaining || bytes != sizeof(float))
                return api->CreateStatus(ORT_FAIL, "expected a recorded scalar Deferred call");
            *queue->deferred++ = (struct DeferredCall){x, y, queue};
            --queue->deferred_remaining;
            return NULL;
        }
        // Ordered calls see the prior result. The final write stays pending until Flush.
        if (queue->pending) *queue->pending += 1;
        memcpy(y, x, bytes);
        queue->pending = y;
        if (dynamic_scratch && *(const float *)x != 0) {
            const OrtMemoryInfo *memory;
            void *scratch = NULL;
            size_t bytes = *(const float *)x > 8 ? 16 : 8;
            CHECK(api->GetTensorMemoryInfo(output, &memory));
            CHECK(api->KernelContext_GetScratchBuffer(context, memory, bytes, &scratch));
            queue->scratch = scratch;
            *queue->scratch = *(const float *)x;
            *(float *)y = -99; // Flush must read the live scratch first.
        }
        queue->fail_flush = !deferred_negates && !deferred_relu && *(const float *)x == -2;
        if (!deferred_negates && !deferred_relu && *(const float *)x == -1)
            return api->CreateStatus(ORT_FAIL, "ordered fixture failed after enqueue");
        return NULL;
    }
    if (mode == 19) {
        const void *src[6];
        void *dst[3];
        void *stream;
        const int64_t cache[] = {1, 1, 4, 1};
        size_t bytes[6];
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        for (size_t i = 0; i < 6; i++) {
            const OrtValue *input;
            CHECK(api->KernelContext_GetInput(context, i, &input));
            CHECK(api->GetTensorData(input, &src[i]));
            CHECK(api->GetTensorSizeInBytes(input, &bytes[i]));
        }
        size_t rows = bytes[5] / sizeof(int64_t);
        if (!rows || rows > 2 || bytes[0] != 8 || bytes[1] != 8 ||
            bytes[2] != rows * 2 || bytes[3] != rows * 2 || bytes[4] != rows * 4)
            return api->CreateStatus(ORT_FAIL, "unexpected append geometry");
        const int64_t row[] = {1, 1, (int64_t)rows, 1};
        for (size_t i = 0; i < 3; i++) {
            OrtValue *output;
            CHECK(api->KernelContext_GetOutput(context, i, i == 2 ? row : cache, 4, &output));
            CHECK(api->GetTensorMutableData(output, &dst[i]));
        }
        const int64_t *positions = src[5];
        append_positions[1] = append_positions[0];
        append_positions[0] = (uintptr_t)positions;
        // Tag 97 opts into an ordinary run before binding private state.
        if (stream && ((const uint16_t *)src[2])[0] == 97 &&
            src[0] != dst[0] && src[1] != dst[1]) {
            memcpy(dst[0], src[0], bytes[0]);
            memcpy(dst[1], src[1], bytes[1]);
        } else if (!stream || src[0] != dst[0] || src[1] != dst[1]) {
            return api->CreateStatus(ORT_FAIL, "fixture expected private in-place append");
        }
        // Treat fp16 payloads as tags to detect stale rows.
        for (size_t r = 0; r < rows; r++) {
            int64_t pos = positions[r];
            if (pos < 0 || pos >= 4) return api->CreateStatus(ORT_FAIL, "invalid position");
            float sum = ((const float *)src[4])[r];
            for (size_t i = 0; i < 2; i++) {
                uint16_t *bank = dst[i];
                bank[pos] = ((const uint16_t *)src[i + 2])[r];
                for (int64_t j = 0; j <= pos; j++) sum += bank[j];
            }
            ((float *)dst[2])[r] = sum;
        }
        ((struct ResidentStream *)stream)->pending = dst[2];
        ((struct ResidentStream *)stream)->fail_flush = ((const uint16_t *)src[2])[0] == 98;
        ++staged_compute_calls;
        // Inject failure after writing both provisional rows. Flush still
        // has to drain the queued output before the caller can retry.
        if (((const uint16_t *)src[2])[0] == 99)
            return api->CreateStatus(ORT_FAIL, "fixture failed after private append");
        return NULL;
    }
    if (mode == 18) {
        // Two Add nodes. Finish the second output only at the stream fence.
        if (!pair_feed && copies != 2)
            return api->CreateStatus(ORT_FAIL, "expected only the two initial uploads");
        const OrtValue *input;
        const void *x, *v;
        void *stream, *first, *second;
        OrtValue *output;
        const int64_t shape[] = {1};
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream) return api->CreateStatus(ORT_FAIL, "expected a feedback stream");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &x));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &v));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &first));
        CHECK(api->KernelContext_GetOutput(context, 1, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &second));
        struct PairCall call = {x, v, first, second, stream};
        if (call.stream->recording)
            *call.stream->recording = call;
        else
            submit_pair(&call);
        return NULL;
    }
    if (mode == 17) {
        const OrtValue *input;
        const void *a, *b;
        OrtValue *output;
        void *sum;
        const int64_t shape[] = {2};
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &a));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &b));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &sum));
        for (size_t i = 0; i < 2; ++i)
            ((float *)sum)[i] = ((const float *)a)[i] + ((const float *)b)[i];
        return NULL;
    }
    if (mode == 11) {
        const OrtValue *input;
        const void *token, *past;
        OrtValue *output;
        void *logits, *present, *scratch;
        const OrtMemoryInfo *memory_info;
        const void *capability;
        NxrtDeviceReplaySubmission submission;
        size_t bytes;
        CHECK(api->GetExecutionProviderApi("nxrt.device_submission", 2, &capability));
        CHECK(((const NxrtDeviceReplayApi *)capability)->active_slot(context, &submission));
        if (!submission.stream || submission.plan != (uintptr_t)info)
            return api->CreateStatus(ORT_FAIL, "fixture requires the exact retained replay slot");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &token));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &past));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        int64_t id = *(const int64_t *)token;
        if (id == 7 && bytes)
            return api->CreateStatus(ORT_FAIL, "fresh retained fixture inherited another prefix");
        const int64_t logits_shape[] = {1, 1};
        const int64_t state_shape[] = {1, (int64_t)(bytes / sizeof(float)) + 1};
        CHECK(api->KernelContext_GetOutput(context, 0, logits_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &logits));
        CHECK(api->GetTensorMemoryInfo(output, &memory_info));
        CHECK(api->GetExecutionProviderApi("nxrt.device_submission", 3, &capability));
        CHECK(((const NxrtDeviceReplayScratchApi *)capability)->allocate(
            context, memory_info, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, sizeof(id), &scratch));
        *(int64_t *)scratch = id;
        CHECK(api->KernelContext_GetOutput(context, 1, state_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &present));
        memcpy(present, past, bytes);
        ((float *)present)[bytes / sizeof(float)] = (float)id;
        *(float *)logits = (float)id;
        ((struct ResidentStream *)submission.stream)->pending = id == 14 ? NULL : logits;
        return NULL;
    }
    if (mode == 10) {
        const OrtValue *input;
        const void *token, *past;
        OrtValue *output;
        void *logits, *hidden, *present, *stream;
        size_t token_bytes, past_bytes;
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &token));
        CHECK(api->GetTensorSizeInBytes(input, &token_bytes));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &past));
        CHECK(api->GetTensorSizeInBytes(input, &past_bytes));
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        size_t rows = token_bytes / sizeof(int64_t);
        size_t prefix = past_bytes / sizeof(float);
        int64_t id = *(const int64_t *)token;
        if (!stream || !rows || resident_readbacks != (id == 7 ? 0 : 1) ||
            (id == 8 ? prefix != 1 || *(const float *)past != 7.f : prefix != 0))
            return api->CreateStatus(ORT_FAIL, "hidden fixture received incorrect prefix or readback count");
        const int64_t logits_shape[] = {1, 1};
        const int64_t hidden_shape[] = {1, (int64_t)rows, 1};
        const int64_t state_shape[] = {1, (int64_t)(prefix + rows)};
        CHECK(api->KernelContext_GetOutput(context, 0, logits_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &logits));
        CHECK(api->KernelContext_GetOutput(context, 1, hidden_shape, 3, &output));
        CHECK(api->GetTensorMutableData(output, &hidden));
        CHECK(api->KernelContext_GetOutput(context, 2, state_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &present));
        memcpy(present, past, past_bytes);
        for (size_t row = 0; row < rows; ++row) {
            float value = (float)((const int64_t *)token)[row];
            ((float *)present)[prefix + row] = value;
            ((float *)hidden)[row] = value;
        }
        *(float *)logits = (float)id;
        ((struct ResidentStream *)stream)->pending = id == 14 ? NULL : logits;
        return NULL;
    }
    if (mode == 8) {
        const OrtValue *input;
        const void *token, *past;
        OrtValue *output;
        void *logits, *present, *stream;
        size_t bytes;
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &token));
        CHECK(api->KernelContext_GetInput(context, 1, &input));
        CHECK(api->GetTensorData(input, &past));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        int64_t id = *(const int64_t *)token;
        size_t extent = bytes / sizeof(float);
        if (!stream || !past || resident_uploads != resident_calls + 1 ||
            resident_readbacks != resident_calls || (id == 7 && extent != 0) ||
            (id == 9 && (extent != 2 || ((const float *)past)[0] != 7.f ||
                         ((const float *)past)[1] != 0.f)) ||
            (id == 12 && (resident_calls != 6 || extent != 4 || ((const float *)past)[2] != 9.f)))
            return api->CreateStatus(ORT_FAIL, "decoder growing fixture received incorrect seed, committed prefix or transfer counts");
        const int64_t state_shape[] = {1, (int64_t)extent + 1};
        const int64_t logits_shape[] = {1, 1};
        CHECK(api->KernelContext_GetOutput(context, 1, state_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &present));
        CHECK(api->KernelContext_GetOutput(context, 0, logits_shape, 2, &output));
        CHECK(api->GetTensorMutableData(output, &logits));
        memcpy(present, past, bytes);
        ((float *)present)[extent] = (float)id;
        *(float *)logits = (float)id;
        ((struct ResidentStream *)stream)->pending = logits;
        ++resident_calls;
        return NULL;
    }
    if (mode == 7) {
        const OrtValue *input;
        const void *src;
        OrtValue *output;
        void *dst, *stream;
        size_t bytes, inputs;
        CHECK(api->KernelContext_GetInputCount(context, &inputs));
        if (inputs != 1 || resident_uploads != 0)
            return api->CreateStatus(ORT_FAIL, "expected one runtime input and no uploads");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        size_t n = bytes / sizeof(float);
        if (n != resident_calls || !src)
            return api->CreateStatus(ORT_FAIL, "expected the next invocation geometry");
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream)
            return api->CreateStatus(ORT_FAIL, "expected a Device invocation stream");
        const int64_t shape[] = {(int64_t)n + 1};
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        for (size_t i = 0; i < n; ++i)
            ((float *)dst)[i] = ((const float *)src)[i] + compiled_weight;
        ((float *)dst)[n] = compiled_weight;
        ((struct ResidentStream *)stream)->pending = dst;
        ++resident_calls;
        return NULL;
    }
    if (mode == 1) {
        const OrtValue *input;
        const void *src;
        OrtValue *output;
        void *dst, *stream;
        int64_t shape[] = {2};
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream)
            return api->CreateStatus(ORT_FAIL, "fixture expected the external invocation stream");
        if (((const float *)src)[0] != 5.0f || ((const float *)src)[1] != 2.0f)
            return api->CreateStatus(ORT_FAIL, "fixture expected external input payload");
        memcpy(dst, src, sizeof(float) * 2);
        ((struct ResidentStream *)stream)->pending = dst;
        return NULL;
    }
    if (mode == 4 || mode == 5 || mode == 9) {
        const OrtValue *input;
        const void *seed;
        OrtValue *output;
        void *value, *stream;
        const int64_t shape[] = {1};
        const int64_t decoder_shape[] = {1, 1};
        size_t input_count = 1;
        if (mode == 5 || mode == 9)
            CHECK(api->KernelContext_GetInputCount(context, &input_count));
        const size_t rank = input_count == 2 ? 2 : 1;
        const int64_t *dims = rank == 2 ? decoder_shape : shape;
        CHECK(api->KernelContext_GetInput(context, input_count == 2 ? 1 : 0, &input));
        CHECK(api->GetTensorData(input, &seed));
        if (input_count == 2) {
            const void *token;
            CHECK(api->KernelContext_GetInput(context, 0, &input));
            CHECK(api->GetTensorData(input, &token));
            int64_t expected = *(const int64_t *)token;
            if (expected && !(mode == 9 && expected >= 13) &&
                *(const float *)seed != (float)expected)
                return api->CreateStatus(ORT_FAIL, "decoder did not resume from the expected committed owner");
        }
        CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
        if (!stream || (mode == 4 && (copies != 1 || *(const float *)seed != (resident_calls ? 8.f : 7.f))))
            return api->CreateStatus(ORT_FAIL, "fixture expected a single upload and a completed resident seed");
        if (mode == 5 && (!stream || resident_readbacks != resident_calls ||
                          resident_uploads != 1 + resident_calls * (input_count - 1) + (input_count - 1)))
            return api->CreateStatus(ORT_FAIL, "expected one seed upload and one logits readback per completed invocation");
        CHECK(api->KernelContext_GetOutput(context, input_count == 2 ? 1 : 0, dims, rank, &output));
        CHECK(api->GetTensorMutableData(output, &value));
        *(float *)value = *(const float *)seed;
        ((struct ResidentStream *)stream)->pending = value;
        if (mode == 5 || mode == 9) {
            CHECK(api->KernelContext_GetOutput(context, input_count == 2 ? 0 : 1, dims, rank, &output));
            CHECK(api->GetTensorMutableData(output, &value));
            *(float *)value = *(const float *)seed;
        }
        ++resident_calls;
        if (mode == 9 && input_count == 2) {
            const void *token;
            CHECK(api->KernelContext_GetInput(context, 0, &input));
            CHECK(api->GetTensorData(input, &token));
            int64_t id = *(const int64_t *)token;
            if (id == 14)
                ((struct ResidentStream *)stream)->pending = NULL;
            if (id == 13 || id == 14)
                return api->CreateStatus(ORT_INVALID_ARGUMENT, "fixture failed after writing disposable state");
        }
        return NULL;
    }
    if (mode == 3) {
        size_t count;
        const OrtValue *a, *b;
        OrtValue *out;
        const void *x, *y;
        void *z;
        int64_t shape[] = {1};
        if (copies % 3 != 2)
            return api->CreateStatus(ORT_FAIL, "expected only explicit inputs to upload");
        CHECK(api->KernelContext_GetInputCount(context, &count));
        if (count != 2)
            return api->CreateStatus(ORT_FAIL, "initializer leaked into runtime inputs");
        CHECK(api->KernelContext_GetInput(context, 0, &a));
        CHECK(api->KernelContext_GetInput(context, 1, &b));
        CHECK(api->GetTensorData(a, &x));
        CHECK(api->GetTensorData(b, &y));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &out));
        CHECK(api->GetTensorMutableData(out, &z));
        *(float *)z = *(const float *)x + compiled_weight - *(const float *)y;
        return NULL;
    }
    if (mode == 6 || mode == 22) {
        size_t count;
        const OrtValue *input;
        OrtValue *output;
        const void *src;
        void *dst;
        CHECK(api->KernelContext_GetInputCount(context, &count));
        if (count != 1)
            return api->CreateStatus(ORT_FAIL, "staged initializer leaked into runtime inputs");
        CHECK(api->KernelContext_GetInput(context, 0, &input));
        size_t bytes;
        CHECK(api->GetTensorSizeInBytes(input, &bytes));
        if ((mode == 6 && bytes != 2 * sizeof(float)) ||
            (mode == 22 && bytes != sizeof(float) && bytes != 3 * sizeof(float)))
            return api->CreateStatus(ORT_FAIL, "unexpected staged input extent");
        const int64_t shape[] = {(int64_t)(bytes / sizeof(float))};
        CHECK(api->GetTensorData(input, &src));
        CHECK(api->KernelContext_GetOutput(context, 0, shape, 1, &output));
        CHECK(api->GetTensorMutableData(output, &dst));
        for (size_t i = 0; i < (size_t)shape[0]; ++i)
            ((float *)dst)[i] = mode == 22 ? -((const float *)src)[i] :
                                             ((const float *)src)[i] + compiled_weight;
        if (mode == 22) {
            // Leave the first element unfinished until the issuing stream
            // flushes. Readback must observe the completed vector.
            void *stream;
            CHECK(api->KernelContext_GetGPUComputeStream(context, &stream));
            if (!stream)
                return api->CreateStatus(ORT_FAIL, "staged pair requires a stream");
            *(float *)dst = *(const float *)src;
            ((struct ResidentStream *)stream)->pending = dst;
        }
        ++staged_compute_calls;
        return NULL;
    }
    return api->CreateStatus(ORT_FAIL, "compile-only fixture");
}

static void release_state(OrtNodeComputeInfo *info, void *state) {}

static OrtNodeComputeInfo info = {
    .ort_version_supported = ORT_API_VERSION,
    .CreateState = create_state,
    .Compute = compute,
    .ReleaseState = release_state,
};

uint8_t nxrt_query_retained_device_v3(const OrtNodeComputeInfo *actual,
                                     const NxrtDeviceReplayStatePair *pairs,
                                     size_t pair_count, NxrtDeviceReplayScratchSpec *scratch,
                                     size_t *count, NxrtDeviceReplayIndexSeal *seal) {
    if (mode != 11 || actual != &info || pair_count != 1 || pairs[0].past != 1 ||
        pairs[0].present != 1 || !*count)
        return 0;
    scratch[0] = (NxrtDeviceReplayScratchSpec){0, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 0};
    *count = 1;
    *seal = (NxrtDeviceReplayIndexSeal){0};
    return 1;
}

static const char *pair_compatibility(OrtEp *ep, const OrtGraph *graph) {
    return pair_revision_two ? " gpu:7 rev2 " : " gpu:7 ";
}

static OrtStatus *emit_pair_context(OrtNode **out) {
    const char *inputs[] = {"x", "v"};
    const char *outputs[] = {"v1", "x1"};
    OrtOpAttr *attrs[3] = {NULL, NULL, NULL};
    int64_t embed = 1;
    OrtStatus *status = api->CreateOpAttr("embed_mode", &embed, 1, ORT_OP_ATTR_INT, &attrs[0]);
    if (!status)
        status = api->CreateOpAttr("source", "fixture", 7, ORT_OP_ATTR_STRING, &attrs[1]);
    if (!status)
        status = api->CreateOpAttr("ep_cache_context", "pair", 4, ORT_OP_ATTR_STRING, &attrs[2]);
    if (!status)
        return api->GetModelEditorApi()->CreateNode("EPContext", "com.microsoft", "pair",
                                                     inputs, 2, outputs, 2, attrs, 3, out);
    for (size_t i = 0; i < 3; ++i)
        if (attrs[i]) api->ReleaseOpAttr(attrs[i]);
    return status;
}

static OrtStatus *compile(OrtEp *ep, const OrtGraph **graphs, const OrtNode **fused,
                          size_t count, OrtNodeComputeInfo **infos, OrtNode **contexts) {
    ++compile_calls;
    if (mode == 22) {
        if (count != 2)
            return api->CreateStatus(ORT_FAIL, "expected two independent staged claims");
        for (size_t i = 0; i < count; ++i) {
            size_t nodes;
            CHECK(api->Graph_GetNumNodes(graphs[i], &nodes));
            if (nodes != 1)
                return api->CreateStatus(ORT_FAIL, "expected one Neg per staged claim");
            infos[i] = &info;
        }
        return NULL;
    }
    if (mode == 20) {
        ++deferred_compiles;
        if (fail_deferred_compile)
            return api->CreateStatus(ORT_FAIL, "injected Deferred Compile failure");
    }
    if (mode == 12)
        return api->CreateStatus(ORT_FAIL, "claim-only fixture must not run Compile during discovery");
    if (mode == 16)
        return api->CreateStatus(ORT_FAIL, "fixture without a release callback must not reach Compile");
    size_t nodes;
    if (count != 1)
        return api->CreateStatus(ORT_FAIL, "fixture expected one compiled region");
    OrtStatus *status = api->Graph_GetNumNodes(graphs[0], &nodes);
    if (status)
        return status;
    bool retained_pair = mode == 20 && offer_retained_neg_identity && nodes == 2;
    bool single = mode == 6 || mode == 17 || mode == 19 || mode == 20;
    if (!retained_pair && nodes != (single ? 1 : whole_node_count()))
        return api->CreateStatus(ORT_FAIL, "fixture compiled region had the wrong node count");
    if (mode == 13)
        CHECK(check_model_path(graphs[0], 0));
    if (mode == 14 || mode == 15) {
        const char *name = NULL;
        CHECK(api->Node_GetName(fused[0], &name));
        if (!name || !*name || strlen(name) >= sizeof(first_fused_name) || batch_compiles >= 2)
            return api->CreateStatus(ORT_FAIL, "unexpected fused name or batch width");
        if (!batch_compiles)
            memcpy(first_fused_name, name, strlen(name) + 1);
        else if (!strcmp(first_fused_name, name))
            return api->CreateStatus(ORT_FAIL, "fused names collided across Compile calls");
        OrtNodeComputeInfo *staged = malloc(sizeof(info));
        if (!staged)
            return api->CreateStatus(ORT_FAIL, "fixture could not allocate a staged ComputeInfo");
        *staged = info;
        infos[0] = staged;
        staged_infos[batch_compiles++] = staged;
        ++live_batch_infos;
        if (mode == 14 && batch_compiles == 2)
            return api->CreateStatus(ORT_FAIL, "injected second region Compile failure");
        return NULL;
    }
    if (mode == 3 || mode == 6) {
        size_t n;
        const OrtValueInfo *inputs[2], *output;
        const char *first, *second;
        CHECK(api->Graph_GetNumInputs(graphs[0], &n));
        if (n != (mode == 6 ? 1 : 2))
            return api->CreateStatus(ORT_FAIL, "unexpected explicit graph input count");
        CHECK(api->Graph_GetInputs(graphs[0], inputs, n));
        CHECK(api->GetValueInfoName(inputs[0], &first));
        if (mode == 3)
            CHECK(api->GetValueInfoName(inputs[1], &second));
        if (strcmp(first, "x") || (mode == 3 && strcmp(second, "y")))
            return api->CreateStatus(ORT_FAIL, "explicit input order changed");
        CHECK(api->Graph_GetNumOutputs(graphs[0], &n));
        if (n != 1)
            return api->CreateStatus(ORT_FAIL, "expected one explicit output");
        CHECK(api->Graph_GetOutputs(graphs[0], &output, 1));
        CHECK(api->GetValueInfoName(output, &first));
        if (mode == 3 && strcmp(first, "out"))
            return api->CreateStatus(ORT_FAIL, "explicit output changed");
    }
    if (mode == 20) {
        const OrtNode *region_nodes[2];
        const char *op;
        CHECK(api->Graph_GetNodes(graphs[0], region_nodes, nodes));
        CHECK(api->Node_GetOperatorType(region_nodes[0], &op));
        if (retained_pair) {
            const char *tail;
            CHECK(api->Node_GetOperatorType(region_nodes[1], &tail));
            if (strcmp(op, "Neg") || strcmp(tail, "Identity"))
                return api->CreateStatus(ORT_FAIL, "expected Neg followed by Identity");
        }
        packed_projection = !strcmp(op, "MulMat");
    }
    if (mode == 3 || mode == 6 || mode == 7 || packed_projection) {
        size_t n;
        const OrtValueInfo *initializer;
        const OrtValue *value;
        const void *data;
        CHECK(api->Graph_GetNumInitializers(graphs[0], &n));
        if (n != 1)
            return api->CreateStatus(ORT_FAIL, "expected one compile-time initializer");
        CHECK(api->Graph_GetInitializers(graphs[0], &initializer, 1));
        CHECK(api->ValueInfo_GetInitializerValue(initializer, &value));
        CHECK(api->GetTensorData(value, &data));
        if (packed_projection) {
            size_t bytes;
            CHECK(api->GetTensorSizeInBytes(value, &bytes));
            if (bytes != 34 || memcmp(data, "\x00\x3c", 2))
                return api->CreateStatus(ORT_FAIL, "expected one unit-scale Q8_0 block");
            memcpy(packed_codes, (const uint8_t *)data + 2, sizeof(packed_codes));
        } else {
            memcpy(&compiled_weight, data, sizeof(compiled_weight));
        }
    }
    if (mode == 3 || mode == 4 || mode == 5 || mode == 7 || mode == 8 || mode == 10) {
        copies = 0;
        resident_calls = 0;
        resident_uploads = 0;
        resident_readbacks = 0;
    }
    infos[0] = &info;
    return emit_pair ? emit_pair_context(&contexts[0]) : NULL;
}

static void release_infos(OrtEp *ep, OrtNodeComputeInfo **infos, size_t count) {
    if (mode == 14 || mode == 15) {
        if (count != 1 || batch_releases >= batch_compiles ||
            infos[0] != staged_infos[batch_compiles - batch_releases - 1])
            ++invalid_batch_release;
        for (size_t i = 0; i < count; ++i) {
            free(infos[i]);
            --live_batch_infos;
            ++batch_releases;
        }
    }
}

struct FixedPorts { size_t key_update, value_update, query, positions, output; };
uint8_t nxrt_query_retained_fixed_pair_device_v1(const OrtNodeComputeInfo *actual,
    const NxrtDeviceReplayStatePair *pairs, size_t count, struct FixedPorts *ports) {
    if (mode != 19 || actual != &info || count != 2 ||
        pairs[0].past != 0 || pairs[0].present != 0 ||
        pairs[1].past != 1 || pairs[1].present != 1) return 0;
    *ports = (struct FixedPorts){2, 3, 4, 5, 2};
    return 1;
}
uint8_t nxrt_query_device_append_v1(const OrtNodeComputeInfo *actual,
    const NxrtDeviceReplayStatePair *pairs, size_t count, size_t positions, uint32_t axis) {
    struct FixedPorts ports;
    return positions == 5 && axis == 2 &&
        nxrt_query_retained_fixed_pair_device_v1(actual, pairs, count, &ports);
}

static int32_t semantic(const OrtNodeComputeInfo *actual, uint32_t *kind, char *error, size_t len) {
    if (actual != &info && !((mode == 14 || mode == 15) &&
        (actual == staged_infos[0] || actual == staged_infos[1])))
        return 1;
    *kind = 1;
    return 0;
}

struct SemanticApi {
    uint32_t size, version;
    int32_t (*query)(const OrtNodeComputeInfo *, uint32_t *, char *, size_t);
};

int32_t nxrt_get_semantic_state_api(uint32_t version, const struct SemanticApi **out,
                                    char *error, size_t len) {
    static const struct SemanticApi table = {sizeof(table), 1, semantic};
    if (version != 1)
        return 1;
    *out = &table;
    return 0;
}

static bool explicit_context, whole_pair_approved;
static size_t context_creations;
static OrtStatus *validate_context(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                                   size_t count, const char *info, OrtCompiledModelCompatibility *result) {
    whole_pair_approved = false;
    if (context_creations || count != 1 || devices[0] != advertised ||
        api->HardwareDevice_Type(devices[0]) != OrtHardwareDeviceType_GPU ||
        api->HardwareDevice_VendorId(devices[0]) != 42 ||
        api->HardwareDevice_DeviceId(devices[0]) != 7)
        return api->CreateStatus(ORT_FAIL, "validate before CreateEp with the registered GPU");
    if (!strcmp(info, "callback-error"))
        return api->CreateStatus(ORT_FAIL, "injected validation failure");
    if (!strcmp(info, "future-result"))
        *result = (OrtCompiledModelCompatibility)99;
    else if (!strcmp(info, "prefer"))
        *result = OrtCompiledModelCompatibility_EP_SUPPORTED_PREFER_RECOMPILATION;
    else if (!strcmp(info, "defer"))
        *result = OrtCompiledModelCompatibility_EP_NOT_APPLICABLE;
    else
        *result = !strcmp(info, pair_compatibility(NULL, NULL))
            ? OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL
            : OrtCompiledModelCompatibility_EP_UNSUPPORTED;
    whole_pair_approved = restore_whole_pair && *result == OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL;
    return NULL;
}

static OrtStatus *discover(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                           size_t count, OrtEpDevice **out, size_t capacity, size_t *written) {
    if (!capacity || (count && ((mode != 20 && !explicit_context) || count != 1)))
        return api->CreateStatus(ORT_FAIL, "fixture expected room to enumerate a device");
    const OrtEpApi *ep_api = api->GetEpApi();
    OrtStatus *status;
    OrtHardwareDevice *owned = NULL;
    if (count) {
        if (api->HardwareDevice_Type(devices[0]) != OrtHardwareDeviceType_GPU ||
            api->HardwareDevice_VendorId(devices[0]) != 42 ||
            api->HardwareDevice_DeviceId(devices[0]) != 7)
            return api->CreateStatus(ORT_FAIL, "fixture expects an explicit GPU candidate for vendor 42 at ordinal 7");
        advertised = devices[0];
    } else {
        status = ep_api->CreateHardwareDevice(
            OrtHardwareDeviceType_GPU, 42, 7, "Fixture", NULL, &owned);
        if (status)
            return status;
        advertised = owned;
    }
    status = ep_api->CreateEpDevice(factory, advertised, NULL, NULL, out);
    if (owned)
        ep_api->ReleaseHardwareDevice(owned);
    if (!status && mode) {
        OrtMemoryInfo *memory = NULL;
        status = api->CreateMemoryInfo_V2("Fixture", OrtMemoryInfoDeviceType_GPU, 42, 7,
                                         OrtDeviceMemoryType_DEFAULT, 4, OrtDeviceAllocator, &memory);
        if (!status) {
            status = ep_api->EpDevice_AddAllocatorInfo(*out, memory);
            api->ReleaseMemoryInfo(memory);
        }
    }
    *written = status ? 0 : 1;
    return status;
}

static OrtStatus *unexpected_default_memory_device(const OrtEp *ep, const OrtMemoryDevice **device) {
    return api->CreateStatus(ORT_FAIL, "fixture without a release callback must not reach GetDefaultMemoryDevice");
}

static OrtStatus *create_ep(OrtEpFactory *factory, const OrtHardwareDevice *const *devices,
                            const OrtKeyValuePairs *const *metadata, size_t count,
                            const OrtSessionOptions *options, const OrtLogger *logger, OrtEp **ep) {
    if (restore_whole_pair && !whole_pair_approved)
        return api->CreateStatus(ORT_FAIL, "validate the captured plugin claim before CreateEp");
    if (factory->ValidateCompiledModelCompatibilityInfo) ++context_creations;
    int staged = 0;
    CHECK(api->HasSessionConfigEntry(options, "nxrt.internal.staged_device_partitions", &staged));
    if (offer_reordered_owned_remainder || offer_retained_neg_identity)
        CHECK(api->HasSessionConfigEntry(options, "nxrt.internal.device_region_proposals_only", &device_proposals));
    if (staged != (mode == 6 || mode == 22))
        return api->CreateStatus(ORT_FAIL, "staged profile marker disagreed with the fixture mode");
    if (mode != 17 && count == 1 && api->HardwareDevice_Type(devices[0]) == OrtHardwareDeviceType_CPU)
        return api->CreateStatus(ORT_FAIL, "fixture reached Host CreateEp");
    if (count == 1 && ((mode == 17 && api->HardwareDevice_Type(devices[0]) == OrtHardwareDeviceType_CPU) ||
                       (devices[0] == advertised && api->HardwareDevice_DeviceId(devices[0]) == 7))) {
        if (mode) {
            static OrtEp compiled = {
                .ort_version_supported = ORT_API_VERSION,
                .GetCapability = capability,
                .Compile = compile,
                .ReleaseNodeComputeInfos = release_infos,
            };
            compiled.GetCompiledModelCompatibilityInfo = emit_pair ? pair_compatibility : NULL;
            compiled.ReleaseNodeComputeInfos = mode == 16 ? NULL : release_infos;
            compiled.GetDefaultMemoryDevice = mode == 16 ? unexpected_default_memory_device : NULL;
            *ep = &compiled;
            return NULL;
        }
        return api->CreateStatus(ORT_FAIL, "fixture reached Device CreateEp with its exact hardware");
    }
    return api->CreateStatus(ORT_FAIL, "fixture received unexpected hardware");
}

static void release_ep(OrtEpFactory *factory, OrtEp *ep) {}

// Test-only mirror of the Native governed callback table.
struct Governance {
    uint32_t ordinal;
    const void *context;
    void (*retain)(const void *);
    void (*release)(const void *);
    uint32_t (*reserve)(const void *, uint64_t, uint32_t, uint8_t, void **);
    uint32_t (*resize)(void *, uint64_t, uint8_t);
    void (*drop_lease)(void *);
    uint64_t (*stat)(const void *, uint8_t);
};
static const OrtEpFactory *standard_factory;
struct GovernedFactory { OrtEpFactory api; struct Governance governor; };
struct Allocator {
    OrtAllocator api;
    const OrtMemoryInfo *memory;
    const struct Governance *governor;
};
static void *alloc(OrtAllocator *allocator, size_t size) {
    const struct Governance *g = ((struct Allocator *)allocator)->governor;
    if (g) {
        if (size > SIZE_MAX - sizeof(void *)) return NULL;
        void **block = malloc(size + sizeof(void *));
        if (!block || g->reserve(g->context, size, 3, 0, block)) {
            free(block);
            return NULL;
        }
        ++append_allocations;
        return block + 1;
    }
    if (refuse_second_growth_allocation && growth_live_allocations == 1) {
        refuse_second_growth_allocation = false;
        return NULL;
    }
    void *data = malloc(size);
    if (data && mode == 18) ++feedback_allocations;
    if (data && mode == 21) ++growth_live_allocations;
    if (data && mode == 11) ++retained_allocations;
    return data;
}
static void dealloc(OrtAllocator *allocator, void *data) {
    const struct Governance *g = ((struct Allocator *)allocator)->governor;
    if (data && g) {
        void **block = (void **)data - 1;
        g->drop_lease(*block);
        free(block);
        return;
    }
    if (data && mode == 11) --retained_allocations;
    if (data && mode == 21) --growth_live_allocations;
    free(data);
}
static const OrtMemoryInfo *memory(const OrtAllocator *allocator) {
    return ((const struct Allocator *)allocator)->memory;
}
static OrtStatus *create_allocator(OrtEpFactory *factory, const OrtMemoryInfo *info,
                                   const OrtKeyValuePairs *options, OrtAllocator **out) {
    struct Allocator *allocator = malloc(sizeof(*allocator));
    if (!allocator)
        return api->CreateStatus(ORT_FAIL, "fixture allocator allocation failed");
    *allocator = (struct Allocator){{.version = ORT_API_VERSION, .Alloc = alloc,
                                     .Free = dealloc, .Info = memory}, info};
    if (factory != standard_factory && (mode == 19 || mode == 20)) allocator->governor = &((struct GovernedFactory *)factory)->governor;
    *out = &allocator->api;
    return NULL;
}
static void release_allocator(OrtEpFactory *factory, OrtAllocator *allocator) { free(allocator); }

static bool can_copy(const OrtDataTransferImpl *transfer, const OrtMemoryDevice *src,
                     const OrtMemoryDevice *dst) { return !pair_no_local || src != dst; }
static OrtStatus *copy(OrtDataTransferImpl *transfer, const OrtValue **src, OrtValue **dst,
                       OrtSyncStream **streams, size_t count) {
    if (count != 1 || (mode == 4 ? !streams || !*streams || copies : mode != 5 && mode != 6 && mode != 7 && mode != 8 && mode != 9 && mode != 10 && mode != 11 && mode != 19 && mode != 20 && mode != 22 && streams != NULL))
        return api->CreateStatus(ORT_FAIL, "expected one synchronous boundary copy");
    if (mode == 5 || mode == 7 || mode == 8 || mode == 9 || mode == 10) {
        if (streams && *streams)
            ++resident_uploads;
        else
            ++resident_readbacks;
    }
    const void *from;
    void *to;
    CHECK(api->GetTensorData(src[0], &from));
    CHECK(api->GetTensorMutableData(dst[0], &to));
    size_t bytes = sizeof(float) * (mode == 1 ? 2 : 1);
    if (mode == 5 || mode == 6 || mode == 7 || mode == 8 || mode == 9 || mode == 10 || mode == 11 || mode == 19 || mode == 20 || mode == 21 || mode == 22)
        CHECK(api->GetTensorSizeInBytes(src[0], &bytes));
    if (mode == 19 || mode == 20) {
        // Synchronous uploads and downloads can both omit the stream.
        const OrtMemoryInfo *memory;
        OrtMemoryInfoDeviceType source;
        CHECK(api->GetTensorMemoryInfo(src[0], &memory));
        api->MemoryInfoGetDeviceType(memory, &source);
        if (source == OrtMemoryInfoDeviceType_CPU) append_upload_bytes += bytes;
        else {
            append_download_bytes += bytes;
            last_downloads[1] = last_downloads[0];
            last_downloads[0] = (uintptr_t)to;
        }
    }
    if (mode == 21) {
        size_t destination;
        CHECK(api->GetTensorSizeInBytes(dst[0], &destination));
        if (destination != bytes)
            return api->CreateStatus(ORT_FAIL, "growth copy must expose matching payload lengths");
        growth_bytes += bytes;
        growth_from = (uintptr_t)from;
        growth_to = (uintptr_t)to;
    }
    if (mode == 18) {
        const OrtMemoryInfo *memory;
        OrtMemoryInfoDeviceType source, destination;
        CHECK(api->GetTensorMemoryInfo(src[0], &memory));
        api->MemoryInfoGetDeviceType(memory, &source);
        CHECK(api->GetTensorMemoryInfo(dst[0], &memory));
        api->MemoryInfoGetDeviceType(memory, &destination);
        if (source != OrtMemoryInfoDeviceType_CPU && destination != OrtMemoryInfoDeviceType_CPU)
            ++feedback_local_copies;
        feedback_from = (uintptr_t)from;
        feedback_to = (uintptr_t)to;
    }
    memcpy(to, from, bytes);
    ++copies;
    if (copies == fail_copy_at)
        return api->CreateStatus(ORT_FAIL, "fixture lost completion on the second slot");
    return NULL;
}
static void release_transfer(OrtDataTransferImpl *transfer) {}
static OrtStatus *create_transfer(OrtEpFactory *factory, OrtDataTransferImpl **out) {
    static OrtDataTransferImpl transfer = {
        .ort_version_supported = ORT_API_VERSION, .CanCopy = can_copy,
        .CopyTensors = copy, .Release = release_transfer,
    };
    *out = &transfer;
    return NULL;
}

OrtStatus *nxrt_ep_validate_external_device_range_v1(
    OrtSyncStreamImpl *stream, uintptr_t address, size_t bytes) {
    const size_t elements = mode == 20 ? 1 : 2;
    if (!stream || stream->GetHandle != stream_handle || !address || bytes != elements * sizeof(float))
        return api->CreateStatus(ORT_FAIL, "fixture received the wrong stream or external range");
    return NULL;
}

static OrtCustomOpDomain *custom_domain;
static const OrtCustomOp custom_op = {.version = ORT_API_VERSION};

OrtStatus *CreateEpFactories(const char *name, const OrtApiBase *base,
                             const OrtLogger *logger, OrtEpFactory **out,
                             size_t capacity, size_t *count) {
    ++factory_calls;
    static OrtEpFactory factory = {
        .ort_version_supported = ORT_API_VERSION,
        .GetSupportedDevices = discover,
        .CreateEp = create_ep,
        .ReleaseEp = release_ep,
        .CreateAllocator = create_allocator,
        .ReleaseAllocator = release_allocator,
        .CreateDataTransfer = create_transfer,
        .IsStreamAware = stream_aware,
        .CreateSyncStreamForDevice = create_stream,
    };
    api = base->GetApi(ORT_API_VERSION);
    if (name && (!strcmp(name, "domain-success") || !strcmp(name, "domain-add-failure"))) {
        *count = 0;
        if (custom_domain)
            return api->CreateStatus(ORT_FAIL, "previous factory did not release its custom domain");
        if (!api->CreateCustomOpDomain || !api->CustomOpDomain_Add || !api->ReleaseCustomOpDomain)
            return api->CreateStatus(ORT_FAIL, "fixture host lacks custom-domain lifecycle");
        OrtCustomOpDomain *domain = NULL;
        CHECK(api->CreateCustomOpDomain("fixture.private", &domain));
        OrtStatus *status = api->CustomOpDomain_Add(
            domain, !strcmp(name, "domain-success") ? &custom_op : NULL);
        if (status || !capacity) {
            api->ReleaseCustomOpDomain(domain);
            return status;
        }
        custom_domain = domain;
    }
    if (name && !strcmp(name, "batch-check") &&
        (batch_compiles != 2 || batch_releases != 2 || live_batch_infos || invalid_batch_release))
        return api->CreateStatus(ORT_FAIL, "each staged Compile batch must be released separately after failure");
    // The source first uploads two seeds. The target starts with no copies.
    fail_copy_at = name && !strcmp(name, "feedback-copy-failure") ? 2 :
                   name && !strcmp(name, "feedback-read-failure") ? 4 : 0;
    growth_fail_fence_at = name && !strcmp(name, "growth-fence-failure") ? 1 :
                           name && !strcmp(name, "growth-late-failure") ? 2 : 0;
    if (name && !strcmp(name, "growth-first-upload-failure")) fail_copy_at = 1;
    if (name && !strcmp(name, "growth-upload-failure")) fail_copy_at = 2;
    if (name && !strcmp(name, "growth-read-failure")) fail_copy_at = 4;
    refuse_second_growth_allocation = name && !strcmp(name, "growth-allocation-failure");
    growth_bytes = 0;
    pair_no_local = name && !strcmp(name, "feedback-no-local");
    bool rebuild_pair = name && !strcmp(name, "validate-rebuild-pair");
    bool restore_v2 = name && !strcmp(name, "validate-whole-pair-v2");
    pair_revision_two = rebuild_pair || restore_v2;
    restore_whole_pair = restore_v2 || (name && !strcmp(name, "validate-whole-pair"));
    emit_pair = rebuild_pair || (name && !strcmp(name, "emit-pair"));
    pair_feed = fail_copy_at || pair_no_local || (name && !strcmp(name, "feedback-feed"));
    pair_decline = name && !strcmp(name, "feedback-decline");
    mode = name && (!strcmp(name, "whole") || !strcmp(name, "domain-success") || !strcmp(name, "batch-check")) ? 1 :
           name && !strcmp(name, "partial") ? 2 :
           name && !strcmp(name, "initializer") ? 3 :
           name && !strcmp(name, "resident") ? 4 :
           name && !strcmp(name, "resident-mixed") ? 5 :
           name && !strcmp(name, "decoder-disposable") ? 9 :
           name && !strcmp(name, "staged") ? 6 :
           name && !strcmp(name, "explicit-extents") ? 7 :
           name && !strcmp(name, "decoder-growing") ? 8 :
           name && !strcmp(name, "decoder-retained-close") ? 11 :
           name && !strcmp(name, "decoder-hidden") ? 10 :
           name && !strcmp(name, "claim-only") ? 12 :
           name && !strcmp(name, "path-aware") ? 13 :
           name && !strcmp(name, "batch-failure") ? 14 :
           name && !strcmp(name, "batch-success") ? 15 :
           name && !strcmp(name, "missing-release") ? 16 :
           name && (!strcmp(name, "host-add") || !strcmp(name, "host-scoped-add")) ? 17 :
           name && !strncmp(name, "growth-", 7) ? 21 :
           name && !strcmp(name, "staged-pair") ? 22 :
           (emit_pair || pair_feed || pair_decline || (name && !strcmp(name, "feedback-pair"))) ? 18 : 0;
    if (name && !strncmp(name, "validate-", 9)) {
        mode = (restore_whole_pair || rebuild_pair || !strcmp(name, "validate-pair")) ? 18 : 1;
        explicit_context = !strcmp(name, "validate-explicit");
        factory.ort_version_supported = !strcmp(name, "validate-future-abi")
                                          ? ORT_API_VERSION + 1 : ORT_API_VERSION;
        factory.ValidateCompiledModelCompatibilityInfo = validate_context;
    }
    if (mode == 17) require_scope = !strcmp(name, "host-scoped-add");
    if (mode == 14 || mode == 15) {
        batch_compiles = batch_releases = live_batch_infos = invalid_batch_release = 0;
        staged_infos[0] = staged_infos[1] = NULL;
    }
    copies = 0;
    feedback_local_copies = 0;
    standard_factory = &factory;
    *count = capacity ? 1 : 0;
    if (capacity)
        *out = &factory;
    return NULL;
}

OrtStatus *nxrt_ep_create_governed_factory_v1(const struct Governance *g, const char *name,
                                            const OrtApiBase *base, OrtEpFactory **out) {
    OrtEpFactory *standard = NULL;
    size_t count = 0;
    CHECK(CreateEpFactories(name, base, NULL, &standard, 1, &count));
    if (!g || g->ordinal != 7 || !name || (strcmp(name, "fixed-append") && strcmp(name, "ordered")) || count != 1)
        return api->CreateStatus(ORT_FAIL, "expected governed append or ordered fixture");
    struct GovernedFactory *factory = malloc(sizeof(*factory));
    if (!factory) return api->CreateStatus(ORT_FAIL, "fixture factory allocation failed");
    mode = !strcmp(name, "ordered") ? 20 : 19;
    g->retain(g->context);
    *factory = (struct GovernedFactory){*standard, *g};
    *out = &factory->api;
    return NULL;
}

OrtStatus *ReleaseEpFactory(OrtEpFactory *factory) {
    if (factory != standard_factory && (mode == 19 || mode == 20)) {
        struct GovernedFactory *owned = (struct GovernedFactory *)factory;
        owned->governor.release(owned->governor.context);
        free(owned);
    }
    if (custom_domain) {
        api->ReleaseCustomOpDomain(custom_domain);
        custom_domain = NULL;
    }
    return NULL;
}
