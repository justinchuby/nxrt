// Keep the extension table out of the base fixture. Its external storage
// and decoder tests deliberately exercise legacy symbol discovery.
#include "plugin_device_profile.c"
#include "../../../nxrt-ep-api/include/nxrt_ep_extensions.h"

void fixture_feedback_stats(uintptr_t *stats) {
    stats[0] = copies;
    stats[1] = feedback_allocations;
    stats[2] = feedback_from;
    stats[3] = feedback_to;
    stats[4] = feedback_local_copies;
}

static uint8_t ordered_pair(const OrtNodeComputeInfo *info, uintptr_t stream) {
    return mode == 18 && info && stream;
}

static OrtStatus *record_pair(OrtEpFactory *factory, uintptr_t native_stream,
                              const OrtNodeComputeInfo *const *infos, size_t count,
                              void *context, NxrtRecordBoundDeviceCallsV1 record, void **out) {
    *out = NULL;
    if (pair_decline || count != 1 || !ordered_pair(infos[0], native_stream))
        return NULL;
    struct ResidentStream *stream = (struct ResidentStream *)native_stream;
    struct PairCall *call = calloc(1, sizeof(*call));
    if (!call) return api->CreateStatus(ORT_FAIL, "fixture record allocation failed");
    stream->recording = call;
    uint8_t ok = record(context);
    stream->recording = NULL;
    if (!ok || call->stream != stream) {
        free(call);
        return api->CreateStatus(ORT_FAIL, "fixture record failed");
    }
    stream->recorded = true;
    *out = call;
    return NULL;
}

static OrtStatus *replay_pair(const void *executable) {
    const struct PairCall *call = executable;
    if (!pair_feed && copies != 2)
        return api->CreateStatus(ORT_FAIL, "unexpected mid-cycle transfer");
    submit_pair(call);
    if (pair_feed && *call->v < 0) {
        call->stream->fail_flush = *call->v == -2;
        return api->CreateStatus(ORT_FAIL, "fixture replay error after submit");
    }
    return NULL;
}

static int32_t pair_api(NxrtBoundDeviceGraphApiV1 *out) {
    if (out->struct_size != sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
        return -1;
    out->record = record_pair;
    out->replay = replay_pair;
    out->release = free;
    return 0;
}

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t capacity) {
    if (out->struct_size != sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
        return -1;
    out->capabilities = NXRT_EP_EXT_CAP_ORDERED_DEVICE_COMPUTE_V1 | NXRT_EP_EXT_CAP_BOUND_DEVICE_GRAPH_V1;
    out->ordered_device_compute = ordered_pair;
    out->query_bound_device_graph_api = pair_api;
    return 0;
}
