// Opt into ordered dispatch only for this test image.
#include "plugin_device_profile.c"
#include "../../../nxrt-ep-api/include/nxrt_ep_extensions.h"

static bool allow_record;
static uint8_t independent(void) { return 1; }

static uint8_t ordered(const OrtNodeComputeInfo *actual, uintptr_t stream) {
    return mode == 20 && !dynamic_scratch && actual == &info && stream;
}

static OrtStatus *record_deferred(OrtEpFactory *factory, uintptr_t handle,
                                  const OrtNodeComputeInfo *const *infos, size_t count,
                                  void *context, NxrtRecordBoundDeviceCallsV1 record, void **out) {
    *out = NULL;
    if (!allow_record || count != 1 || !ordered(infos[0], handle))
        return NULL;
    struct ResidentStream *stream = (struct ResidentStream *)handle;
    struct DeferredCall *call = calloc(1, sizeof(*call));
    if (!call) return api->CreateStatus(ORT_FAIL, "fixture record allocation failed");
    stream->deferred = call;
    uint8_t ok = record(context);
    stream->deferred = NULL;
    if (!ok || call->stream != stream) {
        free(call);
        return api->CreateStatus(ORT_FAIL, "expected one recorded Deferred call");
    }
    stream->recorded = true;
    *out = call;
    return NULL;
}

static OrtStatus *replay_deferred(const void *executable) {
    const struct DeferredCall *call = executable;
    *call->y = *call->x;
    call->stream->pending = call->y;
    call->stream->fail_flush = *call->x == -2;
    return NULL;
}

static int32_t deferred_api(NxrtBoundDeviceGraphApiV1 *out) {
    if (out->struct_size != sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
        return -1;
    out->record = record_deferred;
    out->replay = replay_deferred;
    out->release = free;
    return 0;
}

static OrtStatus *governed(const void *memory, const char *name,
                           const OrtApiBase *base, OrtEpFactory **out) {
    dynamic_scratch = name && !strcmp(name, "dynamic");
    require_scope = name && !strcmp(name, "scoped");
    allow_record = require_scope || (name && !strcmp(name, "record"));
    fail_deferred_compile = name && !strcmp(name, "fail-compile");
    synchronous_deferred = name && (!strcmp(name, "synchronous") || !strcmp(name, "synchronous-failure"));
    CHECK(nxrt_ep_create_governed_factory_v1(
        memory, dynamic_scratch || allow_record || fail_deferred_compile || synchronous_deferred
            ? "ordered" : name, base, out));
    if (synchronous_deferred) {
        (*out)->IsStreamAware = NULL;
        // Fail after one successful run, on the second download into reused ports.
        if (!strcmp(name, "synchronous-failure")) fail_copy_at = 6;
    }
    return NULL;
}

static size_t probes;
size_t fixture_memory_probes(void) { return probes; }

static int32_t probe(uint32_t ordinal, NxrtDeviceMemoryInfo *out,
                     char *error, size_t capacity) {
    ++probes;
    if (ordinal != 7) return -1;
    *out = (NxrtDeviceMemoryInfo){64 << 20, 128 << 20};
    return 0;
}

static OrtStatus *configured(const void *memory, const char *name,
                             const OrtApiBase *base, const char *const *keys,
                             const char *const *values, size_t count, OrtEpFactory **out) {
    if (memory) return governed(memory, name, base, out);
    size_t factories = 0;
    CHECK(CreateEpFactories(name, base, NULL, out, 1, &factories));
    mode = 20;
    fail_deferred_compile = name && !strcmp(name, "fail-compile");
    return NULL;
}

// Deliberately permissive. The runtime must still verify the actual body.
static uint8_t retain_fixture(const uint8_t *data, size_t bytes, uint64_t opset) {
    return data && bytes && opset == 1 ? 14 : 0;
}

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t capacity) {
    if (out->struct_size != sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
        return -1;
    // This image uses immutable ComputeInfos across independent compiles.
    out->probe_device_memory = probe;
    out->create_configured_factory = configured;
    out->retain_model_function = retain_fixture;
    out->capabilities = NXRT_EP_EXT_CAP_RETAIN_MODEL_FUNCTION_V1 |
                        NXRT_EP_EXT_CAP_PROBE_DEVICE_MEMORY_V1 |
                        NXRT_EP_EXT_CAP_CREATE_CONFIGURED_FACTORY_V1 |
                        NXRT_EP_EXT_CAP_INDEPENDENT_COMPUTE_INFOS_V1 |
                        NXRT_EP_EXT_CAP_ORDERED_DEVICE_COMPUTE_V1 |
                        NXRT_EP_EXT_CAP_GOVERNED_FACTORY_V1 |
                        NXRT_EP_EXT_CAP_BOUND_DEVICE_GRAPH_V1;
    out->query_bound_device_graph_api = deferred_api;
    out->independent_compute_infos = independent;
    out->ordered_device_compute = ordered;
    out->create_governed_factory = governed;
    return 0;
}
