// Opt into ordered dispatch only for this test image.
#include "plugin_device_profile.c"
#include "../../../nxrt-ep-api/include/nxrt_ep_extensions.h"

static bool allow_record, fail_record_fence;
static bool disable_streams;
static size_t declined_recordings, graph_replays;
static bool independent_enabled = true;
static size_t independent_queries;
void fixture_allow_recording(uint8_t allowed) { allow_record = allowed != 0; }
// Arm the copy following the next upload. The fixture writes the destination
// before reporting ambiguous completion.
void fixture_fail_next_readback(void) { fail_copy_at = copies + 2; }
void fixture_disable_device_streams(void) { disable_streams = true; }
void fixture_recording_stats(size_t *out) {
    out[0] = declined_recordings;
    out[1] = graph_replays;
}
void fixture_disable_independent_compute_infos(void) { independent_enabled = false; }
size_t fixture_independent_compute_info_queries(void) { return independent_queries; }
static uint8_t independent(void) {
    ++independent_queries;
    return independent_enabled ? 1 : 0;
}

static uint8_t ordered(const OrtNodeComputeInfo *actual, uintptr_t stream) {
    return mode == 20 && !dynamic_scratch && !deferred_negates && !deferred_relu && actual == &info && stream;
}

// Only the explicit queues fixture offers the optional cross-stream tail.
// Model completion of a pending increment at the device dependency.
struct QueueSignal {
    OrtSyncNotificationImpl table;
    struct ResidentStream *producer;
    bool active;
};

static uint8_t queue_edge(const OrtNodeComputeInfo *from, uintptr_t src,
                          const OrtNodeComputeInfo *to, uintptr_t dst) {
    return ordered(from, src) && ordered(to, dst) && src != dst &&
           ((struct ResidentStream *)src)->api.CreateNotification;
}

static void release_signal(OrtSyncNotificationImpl *raw) { free(raw); }

static OrtStatus *activate_signal(OrtSyncNotificationImpl *raw) {
    struct QueueSignal *signal = (struct QueueSignal *)raw;
    if (!signal->producer->pending)
        return api->CreateStatus(ORT_FAIL, "signal before producer Compute");
    signal->active = true;
    return NULL;
}

static OrtStatus *wait_signal(OrtSyncNotificationImpl *raw, OrtSyncStream *stream) {
    struct QueueSignal *signal = (struct QueueSignal *)raw;
    struct ResidentStream *src = signal->producer;
    void *dst = api->SyncStream_GetHandle(stream);
    if (!signal->active || !dst || dst == src || !src->pending)
        return api->CreateStatus(ORT_FAIL, "invalid queue dependency");
    *src->pending += 1;
    src->pending = NULL;
    return NULL;
}

static OrtStatus *create_signal(OrtSyncStreamImpl *stream, OrtSyncNotificationImpl **out) {
    struct QueueSignal *signal = calloc(1, sizeof(*signal));
    if (!signal) return api->CreateStatus(ORT_FAIL, "fixture signal allocation failed");
    signal->table = (OrtSyncNotificationImpl){
        .ort_version_supported = ORT_API_VERSION, .Release = release_signal,
        .Activate = activate_signal, .WaitOnDevice = wait_signal,
    };
    signal->producer = (struct ResidentStream *)stream;
    *out = &signal->table;
    return NULL;
}

static size_t queue_flushes;
size_t fixture_queue_flushes(void) { return queue_flushes; }

static OrtStatus *flush_queue(OrtSyncStreamImpl *stream) {
    ++queue_flushes;
    struct ResidentStream *queue = (struct ResidentStream *)stream;
    // A wait can already have consumed this queue's pending increment.
    if (!queue->pending) return NULL;
    CHECK(stream_flush(stream));
    queue->pending = NULL;
    return NULL;
}

static OrtStatus *create_queue(OrtEpFactory *factory, const OrtMemoryDevice *device,
                               const OrtKeyValuePairs *options, OrtSyncStreamImpl **out) {
    CHECK(create_stream(factory, device, options, out));
    (*out)->CreateNotification = create_signal;
    (*out)->Flush = flush_queue;
    return NULL;
}

static OrtStatus *record_deferred(OrtEpFactory *factory, uintptr_t handle,
                                  const OrtNodeComputeInfo *const *infos, size_t count,
                                  void *context, NxrtRecordBoundDeviceCallsV1 record, void **out) {
    *out = NULL;
    if (!count || count == SIZE_MAX) return NULL;
    for (size_t i = 0; i < count; ++i)
        if (!ordered(infos[i], handle)) return NULL;
    if (!allow_record) {
        ++declined_recordings;
        return NULL;
    }
    struct ResidentStream *stream = (struct ResidentStream *)handle;
    struct DeferredCall *call = calloc(count + 1, sizeof(*call));
    if (!call) return api->CreateStatus(ORT_FAIL, "fixture record allocation failed");
    stream->deferred = call;
    stream->deferred_remaining = count;
    uint8_t ok = record(context);
    stream->deferred = NULL;
    if (!ok || stream->deferred_remaining) {
        free(call);
        return api->CreateStatus(ORT_FAIL, "expected all recorded Deferred calls");
    }
    stream->recorded = !fail_record_fence;
    if (fail_record_fence) stream->fail_flush = true;
    *out = call;
    return NULL;
}

static OrtStatus *replay_deferred(const void *executable) {
    const struct DeferredCall *call = executable;
    ++graph_replays;
    for (; call->stream; ++call) {
        if (call->stream->pending) *call->stream->pending += 1;
        *call->y = *call->x;
        call->stream->pending = call->y;
        if (*call->x == -2) call->stream->fail_flush = true;
    }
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
    bool queues = name && !strcmp(name, "queues");
    bool synchronous_scratch = name && !strcmp(name, "synchronous-scratch");
    dynamic_scratch = synchronous_scratch || (name && !strcmp(name, "dynamic"));
    bool priced_negating = name && !strcmp(name, "priced-negating");
    deferred_negates = priced_negating || (name && !strcmp(name, "negating"));
    bool priced_relu = name && !strcmp(name, "priced-relu");
    bool synchronous_relu = name && !strcmp(name, "synchronous-relu");
    deferred_relu = priced_relu || synchronous_relu;
    single_token_attention = name && !strcmp(name, "single-token-attention");
    reports_device_work = priced_negating || priced_relu;
    require_scope = name && !strcmp(name, "scoped");
    fail_record_fence = name && !strcmp(name, "fail-record-fence");
    allow_record = require_scope || fail_record_fence || (name && !strcmp(name, "record"));
    fail_deferred_compile = name && !strcmp(name, "fail-compile");
    synchronous_deferred = synchronous_relu || synchronous_scratch ||
        (name && (!strcmp(name, "synchronous") || !strcmp(name, "synchronous-failure")));
    bool stream_change = name && !strcmp(name, "stream-change");
    CHECK(nxrt_ep_create_governed_factory_v1(
        memory, queues || dynamic_scratch || deferred_negates || deferred_relu || single_token_attention || allow_record || fail_deferred_compile || synchronous_deferred || stream_change
            ? "ordered" : name, base, out));
    if (disable_streams || (stream_change && factory_calls == 2)) (*out)->IsStreamAware = NULL;
    if (queues) (*out)->CreateSyncStreamForDevice = create_queue;
    if (synchronous_deferred) {
        (*out)->IsStreamAware = NULL;
        // Fail after one successful run, on the second download into reused ports.
        if (!strcmp(name, "synchronous-failure")) fail_copy_at = 6;
    }
    return NULL;
}

static size_t probes;
static bool no_free_device_memory;
size_t fixture_memory_probes(void) { return probes; }

static int32_t probe(uint32_t ordinal, NxrtDeviceMemoryInfo *out,
                     char *error, size_t capacity) {
    ++probes;
    if (ordinal != 7) return -1;
    *out = (NxrtDeviceMemoryInfo){no_free_device_memory ? 0 : 64 << 20, 128 << 20};
    return 0;
}

static OrtStatus *configured(const void *memory, const char *name,
                             const OrtApiBase *base, const char *const *keys,
                             const char *const *values, size_t count, OrtEpFactory **out) {
    if (memory) return governed(memory, name, base, out);
    size_t factories = 0;
    CHECK(CreateEpFactories(name, base, NULL, out, 1, &factories));
    mode = 20;
    deferred_negates = false;
    single_token_attention = false;
    no_free_device_memory = name && !strcmp(name, "no-free-memory");
    fail_deferred_compile = name && !strcmp(name, "fail-compile");
    duplicate_deferred_claim = name && !strcmp(name, "duplicate-claim");
    return NULL;
}

static size_t retain_fixture_calls;
size_t fixture_retained_function_checks(void) { return retain_fixture_calls; }

// Deliberately permissive. The runtime must still verify the actual body.
static uint8_t retain_fixture(const uint8_t *data, size_t bytes, uint64_t opset) {
    ++retain_fixture_calls;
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
                        NXRT_EP_EXT_CAP_BOUND_DEVICE_GRAPH_V1 |
                        NXRT_EP_EXT_CAP_DEVICE_QUEUE_EDGE_V1;
    out->device_queue_edge = queue_edge;
    out->query_bound_device_graph_api = deferred_api;
    out->independent_compute_infos = independent;
    out->ordered_device_compute = ordered;
    out->create_governed_factory = governed;
    return 0;
}
