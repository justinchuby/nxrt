// Opt into ordered dispatch only for this test image.
#include "plugin_device_profile.c"
#include "../../../nxrt-ep-api/include/nxrt_ep_extensions.h"

static uint8_t ordered(const OrtNodeComputeInfo *actual, uintptr_t stream) {
    return mode == 20 && !dynamic_scratch && actual == &info && stream;
}

static OrtStatus *governed(const void *memory, const char *name,
                           const OrtApiBase *base, OrtEpFactory **out) {
    dynamic_scratch = name && !strcmp(name, "dynamic");
    return nxrt_ep_create_governed_factory_v1(memory, dynamic_scratch ? "ordered" : name, base, out);
}

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t capacity) {
    if (out->struct_size != sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
        return -1;
    out->capabilities = NXRT_EP_EXT_CAP_ORDERED_DEVICE_COMPUTE_V1 |
                        NXRT_EP_EXT_CAP_GOVERNED_FACTORY_V1;
    out->ordered_device_compute = ordered;
    out->create_governed_factory = governed;
    return 0;
}
