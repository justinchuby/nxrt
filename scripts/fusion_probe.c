// Standalone discovery fixture. No Rust dependencies or inference entry points.
#include "nxrt_ep_extensions.h"
#include <string.h>

#ifndef WITHOUT_DIAGNOSTICS
static size_t query(uint64_t id, uint8_t *out, size_t capacity) {
  const char data[] = "[[\"external\",\"Example\",\"compiler\",\"external\",\"Example\"]]";
  if (id != 0) return SIZE_MAX;
  if (out && capacity >= sizeof(data) - 1) memcpy(out, data, sizeof(data) - 1);
  return sizeof(data) - 1;
}
#endif

int32_t nxrt_ep_query_extensions_v1(NxrtEpExtensionsV1 *out, char *error, size_t len) {
  (void)error;
  (void)len;
  if (out->struct_size < sizeof(*out) || out->version != NXRT_EP_EXTENSIONS_VERSION)
    return 1;
#ifndef WITHOUT_DIAGNOSTICS
  out->capabilities = NXRT_EP_EXT_CAP_FUSION_DIAGNOSTICS_V1;
  out->fusion_diagnostics = query;
#endif
  return 0;
}
