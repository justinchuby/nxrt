#ifndef NXRT_HUB_H
#define NXRT_HUB_H
#include "nxrt.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Optional hub feature. All inputs are borrowed through return. Strings are
 * NUL-terminated UTF-8. On success *out is owned by the caller. Release it
 * with nxrt_hub_release_string. On failure *out is NULL and status is owned.
 * The host supplies transport, credentials, explicit limits and an app-private
 * store directory. No function makes a network request. */
NxrtStatus *nxrt_hub_metadata_url(const char *repository, const char *revision, char **out);
/* Resolve an exact path from the bounded Hub API response. The resulting
 * UTF-8 JSON descriptor can be persisted offline. */
NxrtStatus *nxrt_hub_resolve(const char *repository, const char *revision,
                            const char *filename, const uint8_t *listing, size_t length,
                            uint64_t max_bytes, size_t max_files, char **out);
NxrtStatus *nxrt_hub_file_url(const char *descriptor, uint64_t max_bytes, char **out);
/* Digest-derived file name only. Use open for integrity verification. */
NxrtStatus *nxrt_hub_basename(const char *descriptor, uint64_t max_bytes, char **out);
/* Install reads the local transfer file and publishes a verified copy.
 * Open checks an existing installation without accessing the network.
 * Both return a local path and may block on disk I/O. */
NxrtStatus *nxrt_hub_install(const char *descriptor, uint64_t max_bytes,
                            const char *directory, const char *transfer, char **out);
NxrtStatus *nxrt_hub_open(const char *descriptor, uint64_t max_bytes,
                         const char *directory, char **out);
void nxrt_hub_release_string(char *value);

#ifdef __cplusplus
}
#endif
#endif
