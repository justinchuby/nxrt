/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef NXRT_HUB_H
#define NXRT_HUB_H

#include "nxrt.h"

/* Requires the hub feature. Inputs are borrowed through return.
 * Release each successful string result with nxrt_hub_release_string.
 * The host supplies transport, explicit limits and an app-private store.
 * No function here makes a network request. */

#ifdef __cplusplus
extern "C" {
#endif

/*
 Construct a metadata URL without credentials.

 # Safety
 Inputs must be live C strings. The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_metadata_url(const char *repository, const char *revision, char **out);

/*
 Resolve a bounded repository listing into an immutable descriptor.

 # Safety
 Inputs must be live C strings and a readable byte buffer of length `length`.
 The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_resolve(const char *repository,
                                    const char *revision,
                                    const char *filename,
                                    const uint8_t *listing,
                                    size_t length,
                                    uint64_t max_bytes,
                                    size_t max_files,
                                    char **out);

/*
 Inspect the disk budget for a fresh same-volume transfer and verified copy.
 Pass a null available_bytes for an unknown budget. Returns UTF-8 JSON.

 # Safety
 Supply a live descriptor string, an optional readable u64 and a disjoint output slot.
 */
struct NxrtStatus *nxrt_hub_inspect_install(const char *descriptor,
                                            uint64_t max_bytes,
                                            const uint64_t *available_bytes,
                                            char **out);

/*
 Construct a download URL from a restored descriptor.

 # Safety
 The descriptor must be a live C string and out a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_file_url(const char *descriptor, uint64_t max_bytes, char **out);

/*
 Return the store basename for existence checks and removal. This does no I/O.

 # Safety
 The descriptor must be a live C string and out a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_basename(const char *descriptor, uint64_t max_bytes, char **out);

/*
 Verify and publish a staged file.

 # Safety
 Inputs must be live C strings. The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_install(const char *descriptor,
                                    uint64_t max_bytes,
                                    const char *directory,
                                    const char *transfer,
                                    char **out);

/*
 Revalidate a local artifact without any network request.

 # Safety
 Inputs must be live C strings. The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_open(const char *descriptor,
                                 uint64_t max_bytes,
                                 const char *directory,
                                 char **out);

/*
 Free an owned Hub result string.

 # Safety
 The pointer must be null or an unmodified string returned by this API, released exactly once.
 */
void nxrt_hub_release_string(char *value);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_HUB_H */
