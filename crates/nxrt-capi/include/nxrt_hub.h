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
 Exclusive, serialized download. Release after success, cancellation or failure.
 */
typedef struct NxrtHubTransfer NxrtHubTransfer;

/*
 Parse a public file page or download link into repository, revision and filename JSON.
 No network access. Resolve the selection before installation.

 # Safety
 Input must be a live UTF-8 C string. Output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_parse_link(const char *link, char **out);

/*
 Build the public model search URL. Does not perform I/O.

 # Safety
 Query must be a live UTF-8 C string. Output must be a disjoint writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_search_url(const char *query, char **out);

/*
 Parse up to 256 KiB of public search results into pinned model summaries as JSON.

 # Safety
 Data must be readable for length bytes. Output must be a disjoint writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_search_results(const uint8_t *data, size_t length, char **out);

/*
 Validate up to 8 MiB of metadata and list the commit and sized files as JSON.
 A missing digest means the file cannot be automatically installed.

 # Safety
 Strings and listing of length bytes must be readable through return.
 Output must be a disjoint writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_browse(const char *repository,
                                   const char *revision,
                                   const uint8_t *listing,
                                   size_t length,
                                   size_t max_files,
                                   char **out);

/*
 Construct a metadata URL without credentials.

 # Safety
 Inputs must be live C strings. The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_metadata_url(const char *repository, const char *revision, char **out);

/*
 Resolve an exact path to JSON with a descriptor string and publisher notice.
 Use only the descriptor string with artifact functions. The notice includes
 cardUrl, licenses and a nullable restricted flag. No payload is transferred.

 # Safety
 Inputs must be live C strings and a readable byte buffer of length `length`.
 The output must be a separate writable pointer slot.
 */
struct NxrtStatus *nxrt_hub_review(const char *repository,
                                   const char *revision,
                                   const char *filename,
                                   const uint8_t *listing,
                                   size_t length,
                                   uint64_t max_bytes,
                                   size_t max_files,
                                   char **out);

/*
 Plan all ONNX external tensor files relative to an already installed graph.
 Pass its pinned listing. The total byte limit includes the graph. Returns
 JSON with entry and files descriptors. Download files only after consent.

 # Safety
 Provide live C strings, a readable listing of length bytes and a disjoint
 writable output. Keep the private directory immutable through return.
 */
struct NxrtStatus *nxrt_hub_plan_external(const char *descriptor,
                                          const char *directory,
                                          const uint8_t *listing,
                                          size_t length,
                                          uint64_t max_bytes,
                                          size_t max_files,
                                          char **out);

/*
 Atomically assemble verified files in a fresh private root (publish=1),
 or verify and reopen an existing assembly offline (publish=0).
 The saved plan must be trusted by the application. Returns the graph path.

 # Safety
 Provide live C strings and a disjoint writable output. Use an exclusive
 private root for publication. Keep files immutable through session use.
 */
struct NxrtStatus *nxrt_hub_group_path(const char *plan,
                                       const char *directory,
                                       uint64_t max_bytes,
                                       size_t max_files,
                                       uint8_t publish,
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
 Lock a partial download in a private cache. Request identity encoding and
 bytes starting at offset. At the pinned length, skip HTTP and finish directly.

 # Safety
 Supply live C strings, a writable handle slot and a disjoint writable offset.
 */
struct NxrtStatus *nxrt_hub_transfer_begin(const char *descriptor,
                                           uint64_t max_bytes,
                                           const char *cache,
                                           struct NxrtHubTransfer **out,
                                           uint64_t *offset);

/*
 Validate the final HTTP status and Content-Range before writing any bytes.
 A complete 200 response restarts the download at zero.

 # Safety
 Provide exclusive access to a live handle and a null or live C string.
 */
struct NxrtStatus *nxrt_hub_transfer_accept(struct NxrtHubTransfer *transfer,
                                            uint32_t status,
                                            const char *content_range);

/*
 Append a nonempty response chunk. The input is borrowed until return.

 # Safety
 Provide exclusive access to a live handle and length readable bytes.
 */
struct NxrtStatus *nxrt_hub_transfer_write(struct NxrtHubTransfer *transfer,
                                           const uint8_t *data,
                                           size_t length);

/*
 Verify and publish the complete download. Release the handle even on error.

 # Safety
 Provide exclusive access to a live handle, a live C string and a disjoint writable slot.
 */
struct NxrtStatus *nxrt_hub_transfer_finish(struct NxrtHubTransfer *transfer,
                                            const char *directory,
                                            char **out);

/*
 Pause an unfinished download or release a finished one.

 # Safety
 Provide null or a live, exclusively owned handle exactly once.
 */
void nxrt_hub_transfer_release(struct NxrtHubTransfer *transfer);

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
