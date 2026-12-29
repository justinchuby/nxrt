/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef NXRT_TEXT_H
#define NXRT_TEXT_H

#include "nxrt.h"

/* Requires the text feature. The caller supplies tokenizer.json bytes.
 * Release each successful tensor result with nxrt_release_value. */

#ifdef __cplusplus
extern "C" {
#endif

/*
 Opaque local tokenizer. Release once with nxrt_tokenizer_release.
 */
typedef struct NxrtTokenizer NxrtTokenizer;

/*
 Parse a trusted, caller-bounded Hugging Face tokenizer.json in memory.
 The input may be freed after return.

 # Safety
 Supply length readable bytes and a disjoint writable output slot.
 */
struct NxrtStatus *nxrt_tokenizer_create(const uint8_t *json,
                                         size_t length,
                                         struct NxrtTokenizer **out);

/*
 Encode UTF-8 bytes (embedded NUL allowed) to an owned rank-one INT64 tensor.
 Set add_special to 1 to request the configured postprocessor's special tokens.
 Release the result with nxrt_release_value.

 # Safety
 Supply a live tokenizer, length readable bytes and a disjoint writable slot.
 */
struct NxrtStatus *nxrt_tokenizer_encode(const struct NxrtTokenizer *tokenizer,
                                         const uint8_t *text,
                                         size_t length,
                                         uint8_t add_special,
                                         struct NxrtValue **out);

/*
 Decode an ID sequence to an owned rank-one UINT8 tensor of exact UTF-8 bytes.
 Set skip_special to 1 to omit special tokens. Release with nxrt_release_value.

 # Safety
 Supply a live tokenizer, count readable aligned IDs and a disjoint writable slot.
 */
struct NxrtStatus *nxrt_tokenizer_decode(const struct NxrtTokenizer *tokenizer,
                                         const int64_t *ids,
                                         size_t count,
                                         uint8_t skip_special,
                                         struct NxrtValue **out);

/*
 Release a tokenizer or accept null.

 # Safety
 A non-null handle must be live, with no concurrent or subsequent users.
 */
void nxrt_tokenizer_release(struct NxrtTokenizer *tokenizer);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_TEXT_H */
