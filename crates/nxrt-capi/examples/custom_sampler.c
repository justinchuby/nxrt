/*
 * custom_sampler.c — plug a C-side sampler into nxrt.
 *
 * Build (after `cargo rustc -p nxrt-capi --features workflow --lib --crate-type cdylib --release`):
 *
 *   Linux/macOS:
 *     cc custom_sampler.c -I../include -L../../../target/release \
 *        -lnxrt_capi -o custom_sampler
 *   Windows (MSVC):
 *     cl custom_sampler.c /I..\include ^
 *        ..\..\..\target\release\nxrt_capi.dll.lib
 *
 * Run:
 *   ./custom_sampler /path/to/model_dir "Hello, world"
 */
#include "nxrt_workflow.h"
#include <stdio.h>
#include <stdlib.h>

/* A minimal greedy (argmax) sampler implemented entirely in C. The Rust side
 * already applied temperature/top-k/top-p/penalties to `logits`; we just pick
 * the highest-scoring token. Swap this out for beam bookkeeping, a grammar, a
 * watermarking scheme, an RNG of your choice, etc. */
static uint32_t argmax_sample(void *user_data, const float *logits,
                              size_t logits_len, const uint32_t *generated,
                              size_t generated_len, size_t step) {
  (void)user_data;
  (void)generated;
  (void)generated_len;
  (void)step;
  uint32_t best = 0;
  float best_logit = -1.0f / 0.0f; /* -inf */
  for (size_t i = 0; i < logits_len; ++i) {
    if (logits[i] > best_logit) {
      best_logit = logits[i];
      best = (uint32_t)i;
    }
  }
  return best;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s <model_dir> <prompt>\n", argv[0]);
    return 2;
  }

  NxrtModel *model = NULL;
  NxrtGeneratedText *text = NULL;
  NxrtSampler *sampler = NULL;
  NxrtSamplerVTable table = {NULL, argmax_sample, "c_argmax", NULL};
  NxrtStatus *error = nxrt_open_decoder(argv[1], &model);
  if (!error) error = nxrt_create_sampler(table, &sampler);
  /* Consumes sampler even if the turn fails. */
  if (!error) error = nxrt_generate_decoder(model, argv[2], 8, sampler, &text);
  nxrt_release_workflow_model(model);
  const uint8_t *bytes = NULL;
  size_t length = 0;
  if (!error) error = nxrt_generated_text_bytes(text, &bytes, &length);
  if (error) {
    fprintf(stderr, "generation failed: %s\n", nxrt_get_error_message(error));
    nxrt_release_status(error);
    nxrt_release_generated_text(text);
    return 1;
  }
  fwrite(bytes, 1, length, stdout);
  putchar('\n');
  nxrt_release_generated_text(text);
  return 0;
}
