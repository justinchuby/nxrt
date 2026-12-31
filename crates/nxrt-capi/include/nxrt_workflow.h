/* Generated from nxrt-capi by python3 scripts/generate_capi.py. Do not edit. */
#ifndef NXRT_WORKFLOW_H
#define NXRT_WORKFLOW_H

#include "nxrt.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 One owner-thread handle. Preparation consumes the inspection in place.
 */
typedef struct NxrtModel NxrtModel;

typedef struct NxrtWorkflow NxrtWorkflow;

/*
 Open a CPU workflow directory or package. Null entry selects the root.
 Set capacity to zero for ordinary directory execution. A positive slot
 capacity, an explicit entry or an archive selects the managed loader
 (one slot position by default).
 Only admission and model load limits are taken from options.
 Set feedback to 1 to retain matching application input/output names
 between turns, initialized to zeros with empty symbolic dimensions.
 # Safety
 Borrow UTF-8 strings and optional options through return. Supply a writable
 out slot. Serialize all use and release on the creating thread.
 */
struct NxrtStatus *nxrt_create_workflow(const char *path,
                                        const char *entry,
                                        size_t capacity,
                                        int32_t feedback,
                                        const struct NxrtSessionOptions *options,
                                        struct NxrtWorkflow **out);

/*
 Execute one turn. Release each successful output with nxrt_release_value.
 Reset after an execution failure before reusing a sequence.
 # Safety
 Borrow an exclusive live workflow, counted arrays of UTF-8 names and
 tensor handles, and n_outputs disjoint writable slots through return.
 */
struct NxrtStatus *nxrt_run_workflow(struct NxrtWorkflow *workflow,
                                     const char *const *input_names,
                                     const struct NxrtValue *const *input_values,
                                     size_t n_inputs,
                                     const char *const *output_names,
                                     size_t n_outputs,
                                     struct NxrtValue **out_values);

/*
 Begin a new sequence while retaining compiled graphs.
 # Safety
 Borrow an exclusive live workflow for this call.
 */
struct NxrtStatus *nxrt_reset_workflow(struct NxrtWorkflow *workflow);

/*
 Read optional vocabulary size (zero when absent), EOS membership for token
 and retained feedback payload size.
 # Safety
 Borrow the workflow and three writable scalar slots through return.
 */
struct NxrtStatus *nxrt_workflow_info(const struct NxrtWorkflow *workflow,
                                      int64_t token,
                                      size_t *vocabulary,
                                      int32_t *stop,
                                      size_t *bytes);

/*
 # Safety
 Pass null or a live workflow exactly once on its owning thread.
 */
void nxrt_release_workflow(struct NxrtWorkflow *workflow);

/*
 Read bounded local workflow declarations without opening graphs or weights.
 # Safety
 Borrow a UTF-8 path and optional options and provide a writable out slot.
 Serialize all use and release on the creating thread.
 */
struct NxrtStatus *nxrt_inspect_workflow_model(const char *path,
                                               const struct NxrtSessionOptions *options,
                                               struct NxrtModel **out);

/*
 Borrow UTF-8 JSON descriptors through model release. The bytes are not NUL terminated.
 # Safety
 Provide a live model and disjoint writable data and size slots.
 */
struct NxrtStatus *nxrt_workflow_model_descriptors(const struct NxrtModel *model,
                                                   const uint8_t **data,
                                                   size_t *size);

/*
 Prepare a finite tensor entry once. Null requests the compatible default.
 On failure release the model and inspect again.
 # Safety
 Borrow an exclusive model and an optional UTF-8 entry key through return.
 */
struct NxrtStatus *nxrt_prepare_tensor_model(struct NxrtModel *model, const char *entry);

/*
 Execute an independent finite tensor call. Release each result with nxrt_release_value.
 # Safety
 Borrow an exclusive prepared model, counted arrays of UTF-8 names and
 live tensor handles, and n_outputs disjoint writable slots through return.
 */
struct NxrtStatus *nxrt_run_tensor_model(struct NxrtModel *workflow,
                                         const char *const *input_names,
                                         const struct NxrtValue *const *input_values,
                                         size_t n_inputs,
                                         const char *const *output_names,
                                         size_t n_outputs,
                                         struct NxrtValue **out_values);

/*
 # Safety
 Release a live model once on the owner thread after all calls finish, or pass null.
 */
void nxrt_release_workflow_model(struct NxrtModel *model);

#ifdef __cplusplus
}
#endif

#endif /* NXRT_WORKFLOW_H */
