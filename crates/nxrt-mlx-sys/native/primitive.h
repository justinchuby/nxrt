#pragma once
#include <mlx/c/mlx.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  char message[768];
} NxrtMlxError;
typedef struct {
  void *state;
  const char *name;
  void (*release)(void *);
  bool (*equal)(const void *, const void *);
  int (*infer)(const void *, const mlx_array *, size_t, void *, NxrtMlxError *);
  int (*encode)(const void *, const mlx_array *, size_t, const mlx_array *,
                size_t, void *, NxrtMlxError *);
} NxrtMlxPrimitive;

// The primitive takes ownership of state even when construction fails.
int nxrt_mlx_apply(NxrtMlxPrimitive, mlx_stream, const mlx_array *, size_t,
                   mlx_array *, size_t, NxrtMlxError *);
int nxrt_mlx_output(void *, const int *, size_t, mlx_dtype, NxrtMlxError *);
int nxrt_mlx_capture(mlx_array, void **, NxrtMlxError *);
void nxrt_mlx_capture_free(void *);
int nxrt_mlx_delegate(void *, void *, NxrtMlxError *);

// The encoder and all array views are borrowed until encode returns.
typedef struct {
  mlx_array array;
  const void *bytes;
  size_t size;
  bool write;
} NxrtMlxBinding;

int nxrt_mlx_allocate(mlx_array, NxrtMlxError *);
int nxrt_mlx_share(mlx_array, mlx_array, NxrtMlxError *);
int nxrt_mlx_scratch(void *, const int *, size_t, mlx_dtype, mlx_array *,
                     NxrtMlxError *);
int nxrt_mlx_address(mlx_array, uintptr_t *, size_t *, NxrtMlxError *);
int nxrt_mlx_barrier(void *, NxrtMlxError *);
int nxrt_mlx_device_info(mlx_stream, char *, size_t, bool *, bool *,
                         NxrtMlxError *);
int nxrt_mlx_device_id(void *, uintptr_t *, NxrtMlxError *);
int nxrt_mlx_library(void *, const uint8_t *, size_t, void **, NxrtMlxError *);
void nxrt_mlx_library_free(void *);
int nxrt_mlx_dispatch(void *, void *, const char *, const NxrtMlxBinding *,
                      size_t, const size_t *, const size_t *, NxrtMlxError *);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
typedef void (*NxrtMlxRelease)(void *);
typedef struct {
  void *state;
  NxrtMlxRelease release;
  void *(*allocate)(void *, size_t);
  void (*recycle)(void *, void *);
} NxrtMlxAllocator;

// ScopedAllocator and no-copy Data must keep their transferred owners alive
// through the last buffer reference, including in-flight Metal commands.
int nxrt_mlx_scope(NxrtMlxAllocator, void (*)(void *), void *, char *, size_t);
int nxrt_mlx_heap_layout(size_t, size_t *, size_t *);
void *nxrt_mlx_heap(size_t, void *, NxrtMlxRelease, char *, size_t);
void *nxrt_mlx_buffer(void *, size_t);
size_t nxrt_mlx_buffer_size(void *);
void nxrt_mlx_release_object(void *);
int nxrt_mlx_borrow(mlx_array, void *, size_t, size_t, void *, NxrtMlxRelease,
                    char *, size_t);
#ifdef __cplusplus
}
#endif
