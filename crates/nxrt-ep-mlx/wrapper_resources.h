#include "nxrt_native_arena.h"
#include "nxrt_input_backing.h"
#if NXRT_INPUT_BACKING_API_VERSION != 2
#error "MLX original-input completion requires nxrt input backing SDK v2; rebuild with the matching current nxrt EP headers"
#endif
