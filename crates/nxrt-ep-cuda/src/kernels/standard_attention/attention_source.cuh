
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define NEG_INF __int_as_float(0xff800000)
#define DERIVE_LEN_THREADS 256

// dtype is 0 for f32, 1 for f16, and 2 for bf16. Keep all computation in fp32;
// only the externally visible activations and cache use the requested storage
// type.
__device__ __forceinline__ float load_float(const void* data, unsigned long long index, int dtype) {
  if (dtype == 0) {
    return ((const float*)data)[index];
  }
  if (dtype == 1) {
    return __half2float(((const __half*)data)[index]);
  }
  return __bfloat162float(((const __nv_bfloat16*)data)[index]);
}

__device__ __forceinline__ void store_float(void* data, unsigned long long index, float value, int dtype) {
  if (dtype == 0) {
    ((float*)data)[index] = value;
  } else if (dtype == 1) {
    ((__half*)data)[index] = __float2half_rn(value);
  } else {
    ((__nv_bfloat16*)data)[index] = __float2bfloat16_rn(value);
  }
}

// `load_float` with the dtype resolved at compile time, so the per-key loops
// below carry no branches and can keep several independent loads in flight.
template <int DT>
__device__ __forceinline__ float load_typed(const void* data, unsigned long long index) {
  if (DT == 0) {
    return ((const float*)data)[index];
  }
  if (DT == 1) {
    return __half2float(((const __half*)data)[index]);
  }
  return __bfloat162float(((const __nv_bfloat16*)data)[index]);
}

// Stage 1 of `attention_row`: one thread per key, each dot product summed over
// the head dimension in ascending order.
template <int QDT, int KVDT>
__device__ __forceinline__ void attention_row_scores(
    const void* q, const void* key, float* scores, void* qk_out,
    unsigned long long qoff, unsigned long long kbase, unsigned long long srow,
    unsigned long long score_begin, unsigned long long score_end,
    unsigned long long head_size, float sqrt_scale, bool emit_qk, int dtype,
    int tid, int nthreads) {
  for (unsigned long long j = score_begin + tid; j < score_end; j += nthreads) {
    const unsigned long long koff = kbase + j * head_size;
    float acc = 0.0f;
    for (unsigned long long p = 0; p < head_size; ++p) {
      acc += (load_typed<QDT>(q, qoff + p) * sqrt_scale)
          * (load_typed<KVDT>(key, koff + p) * sqrt_scale);
    }
    scores[srow + j] = acc;
    if (emit_qk) {
      store_float(qk_out, srow + j, acc, dtype);
    }
  }
}

// Stage 5 of `attention_row`: each thread owns whole output channels and sums
// probs * V over keys in ascending order, keeping eight loads in flight.
// `probs[j - probs_begin]` is key j's probability.
template <int DT>
__device__ __forceinline__ void attention_row_pv(
    const float* probs, unsigned long long probs_begin, const void* value, void* y,
    unsigned long long vbase, unsigned long long ybase,
    unsigned long long begin, unsigned long long end,
    unsigned long long v_head_size, int dtype, int tid, int nthreads) {
  for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
    float acc = 0.0f;
    unsigned long long j = begin;
    for (; j + 8 <= end; j += 8) {
      float pr[8];
      float vv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        pr[u] = probs[j + u - probs_begin];
        vv[u] = load_typed<DT>(value, vbase + (j + u) * v_head_size + c);
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        acc += pr[u] * vv[u];
      }
    }
    for (; j < end; ++j) {
      acc += probs[j - probs_begin] * load_typed<DT>(value, vbase + j * v_head_size + c);
    }
    store_float(y, ybase + c, acc, dtype);
  }
}

// Rows of at most this many keys keep their probabilities in shared memory for
// the serial softmax sum and the P·V stage.
#define ROW_SHARED_KEYS 2048

// Gather a K/V input into a contiguous [batch, heads, total_seq, dim] present
// Derive the valid attended length on-device by scanning ONE row of the additive
// attention mask bias for its first masked (large-negative) entry. The scanned
// row is the LAST query row (`row_base` = the element offset of query i=q_seq-1
// within the broadcast [.., q_seq, key_len] mask); at the final query position
// the causal+padding frontier equals the total valid key length, so this returns
// `total_seq` for a single-token decode AND `prompt_len` for a multi-token
// prefill (row 0 would wrongly report 1 under a causal mask — hence the last
// row). At fixed capacity the row is [.., max_len] with 0 bias for valid keys
// [0,total) and a large-negative bias for padding [total,max_len); the frontier
// index is the valid length. This lets both phases read their length from device
// memory (the mask the kernel already consumes) instead of host shape metadata,
// so the launch geometry stays fixed and capture-safe. Assumes a single
// contiguous right-aligned valid run (greedy decode, no interior pads).
extern "C" __global__ void derive_len(
    const void* mask, int mask_kind, unsigned long long key_len,
    unsigned long long row_base, unsigned long long batch_stride,
    int* out_len) {
  // Block-parallel min-index reduction over each batch row's mask slice:
  // blockIdx.x selects batch row `b`, every thread strides `key_len` and
  // records the first padded position (v < -1000) it encounters; the block-min
  // of those indices is row `b`'s frontier. Under the single contiguous
  // right-aligned valid run this ABI assumes, every index < the frontier is
  // valid and every index >= it is padded, so the block-min equals the valid
  // length (or `key_len` if no padding is present). Launched as
  // grid(batch,1,1) with DERIVE_LEN_THREADS threads so the geometry stays
  // fixed and capture-safe while supporting ragged batches with distinct
  // per-row past lengths.
  const unsigned long long b = blockIdx.x;
  const unsigned long long base = b * batch_stride + row_base;
  const int nthreads = blockDim.x;
  const int tid = threadIdx.x;
  int local = (int)key_len;
  for (unsigned long long j = (unsigned long long)tid; j < key_len;
       j += (unsigned long long)nthreads) {
    const unsigned long long idx = base + j;
    float v;
    if (mask_kind == 1) {
      v = ((const float*)mask)[idx];
    } else if (mask_kind == 3) {
      v = __half2float(((const __half*)mask)[idx]);
    } else if (mask_kind == 4) {
      v = __bfloat162float(((const __nv_bfloat16*)mask)[idx]);
    } else {
      v = ((const unsigned char*)mask)[idx] != 0 ? 0.0f : NEG_INF;
    }
    if (v < -1000.0f) {
      // Indices are scanned in ascending order within this thread's stride, so
      // the first hit is this thread's smallest padded index.
      local = (int)j;
      break;
    }
  }
  __shared__ int red[DERIVE_LEN_THREADS];
  red[tid] = local;
  __syncthreads();
  for (int s = nthreads >> 1; s > 0; s >>= 1) {
    if (tid < s && red[tid + s] < red[tid]) {
      red[tid] = red[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_len[b] = red[0];
  }
}

// buffer, applying the 3D->4D head reshape and the past ++ current concat.
extern "C" __global__ void build_kv(
    const void* past, const void* cur, void* out, int dtype,
    int has_past, int cur_is_3d, int past_is_3d,
    unsigned long long batch, unsigned long long heads,
    unsigned long long past_seq, unsigned long long cur_seq,
    unsigned long long total_seq, unsigned long long dim,
    unsigned long long out_cap, unsigned long long past_cap,
    unsigned long long write_start, unsigned long long elements,
    const int* dev_len) {
  // Capture-safe path: when `dev_len` is provided each batch row `b`'s valid
  // length (and hence its append slot) is read from `dev_len[b]` rather than
  // host scalars. `cur_seq` (=1 at decode) and the per-head capacities stay
  // host-constant, so grid geometry never changes and ragged batches append
  // each row at its own slot without overwriting neighbor rows' live KV.
  const unsigned long long span = (dev_len != nullptr) ? cur_seq : (total_seq - write_start);
  for (unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x; idx < elements;
       idx += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long d = idx % dim;
    unsigned long long rem = idx / dim;
    unsigned long long local_t = rem % span;
    rem /= span;
    unsigned long long h = rem % heads;
    unsigned long long b = rem / heads;
    unsigned long long b_past_seq = past_seq;
    unsigned long long b_write_start = write_start;
    if (dev_len != nullptr) {
      const long long b_total = (long long)dev_len[b];
      const long long b_past = b_total - (long long)cur_seq;
      b_past_seq = (b_past > 0) ? (unsigned long long)b_past : 0ULL;
      b_write_start = b_past_seq;
    }
    unsigned long long t = b_write_start + local_t;
    if (t >= out_cap) {
      continue;
    }
    float val;
    if (has_past && t < b_past_seq) {
      unsigned long long off = past_is_3d
          ? (b * b_past_seq + t) * (heads * dim) + h * dim + d
          : ((b * heads + h) * past_cap + t) * dim + d;
      val = load_float(past, off, dtype);
    } else {
      unsigned long long c = has_past ? (t - b_past_seq) : t;
      unsigned long long off = cur_is_3d
          ? (b * cur_seq + c) * (heads * dim) + h * dim + d
          : ((b * heads + h) * cur_seq + c) * dim + d;
      val = load_float(cur, off, dtype);
    }
    unsigned long long out_off = ((b * heads + h) * out_cap + t) * dim + d;
    store_float(out, out_off, val, dtype);
  }
}

// Additive mask bias for logical index (b, h, i, j), broadcasting a rank<=4
// mask right-aligned against [b, h, i, j]. Mirrors the CPU reference exactly:
// a last dim shorter than total_seq pads with -inf; bool false -> -inf.
__device__ __forceinline__ float mask_bias(
    const void* mask, int mask_kind, int mask_rank,
    unsigned long long md0, unsigned long long md1,
    unsigned long long md2, unsigned long long md3,
    unsigned long long b, unsigned long long h,
    unsigned long long i, unsigned long long j,
    unsigned long long total_seq) {
  if (mask_kind == 0) {
    return 0.0f;
  }
  unsigned long long full[4] = {b, h, i, j};
  unsigned long long md[4] = {md0, md1, md2, md3};
  unsigned long long off = 0;
  for (int a = 0; a < 4; ++a) {
    unsigned long long idx = (md[a] == 1ULL) ? 0ULL : full[a];
    off = off * md[a] + idx;
  }
  if (mask_rank > 0) {
    unsigned long long last = md3;
    if (j >= last && last < total_seq) {
      return NEG_INF;
    }
  }
  if (mask_kind == 1) {
    return ((const float*)mask)[off];
  }
  if (mask_kind == 3) {
    return __half2float(((const __half*)mask)[off]);
  }
  if (mask_kind == 4) {
    return __bfloat162float(((const __nv_bfloat16*)mask)[off]);
  }
  // Bool mask: nonzero keeps (bias 0), zero masks (-inf).
  return ((const unsigned char*)mask)[off] != 0 ? 0.0f : NEG_INF;
}

// Derive per-batch causal offsets and padding limits directly on-device from
// `nonpad_kv_seqlen` (opset 24+ input 6), avoiding any D2H/H2D round-trip and
// keeping external-KV attention capture-safe inside CUDA graphs. Clamping `len`
// to `[0, total_seq]` prevents signed subtraction overflow, prevents `-1` from
// disabling padding masks, and keeps causal windows within physical K/V bounds.
extern "C" __global__ void prepare_nonpad_controls(
    const long long* __restrict__ nonpad_kv_seqlen,
    long long* __restrict__ offsets,
    long long* __restrict__ pad_limits,
    unsigned long long batch,
    long long q_seq,
    long long total_seq) {
  unsigned long long b = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch) {
    return;
  }
  long long len = nonpad_kv_seqlen[b];
  if (len < 0) {
    len = 0;
  } else if (len > total_seq) {
    len = total_seq;
  }
  offsets[b] = len - q_seq;
  pad_limits[b] = len;
}

// One block per (batch, q_head, query) row. Computes scaled QK scores, softcap,
// the composed causal/pad/attn masks, a stable softmax, and probs*V.
extern "C" __global__ void attention_row(
    const void* q, const void* key, const void* value,
    const void* mask, float* scores, void* y, void* qk_out,
    const long long* offsets, const long long* pad_limits, long long default_offset,
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,
    unsigned long long kv_heads, unsigned long long total_seq_arg,
    unsigned long long cap,
    unsigned long long head_size, unsigned long long v_head_size,
    unsigned long long group,
    int dtype, int kv_dtype, int q_is_3d, int out_is_3d, int is_causal,
    float sqrt_scale, float softcap,
    int mask_kind, int mask_rank,
    unsigned long long md0, unsigned long long md1,
    unsigned long long md2, unsigned long long md3,
    int qk_mode, int want_qk, const int* dev_len, int external_kv,
    long long window_left, long long window_right) {
  const unsigned long long row = blockIdx.x;
  const unsigned long long total_rows = batch * q_heads * q_seq;
  if (row >= total_rows) {
    return;
  }
  const unsigned long long i = row % q_seq;
  unsigned long long rem = row / q_seq;
  const unsigned long long qh = rem % q_heads;
  const unsigned long long b = rem / q_heads;
  const unsigned long long kvh = qh / group;
  // Capture-safe path: read batch row `b`'s growing valid length from device
  // memory (the frontier `derive_len` scanned from row `b`'s mask) instead of
  // the host-provided extent, so the launch geometry stays fixed and ragged
  // batches attend to their exact per-row extent. The per-head key/value
  // stride (`cap`) is the fixed physical capacity, and `scores` has stride
  // `total_seq_arg` per row (`>= dev_len[b]`), keeping every row disjoint.
  const unsigned long long total_seq =
      (dev_len != nullptr) ? (unsigned long long)dev_len[b] : total_seq_arg;
  const unsigned long long srow = row * total_seq_arg;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;

  // Base offset of this query row's head vector.
  const unsigned long long qoff = q_is_3d
      ? (b * q_seq + i) * (q_heads * head_size) + qh * head_size
      : ((b * q_heads + qh) * q_seq + i) * head_size;

  const long long offset =
      (dev_len != nullptr) ? (long long)total_seq - (long long)q_seq : (offsets != nullptr ? offsets[b] : default_offset);
  const long long pad_limit = pad_limits != nullptr ? pad_limits[b] : -1LL;
  const long long position = (long long)i + offset;
  unsigned long long begin = 0, end = total_seq;
  const bool windowed = window_left >= 0 || window_right >= 0;
  // The direct reader does not own the bytes after the live prefix. Bound
  // both QK and P*V before loading, even when every mask bit is false.
  if ((external_kv || windowed) && pad_limit >= 0) {
    end = min(end, (unsigned long long)pad_limit);
  }
  if (windowed) {
    if (window_left >= 0 && position > window_left) {
      begin = min(end, (unsigned long long)(position - window_left));
    }
    const long long right = is_causal ? 0 : window_right;
    // Clip before adding: right_window_size can be as large as INT64_MAX.
    if (right >= 0 && end > 0 && position < (long long)(end - 1) - right) {
      end = (unsigned long long)max(0LL, position + right + 1);
      begin = min(begin, end);
    }
  }
  // Pre-mask diagnostics still expose every QK score.
  const bool dense_qk = want_qk && qk_mode < 2;
  const unsigned long long score_begin = dense_qk ? 0 : begin;
  const unsigned long long score_end = dense_qk ? total_seq : end;

  // Stage 1: scaled Q·Kᵀ scores (sqrt(scale) folded into each operand).
  {
    const unsigned long long kbase = (b * kv_heads + kvh) * cap * head_size;
    const bool emit_qk = want_qk && qk_mode == 0;
    if (kv_dtype == 0) {
      attention_row_scores<0, 0>(q, key, scores, qk_out, qoff, kbase, srow, score_begin,
                                 score_end, head_size, sqrt_scale, emit_qk, dtype, tid, nthreads);
    } else if (dtype == 0 && kv_dtype == 1) {
      attention_row_scores<0, 1>(q, key, scores, qk_out, qoff, kbase, srow, score_begin,
                                 score_end, head_size, sqrt_scale, emit_qk, dtype, tid, nthreads);
    } else if (dtype == 0) {
      attention_row_scores<0, 2>(q, key, scores, qk_out, qoff, kbase, srow, score_begin,
                                 score_end, head_size, sqrt_scale, emit_qk, dtype, tid, nthreads);
    } else if (dtype == 1) {
      attention_row_scores<1, 1>(q, key, scores, qk_out, qoff, kbase, srow, score_begin,
                                 score_end, head_size, sqrt_scale, emit_qk, dtype, tid, nthreads);
    } else {
      attention_row_scores<2, 2>(q, key, scores, qk_out, qoff, kbase, srow, score_begin,
                                 score_end, head_size, sqrt_scale, emit_qk, dtype, tid, nthreads);
    }
  }
  __syncthreads();

  // Stage 2: softcap (before mask), applied when nonzero.
  if (softcap != 0.0f) {
    for (unsigned long long j = score_begin + tid; j < score_end; j += nthreads) {
      const float s = scores[srow + j];
      scores[srow + j] = softcap * tanhf(s / softcap);
    }
    __syncthreads();
  }
  if (want_qk && qk_mode == 1) {
    for (unsigned long long j = tid; j < total_seq; j += nthreads) {
      store_float(qk_out, srow + j, scores[srow + j], dtype);
    }
    __syncthreads();
  }

  // Stage 3: attention mask + causal frontier + padding frontier.
  // When the valid length is read on-device (`dev_len`), the causal frontier is
  // derived from it too (`offset = total_seq - q_seq`, i.e. the on-device past
  // length) rather than the host `offsets[b]`, which under a frozen fixed-
  // capacity binding reports the padded capacity. Query row `i` (absolute
  // position `past + i`) attends keys `[0, past + i]`.
  for (unsigned long long j = begin + tid; j < end; j += nthreads) {
    const long long jj = (long long)j;
    if (pad_limit >= 0 && jj >= pad_limit) {
      scores[srow + j] = NEG_INF;
      continue;
    }
    if (is_causal && jj > position) {
      scores[srow + j] = NEG_INF;
      continue;
    }
    scores[srow + j] += mask_bias(mask, mask_kind, mask_rank, md0, md1, md2, md3,
                                  b, qh, i, j, total_seq);
  }
  __syncthreads();
  if (want_qk && qk_mode == 2) {
    for (unsigned long long j = tid; j < total_seq; j += nthreads) {
      store_float(qk_out, srow + j, j >= begin && j < end ? scores[srow + j] : NEG_INF, dtype);
    }
    __syncthreads();
  }

  // Stage 4: numerically-stable softmax. The maximum is order independent and
  // each exponential is elementwise, so both run in parallel; the lead thread
  // then sums the exponentials in fixed ascending order to match the CPU
  // reference. The final normalize is embarrassingly parallel.
  __shared__ float inv_sum_sh;
  __shared__ float max_sh;
  __shared__ float warp_max_sh[32];
  __shared__ float probs_sh[ROW_SHARED_KEYS];
  const bool row_shared = end - begin <= ROW_SHARED_KEYS;
  {
    float m = NEG_INF;
    for (unsigned long long j = begin + tid; j < end; j += nthreads) {
      m = fmaxf(m, scores[srow + j]);
    }
    for (int lane_offset = 16; lane_offset > 0; lane_offset >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, lane_offset));
    }
    if ((tid & 31) == 0) {
      warp_max_sh[tid >> 5] = m;
    }
    __syncthreads();
    if (tid == 0) {
      float block_max = NEG_INF;
      for (int w = 0; w < (nthreads + 31) / 32; ++w) {
        block_max = fmaxf(block_max, warp_max_sh[w]);
      }
      max_sh = block_max;
    }
    __syncthreads();
  }
  const float row_max = max_sh;
  const bool all_masked = row_max == NEG_INF;
  if (!all_masked) {
    for (unsigned long long j = begin + tid; j < end; j += nthreads) {
      const float e = expf(scores[srow + j] - row_max);
      scores[srow + j] = e;
      if (row_shared) {
        probs_sh[j - begin] = e;
      }
    }
    __syncthreads();
    if (tid == 0) {
      float sum = 0.0f;
      if (row_shared) {
        for (unsigned long long j = 0; j < end - begin; ++j) {
          sum += probs_sh[j];
        }
      } else {
        unsigned long long j = begin;
        for (; j + 8 <= end; j += 8) {
          float e[8];
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            e[u] = scores[srow + j + u];
          }
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            sum += e[u];
          }
        }
        for (; j < end; ++j) {
          sum += scores[srow + j];
        }
      }
      inv_sum_sh = 1.0f / sum;
    }
  }
  __syncthreads();
  if (all_masked) {
    for (unsigned long long j = begin + tid; j < end; j += nthreads) {
      scores[srow + j] = 0.0f;
      if (row_shared) {
        probs_sh[j - begin] = 0.0f;
      }
    }
  } else {
    const float inv = inv_sum_sh;
    for (unsigned long long j = begin + tid; j < end; j += nthreads) {
      const float p = scores[srow + j] * inv;
      scores[srow + j] = p;
      if (row_shared) {
        probs_sh[j - begin] = p;
      }
    }
  }
  __syncthreads();
  if (want_qk && qk_mode == 3) {
    for (unsigned long long j = tid; j < total_seq; j += nthreads) {
      store_float(qk_out, srow + j, j >= begin && j < end ? scores[srow + j] : 0.0f, dtype);
    }
    __syncthreads();
  }

  // Stage 5: Y = probs · V. Each thread owns whole output channels and sums
  // over keys in ascending order (bit-identical to the CPU reference).
  const unsigned long long ybase = out_is_3d
      ? (b * q_seq + i) * (q_heads * v_head_size) + qh * v_head_size
      : ((b * q_heads + qh) * q_seq + i) * v_head_size;
  {
    const unsigned long long vbase = (b * kv_heads + kvh) * cap * v_head_size;
    const float* probs = row_shared ? probs_sh : scores + srow;
    const unsigned long long probs_begin = row_shared ? begin : 0;
    if (kv_dtype == 0) {
      attention_row_pv<0>(probs, probs_begin, value, y, vbase, ybase, begin, end,
                          v_head_size, dtype, tid, nthreads);
    } else if (kv_dtype == 1) {
      attention_row_pv<1>(probs, probs_begin, value, y, vbase, ybase, begin, end,
                          v_head_size, dtype, tid, nthreads);
    } else {
      attention_row_pv<2>(probs, probs_begin, value, y, vbase, ybase, begin, end,
                          v_head_size, dtype, tid, nthreads);
    }
  }
}

// FlashDecoding split: one block per (row, split). Each block reduces the
// contiguous key slice [split*chunk, min((split+1)*chunk, total_seq)) of one
// query row and writes a partial (max, sum, unnormalized P·V) into split_meta /
// split_out; `attention_combine` later merges the partials with a log-sum-exp
// rescale. This spreads a single row's key reduction across `num_splits` blocks
// so the decode grid (batch*q_heads rows, ~16) fills the machine instead of
// leaving ~116 SMs idle.
//
// Byte-identity fast path: when the whole row fits in one chunk
// (total_seq <= chunk => only split 0 is active) split 0 runs the EXACT
// `attention_row` reduction (global max, serial ascending softmax, ascending
// P·V) and writes the FINAL normalized output with a sentinel (max=0, sum=1) so
// the combine pass is a bit-exact identity. Only the genuinely multi-split
// (wide-context) path reorders the fp32 accumulation.
extern "C" __global__ void attention_split(
    const void* q, const void* key, const void* value,
    const void* mask, float* scores, float* split_out, float* split_meta,
    const long long* offsets, const long long* pad_limits, long long default_offset,
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,
    unsigned long long kv_heads, unsigned long long total_seq_arg,
    unsigned long long cap,
    unsigned long long head_size, unsigned long long v_head_size,
    unsigned long long group,
    int dtype, int q_is_3d, int is_causal,
    float sqrt_scale, float softcap,
    int mask_kind, int mask_rank,
    unsigned long long md0, unsigned long long md1,
    unsigned long long md2, unsigned long long md3,
    const int* dev_len,
    unsigned long long num_splits, unsigned long long chunk) {
  const unsigned long long row = blockIdx.x;
  const unsigned long long split = blockIdx.y;
  const unsigned long long total_rows = batch * q_heads * q_seq;
  if (row >= total_rows || split >= num_splits) {
    return;
  }
  const unsigned long long i = row % q_seq;
  unsigned long long rem = row / q_seq;
  const unsigned long long qh = rem % q_heads;
  const unsigned long long b = rem / q_heads;
  const unsigned long long kvh = qh / group;
  const unsigned long long total_seq =
      (dev_len != nullptr) ? (unsigned long long)dev_len[b] : total_seq_arg;
  const unsigned long long srow = row * total_seq_arg;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const unsigned long long moff = (row * num_splits + split) * 2;
  const unsigned long long obase = (row * num_splits + split) * v_head_size;

  const unsigned long long chunk_start = split * chunk;
  unsigned long long chunk_end = chunk_start + chunk;
  if (chunk_end > total_seq) {
    chunk_end = total_seq;
  }

  // Empty split (no keys): emit a neutral partial that never wins the combine.
  if (chunk_start >= total_seq) {
    if (tid == 0) {
      split_meta[moff] = NEG_INF;
      split_meta[moff + 1] = 0.0f;
    }
    for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
      split_out[obase + c] = 0.0f;
    }
    return;
  }

  const unsigned long long qoff = q_is_3d
      ? (b * q_seq + i) * (q_heads * head_size) + qh * head_size
      : ((b * q_heads + qh) * q_seq + i) * head_size;
  // See `attention_row`: with an on-device valid length the causal frontier is
  // derived on-device (`total_seq - q_seq`) instead of the host `offsets[b]`,
  // which reports padded capacity under a frozen fixed-capacity binding.
  const long long offset =
      (dev_len != nullptr) ? (long long)total_seq - (long long)q_seq : (offsets != nullptr ? offsets[b] : default_offset);
  const long long pad_limit = pad_limits != nullptr ? pad_limits[b] : -1LL;
  const long long causal_limit = (long long)i + offset;
  const bool single = (total_seq <= chunk);

  // Stage 1: scaled Q·Kᵀ for this chunk's keys, then softcap + mask + frontier,
  // staged into the score scratch (same values as attention_row stages 1-3).
  for (unsigned long long j = chunk_start + tid; j < chunk_end; j += nthreads) {
    const unsigned long long koff = ((b * kv_heads + kvh) * cap + j) * head_size;
    float acc = 0.0f;
    for (unsigned long long p = 0; p < head_size; ++p) {
      acc += (load_float(q, qoff + p, dtype) * sqrt_scale)
          * (load_float(key, koff + p, dtype) * sqrt_scale);
    }
    if (softcap != 0.0f) {
      acc = softcap * tanhf(acc / softcap);
    }
    const long long jj = (long long)j;
    if (pad_limit >= 0 && jj >= pad_limit) {
      acc = NEG_INF;
    } else if (is_causal && jj > causal_limit) {
      acc = NEG_INF;
    } else {
      acc += mask_bias(mask, mask_kind, mask_rank, md0, md1, md2, md3,
                       b, qh, i, j, total_seq);
    }
    scores[srow + j] = acc;
  }
  __syncthreads();

  if (single) {
    // Byte-identical path: reproduce attention_row exactly on the lead thread
    // (global max, ascending exp/sum, ascending normalize) then write the FINAL
    // normalized output with a pass-through sentinel for the combine.
    __shared__ float inv_sum_sh;
    __shared__ int all_masked_sh;
    if (tid == 0) {
      float m = NEG_INF;
      for (unsigned long long j = 0; j < total_seq; ++j) {
        m = fmaxf(m, scores[srow + j]);
      }
      if (m == NEG_INF) {
        all_masked_sh = 1;
        inv_sum_sh = 0.0f;
      } else {
        all_masked_sh = 0;
        float sum = 0.0f;
        for (unsigned long long j = 0; j < total_seq; ++j) {
          const float e = expf(scores[srow + j] - m);
          scores[srow + j] = e;
          sum += e;
        }
        inv_sum_sh = 1.0f / sum;
      }
      // Sentinel: combine computes out = split_out * exp(0-0) / 1 = split_out.
      split_meta[moff] = 0.0f;
      split_meta[moff + 1] = 1.0f;
    }
    __syncthreads();
    if (all_masked_sh) {
      for (unsigned long long j = tid; j < total_seq; j += nthreads) {
        scores[srow + j] = 0.0f;
      }
    } else {
      const float inv = inv_sum_sh;
      for (unsigned long long j = tid; j < total_seq; j += nthreads) {
        scores[srow + j] *= inv;
      }
    }
    __syncthreads();
    for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
      float acc = 0.0f;
      for (unsigned long long j = 0; j < total_seq; ++j) {
        const unsigned long long voff = ((b * kv_heads + kvh) * cap + j) * v_head_size;
        acc += scores[srow + j] * load_float(value, voff + c, dtype);
      }
      split_out[obase + c] = acc;
    }
    return;
  }

  // Multi-split path (wide context): chunk-local online softmax with a
  // block-parallel max/sum reduction, unnormalized P·V, merged by the combine.
  __shared__ float red[256];
  float local_max = NEG_INF;
  for (unsigned long long j = chunk_start + tid; j < chunk_end; j += nthreads) {
    local_max = fmaxf(local_max, scores[srow + j]);
  }
  red[tid] = local_max;
  __syncthreads();
  for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      red[tid] = fmaxf(red[tid], red[tid + stride]);
    }
    __syncthreads();
  }
  const float m = red[0];
  __syncthreads();

  float local_sum = 0.0f;
  for (unsigned long long j = chunk_start + tid; j < chunk_end; j += nthreads) {
    const float e = (m == NEG_INF) ? 0.0f : expf(scores[srow + j] - m);
    scores[srow + j] = e;
    local_sum += e;
  }
  red[tid] = local_sum;
  __syncthreads();
  for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      red[tid] += red[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    split_meta[moff] = m;
    split_meta[moff + 1] = red[0];
  }
  __syncthreads();

  // Unnormalized partial P·V over this chunk (ascending keys per channel).
  for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
    float acc = 0.0f;
    for (unsigned long long j = chunk_start; j < chunk_end; ++j) {
      const unsigned long long voff = ((b * kv_heads + kvh) * cap + j) * v_head_size;
      acc += scores[srow + j] * load_float(value, voff + c, dtype);
    }
    split_out[obase + c] = acc;
  }
}

// FlashDecoding combine: one block per row merges the per-split partials with a
// numerically-stable log-sum-exp rescale. Uniform for both the single-split
// (sentinel max=0/sum=1 => bit-exact pass-through) and multi-split partials.
extern "C" __global__ void attention_combine(
    const float* split_out, const float* split_meta, void* y,
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,
    unsigned long long v_head_size,
    int dtype, int out_is_3d, unsigned long long num_splits) {
  const unsigned long long row = blockIdx.x;
  const unsigned long long total_rows = batch * q_heads * q_seq;
  if (row >= total_rows) {
    return;
  }
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  const unsigned long long i = row % q_seq;
  unsigned long long rem = row / q_seq;
  const unsigned long long qh = rem % q_heads;
  const unsigned long long b = rem / q_heads;

  __shared__ float gmax_sh;
  __shared__ float gsum_sh;
  if (tid == 0) {
    float gmax = NEG_INF;
    for (unsigned long long s = 0; s < num_splits; ++s) {
      gmax = fmaxf(gmax, split_meta[(row * num_splits + s) * 2]);
    }
    float gsum = 0.0f;
    if (gmax != NEG_INF) {
      for (unsigned long long s = 0; s < num_splits; ++s) {
        const float ms = split_meta[(row * num_splits + s) * 2];
        const float ls = split_meta[(row * num_splits + s) * 2 + 1];
        gsum += ls * expf(ms - gmax);
      }
    }
    gmax_sh = gmax;
    gsum_sh = gsum;
  }
  __syncthreads();
  const float gmax = gmax_sh;
  const float gsum = gsum_sh;
  const unsigned long long ybase = out_is_3d
      ? (b * q_seq + i) * (q_heads * v_head_size) + qh * v_head_size
      : ((b * q_heads + qh) * q_seq + i) * v_head_size;
  if (gmax == NEG_INF || gsum == 0.0f) {
    for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
      store_float(y, ybase + c, 0.0f, dtype);
    }
    return;
  }
  const float inv = 1.0f / gsum;
  for (unsigned long long c = tid; c < v_head_size; c += nthreads) {
    float acc = 0.0f;
    for (unsigned long long s = 0; s < num_splits; ++s) {
      const float ms = split_meta[(row * num_splits + s) * 2];
      const float w = expf(ms - gmax);
      acc += split_out[(row * num_splits + s) * v_head_size + c] * w;
    }
    store_float(y, ybase + c, acc * inv, dtype);
  }
}

// FlashAttention-2 tiled online-softmax prefill kernel (zero global score
// staging). 8 warps (256 threads) per CTA, 1 warp per query row (BR=8),
// BC=16 keys per shared-memory tile. Q and O live in registers (PER_LANE
// elements per lane), K/V tiles are loaded cooperatively with coalesced
// 32-lane row accesses into bank-conflict-free shared memory (stride MAX_D+4).
// Supports f32/f16/bf16, 3D/4D Q/K/V/Y, GQA, causal/window tile skipping,
// softcap, pad_limits, offsets, dev_len, and all ONNX mask kinds/ranks.
template <int MAX_D, bool PRESERVE_LIVE_NONFINITE>
__device__ __forceinline__ void attention_flash_prefill_impl(
    const void* q, const void* key, const void* value,
    const void* mask, void* y,
    const long long* offsets, const long long* pad_limits, long long default_offset,
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,
    unsigned long long kv_heads, unsigned long long total_seq_arg,
    unsigned long long cap,
    unsigned long long head_size, unsigned long long v_head_size,
    unsigned long long group,
    int dtype, int kv_dtype, int q_is_3d, int out_is_3d, int is_causal,
    float sqrt_scale, float softcap,
    int mask_kind, int mask_rank,
    unsigned long long md0, unsigned long long md1,
    unsigned long long md2, unsigned long long md3,
    const int* dev_len,
    long long window_left, long long window_right) {
  constexpr int PER_LANE = MAX_D / 32;
  constexpr int SMEM_STRIDE = MAX_D + 4;
  constexpr int BC = 16;

  const unsigned long long bh = (unsigned long long)blockIdx.y;
  const unsigned long long qh = bh % q_heads;
  const unsigned long long b = bh / q_heads;
  if (b >= batch) {
    return;
  }
  const unsigned long long kvh = qh / group;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const unsigned long long qi = (unsigned long long)blockIdx.x * 8ULL + (unsigned long long)warp;
  const bool valid_q = (qi < q_seq);

  const unsigned long long total_seq =
      (dev_len != nullptr) ? (unsigned long long)dev_len[b] : total_seq_arg;
  const long long offset =
      (dev_len != nullptr)
          ? (long long)total_seq - (long long)q_seq
          : (offsets != nullptr ? offsets[b] : default_offset);
  const long long pad_limit = (pad_limits != nullptr) ? pad_limits[b] : -1LL;

  // Compute exact attended key range [row_begin, row_end) for this warp's query.
  unsigned long long row_begin = 0ULL;
  unsigned long long row_end = total_seq;
  if (valid_q) {
    const long long position = (long long)qi + offset;
    if (pad_limit >= 0) {
      row_end = min(row_end, (unsigned long long)pad_limit);
    }
    if (window_left >= 0 || window_right >= 0) {
      if (window_left >= 0 && position > window_left) {
        row_begin = min(row_end, (unsigned long long)(position - window_left));
      }
      const long long right = is_causal ? 0LL : window_right;
      if (right >= 0 && row_end > 0 && position < (long long)(row_end - 1ULL) - right) {
        row_end = (unsigned long long)max(0LL, position + right + 1LL);
        row_begin = min(row_begin, row_end);
      }
    } else if (is_causal) {
      if (position < 0) {
        row_end = 0ULL;
      } else if ((unsigned long long)position + 1ULL < row_end) {
        row_end = (unsigned long long)position + 1ULL;
      }
    }
    if (row_begin > row_end) {
      row_begin = row_end;
    }
  } else {
    row_end = 0ULL;
  }

  // Union [cta_begin, cta_end) across the 8 warps so causal upper triangles and
  // out-of-window tiles are skipped completely with zero barrier divergence.
  __shared__ unsigned long long sh_beg[8];
  __shared__ unsigned long long sh_end[8];
  __shared__ unsigned long long cta_bounds[2];
  if (lane == 0) {
    sh_beg[warp] = (valid_q && row_begin < row_end) ? row_begin : total_seq;
    sh_end[warp] = (valid_q && row_begin < row_end) ? row_end : 0ULL;
  }
  __syncthreads();
  if (tid == 0) {
    unsigned long long cb = total_seq;
    unsigned long long ce = 0ULL;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (sh_beg[w] < cb) cb = sh_beg[w];
      if (sh_end[w] > ce) ce = sh_end[w];
    }
    if (cb < ce) {
      cta_bounds[0] = cb;
      cta_bounds[1] = ce;
    } else {
      cta_bounds[0] = 0ULL;
      cta_bounds[1] = 0ULL;
    }
  }
  __syncthreads();
  const unsigned long long cta_begin = cta_bounds[0];
  const unsigned long long cta_end = cta_bounds[1];

  // Load this warp's query vector once into registers, folding sqrt_scale.
  const unsigned long long qoff = q_is_3d
      ? (b * q_seq + qi) * (q_heads * head_size) + qh * head_size
      : ((b * q_heads + qh) * q_seq + qi) * head_size;
  float q_reg[PER_LANE];
  float o_reg[PER_LANE];
  unsigned int exceptional[PER_LANE];
  float min_inf_logit[PER_LANE];
  #pragma unroll
  for (int r = 0; r < PER_LANE; ++r) {
    const unsigned long long p = (unsigned long long)lane + (unsigned long long)r * 32ULL;
    q_reg[r] = (valid_q && p < head_size)
        ? (load_float(q, qoff + p, dtype) * sqrt_scale)
        : 0.0f;
    o_reg[r] = 0.0f;
    if (PRESERVE_LIVE_NONFINITE) {
      exceptional[r] = 0;
      min_inf_logit[r] = -NEG_INF;
    }
  }
  float m_i = NEG_INF;
  float l_i = 0.0f;
  bool row_has_nan = false;

  __shared__ float k_sh[BC][SMEM_STRIDE];
  __shared__ float v_sh[BC][SMEM_STRIDE];

  const unsigned long long kv_base = (b * kv_heads + kvh) * cap * head_size;
  const unsigned long long v_base = (b * kv_heads + kvh) * cap * v_head_size;

  for (unsigned long long tile_j = cta_begin; tile_j < cta_end; tile_j += (unsigned long long)BC) {
    const int tile_len = (int)min((unsigned long long)BC, cta_end - tile_j);

    // Coalesced cooperative load of BC rows of K (scaled by sqrt_scale) and V.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int kj = warp + pass * 8;
      if (kj < tile_len) {
        const unsigned long long j = tile_j + (unsigned long long)kj;
        // The special profile has exactly one query row. Only load its
        // visible tile keys; the CTA range already excludes the inactive tail.
        const bool visible = !PRESERVE_LIVE_NONFINITE ||
            mask_bias(mask, mask_kind, mask_rank, md0, md1, md2, md3,
                      b, qh, 0, j, total_seq) != NEG_INF;
        const unsigned long long koff = kv_base + j * head_size;
        const unsigned long long voff = v_base + j * v_head_size;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) {
          const unsigned long long p = (unsigned long long)lane + (unsigned long long)r * 32ULL;
          k_sh[kj][p] = (visible && p < head_size)
              ? (load_float(key, koff + p, kv_dtype) * sqrt_scale)
              : 0.0f;
          v_sh[kj][p] = (visible && p < v_head_size)
              ? load_float(value, voff + p, kv_dtype)
              : 0.0f;
        }
      }
    }
    __syncthreads();

    if (valid_q && row_begin < row_end &&
        tile_j < row_end && tile_j + (unsigned long long)tile_len > row_begin) {
      float my_s = NEG_INF;
      for (int kj = 0; kj < tile_len; ++kj) {
        float partial = 0.0f;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) {
          partial = fmaf(q_reg[r], k_sh[kj][lane + r * 32], partial);
        }
        partial += __shfl_xor_sync(0xffffffffu, partial, 16);
        partial += __shfl_xor_sync(0xffffffffu, partial, 8);
        partial += __shfl_xor_sync(0xffffffffu, partial, 4);
        partial += __shfl_xor_sync(0xffffffffu, partial, 2);
        partial += __shfl_xor_sync(0xffffffffu, partial, 1);
        if (lane == kj) {
          my_s = partial;
        }
      }

      // 16-lane parallel softcap + causal/window/pad + attention mask.
      bool visible = false;
      if (lane < tile_len) {
        const unsigned long long j = tile_j + (unsigned long long)lane;
        if (j < row_begin || j >= row_end) {
          my_s = NEG_INF;
        } else {
          if (softcap != 0.0f) {
            my_s = softcap * tanhf(my_s / softcap);
          }
          const float bias = mask_bias(mask, mask_kind, mask_rank, md0, md1, md2, md3,
                                       b, qh, qi, j, total_seq);
          visible = bias != NEG_INF;
          my_s = PRESERVE_LIVE_NONFINITE && !visible ? NEG_INF : my_s + bias;
        }
      }

      if (PRESERVE_LIVE_NONFINITE) {
        const unsigned int visible_keys = __ballot_sync(0xffffffffu, visible);
        for (int kj = 0; kj < tile_len; ++kj) {
          if ((visible_keys & (1u << kj)) == 0) continue;
          const float logit = __shfl_sync(0xffffffffu, my_s, kj);
          #pragma unroll
          for (int r = 0; r < PER_LANE; ++r) {
            const float vv = v_sh[kj][lane + r * 32];
            if (isnan(vv)) {
              exceptional[r] |= 1u;
            } else if (isinf(vv)) {
              exceptional[r] |= vv > 0.0f ? 2u : 4u;
              min_inf_logit[r] = fminf(min_inf_logit[r], logit);
            }
          }
        }
      }

      // Preserve NaN logit propagation identically to the un-tiled softmax path
      // (`fmaxf` and `my_s > NEG_INF` would otherwise treat NaN as masked).
      if (__any_sync(0xffffffffu, lane < tile_len && isnan(my_s))) {
        row_has_nan = true;
      }

      // Warp-parallel online softmax max reduction across all 16 tile keys.
      float tile_m = my_s;
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 16));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 8));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 4));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));

      if (!row_has_nan && tile_m > NEG_INF) {
        const float new_m = fmaxf(m_i, tile_m);
        const float rescale = (m_i > NEG_INF) ? expf(m_i - new_m) : 0.0f;
        const float my_p = (lane < tile_len && my_s > NEG_INF) ? expf(my_s - new_m) : 0.0f;
        float tile_l = my_p;
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 16);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 8);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 4);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 2);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 1);

        const float new_l = l_i * rescale + tile_l;
        const float inv_new_l = (new_l > 0.0f) ? (1.0f / new_l) : 0.0f;
        // Maintain a half-scaled normalized running output (0.5 * E[V]) so
        // convex-combination weights sum to ~0.5 and 1-ULP rounding on FLT_MAX
        // tiles cannot overflow intermediate sums before later tiles dilute them.
        const float o_scale = (l_i * rescale) * inv_new_l;
        #pragma unroll
        for (int r = 0; r < PER_LANE; ++r) {
          o_reg[r] *= o_scale;
        }
        l_i = new_l;
        m_i = new_m;

        const float half_inv_new_l = 0.5f * inv_new_l;
        for (int kj = 0; kj < tile_len; ++kj) {
          const float p_kj = __shfl_sync(0xffffffffu, my_p, kj) * half_inv_new_l;
          if (p_kj != 0.0f) {
            #pragma unroll
            for (int r = 0; r < PER_LANE; ++r) {
              const float vv = v_sh[kj][lane + r * 32];
              if (!PRESERVE_LIVE_NONFINITE || isfinite(vv)) {
                o_reg[r] = fmaf(p_kj, vv, o_reg[r]);
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const unsigned long long ybase = out_is_3d
        ? (b * q_seq + qi) * (q_heads * v_head_size) + qh * v_head_size
        : ((b * q_heads + qh) * q_seq + qi) * v_head_size;
    const float nan_val = __int_as_float(0x7fc00000);
    const float half_flt_max = 0.5f * 3.4028234663852886e38f;
    #pragma unroll
    for (int r = 0; r < PER_LANE; ++r) {
      const unsigned long long c = (unsigned long long)lane + (unsigned long long)r * 32ULL;
      if (c < v_head_size) {
        float out_v;
        if (row_has_nan || (PRESERVE_LIVE_NONFINITE && isnan(l_i))) {
          out_v = nan_val;
        } else if (PRESERVE_LIVE_NONFINITE && exceptional[r] != 0u) {
          // Defer infinities until the final normalization. A later tile can
          // drive a previously nonzero weight to zero, and the half-scaled
          // online accumulator is not the final probability. The smallest
          // visible infinite-value logit suffices to detect any zero weight.
          const float p = l_i > 0.0f
              ? expf(min_inf_logit[r] - m_i) * (1.0f / l_i)
              : 0.0f;
          if ((exceptional[r] & 1u) || exceptional[r] == 6u || !(p > 0.0f)) {
            out_v = nan_val;
          } else {
            out_v = exceptional[r] == 2u ? -NEG_INF : NEG_INF;
          }
        } else if (isfinite(o_reg[r]) && fabsf(o_reg[r]) > half_flt_max) {
          out_v = copysignf(3.4028234663852886e38f, o_reg[r]);
        } else {
          out_v = o_reg[r] * 2.0f;
        }
        store_float(y, ybase + c, out_v, dtype);
      }
    }
  }
}

#define WARP_FLASH_ENTRY(name, max_d, preserve_live_nonfinite)                       \
extern "C" __global__ void name(                                                    \
    const void* q, const void* key, const void* value, const void* mask, void* y,     \
    const long long* offsets, const long long* pad_limits, long long default_offset,  \
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,  \
    unsigned long long kv_heads, unsigned long long total_seq_arg,                    \
    unsigned long long cap, unsigned long long head_size,                            \
    unsigned long long v_head_size, unsigned long long group,                        \
    int dtype, int kv_dtype, int q_is_3d, int out_is_3d, int is_causal,                 \
    float sqrt_scale, float softcap, int mask_kind, int mask_rank,                    \
    unsigned long long md0, unsigned long long md1,                                   \
    unsigned long long md2, unsigned long long md3,                                   \
    const int* dev_len, long long window_left, long long window_right) {              \
  attention_flash_prefill_impl<max_d, preserve_live_nonfinite>(                      \
      q, key, value, mask, y, offsets, pad_limits, default_offset,                     \
      batch, q_heads, q_seq, kv_heads, total_seq_arg, cap,                             \
      head_size, v_head_size, group, dtype, kv_dtype, q_is_3d, out_is_3d, is_causal,    \
      sqrt_scale, softcap, mask_kind, mask_rank, md0, md1, md2, md3,                   \
      dev_len, window_left, window_right);                                            \
}

WARP_FLASH_ENTRY(attention_flash_prefill_d128, 128, false)
WARP_FLASH_ENTRY(attention_flash_prefill_d256, 256, false)
WARP_FLASH_ENTRY(attention_flash_singleton_d128, 128, true)
WARP_FLASH_ENTRY(attention_flash_singleton_d256, 256, true)
#undef WARP_FLASH_ENTRY

// Register-tiled FlashAttention-2 prefill. One CTA covers NCOLS = 8*CPW
// queries of one (batch, head). While scoring, each lane owns two keys of a
// TP_NB-key tile and each warp CPW queries, so every shared-memory read feeds
// a block of FMAs instead of a cross-lane reduction; while accumulating, each
// lane owns D/32 value columns. K is streamed in TP_KC-wide chunks and V in
// VC-key chunks through one shared buffer, so head dims up to 512 fit. The
// semantics match attention_flash_prefill_impl (split sqrt scale, softcap,
// masks, windows, NaN rows, half-scaled normalized output); only the f32
// summation order differs.
#define TP_NB 64
#define TP_KC 64
#define TP_THREADS 256
#define TP_KV_FLOATS (TP_NB * (TP_KC + 4))

template <int D, int CPW, bool SKIP_ZERO>
__device__ __forceinline__ void tp_accumulate_values(
    float (&acc)[CPW][D / 32], const float* p_rows, const float* v_rows, int keys, int lane) {
  constexpr int PS = TP_NB + 4;
  constexpr int VS = D + 4;
  constexpr int VPL = D / 32;
  for (int k4 = 0; k4 < keys; k4 += 4) {
    float4 pv[CPW];
    #pragma unroll
    for (int r = 0; r < CPW; ++r) {
      pv[r] = *(const float4*)(p_rows + r * PS + k4);
    }
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const float* vrow = v_rows + (k4 + kk) * VS;
      float vv[VPL];
      if (D == 64) {
        const float2 v2 = *(const float2*)(vrow + lane * 2);
        vv[0] = v2.x;
        vv[1] = v2.y;
      } else {
        #pragma unroll
        for (int j = 0; j < D / 128; ++j) {
          const float4 v4 = *(const float4*)(vrow + lane * 4 + 128 * j);
          vv[4 * j] = v4.x;
          vv[4 * j + 1] = v4.y;
          vv[4 * j + 2] = v4.z;
          vv[4 * j + 3] = v4.w;
        }
      }
      #pragma unroll
      for (int r = 0; r < CPW; ++r) {
        const float p = kk == 0 ? pv[r].x : kk == 1 ? pv[r].y : kk == 2 ? pv[r].z : pv[r].w;
        if (SKIP_ZERO && p == 0.0f) {
          continue;
        }
        #pragma unroll
        for (int c = 0; c < VPL; ++c) {
          acc[r][c] = fmaf(p, vv[c], acc[r][c]);
        }
      }
    }
  }
}

template <int D, int CPW>
__device__ __forceinline__ void attention_tiled_prefill_impl(
    const void* q, const void* key, const void* value,
    const void* mask, void* y,
    const long long* offsets, const long long* pad_limits, long long default_offset,
    unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,
    unsigned long long kv_heads, unsigned long long total_seq_arg,
    unsigned long long cap,
    unsigned long long head_size, unsigned long long v_head_size,
    unsigned long long group,
    int dtype, int kv_dtype, int q_is_3d, int out_is_3d, int is_causal,
    float sqrt_scale, float softcap,
    int mask_kind, int mask_rank,
    unsigned long long md0, unsigned long long md1,
    unsigned long long md2, unsigned long long md3,
    const int* dev_len,
    long long window_left, long long window_right) {
  constexpr int NCOLS = 8 * CPW;
  constexpr int QS = D + 4;
  constexpr int KS = TP_KC + 4;
  constexpr int VS = D + 4;
  constexpr int PS = TP_NB + 4;
  constexpr int VC = (TP_NB * TP_KC) / D;
  constexpr int VPL = D / 32;
  static_assert(VC % 4 == 0 && VC <= TP_NB && VC * VS <= TP_KV_FLOATS, "V chunk must fit the K buffer");

  extern __shared__ __align__(16) float tp_smem[];
  float* q_sh = tp_smem;
  float* kv_sh = q_sh + NCOLS * QS;
  float* p_sh = kv_sh + TP_KV_FLOATS;
  unsigned long long* range_sh = (unsigned long long*)(p_sh + NCOLS * PS);
  unsigned long long* cta_bounds = range_sh + 2 * NCOLS;

  const unsigned long long bh = (unsigned long long)blockIdx.y;
  const unsigned long long qh = bh % q_heads;
  const unsigned long long b = bh / q_heads;
  if (b >= batch) {
    return;
  }
  const unsigned long long kvh = qh / group;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  // Later query tiles attend more causal keys; launch them first.
  const unsigned long long q0 =
      (unsigned long long)(gridDim.x - 1U - blockIdx.x) * (unsigned long long)NCOLS;

  const unsigned long long total_seq =
      (dev_len != nullptr) ? (unsigned long long)dev_len[b] : total_seq_arg;
  const long long offset =
      (dev_len != nullptr)
          ? (long long)total_seq - (long long)q_seq
          : (offsets != nullptr ? offsets[b] : default_offset);
  const long long pad_limit = (pad_limits != nullptr) ? pad_limits[b] : -1LL;

  if (tid < NCOLS) {
    const unsigned long long qi = q0 + (unsigned long long)tid;
    unsigned long long row_begin = 0ULL;
    unsigned long long row_end = total_seq;
    if (qi < q_seq) {
      const long long position = (long long)qi + offset;
      if (pad_limit >= 0) {
        row_end = min(row_end, (unsigned long long)pad_limit);
      }
      if (window_left >= 0 || window_right >= 0) {
        if (window_left >= 0 && position > window_left) {
          row_begin = min(row_end, (unsigned long long)(position - window_left));
        }
        const long long right = is_causal ? 0LL : window_right;
        if (right >= 0 && row_end > 0 && position < (long long)(row_end - 1ULL) - right) {
          row_end = (unsigned long long)max(0LL, position + right + 1LL);
          row_begin = min(row_begin, row_end);
        }
      } else if (is_causal) {
        if (position < 0) {
          row_end = 0ULL;
        } else if ((unsigned long long)position + 1ULL < row_end) {
          row_end = (unsigned long long)position + 1ULL;
        }
      }
      if (row_begin > row_end) {
        row_begin = row_end;
      }
    } else {
      row_begin = 0ULL;
      row_end = 0ULL;
    }
    range_sh[2 * tid] = row_begin;
    range_sh[2 * tid + 1] = row_end;
  }
  __syncthreads();
  if (tid == 0) {
    unsigned long long cb = total_seq;
    unsigned long long ce = 0ULL;
    for (int r = 0; r < NCOLS; ++r) {
      const unsigned long long rb = range_sh[2 * r];
      const unsigned long long re = range_sh[2 * r + 1];
      if (rb < re) {
        cb = min(cb, rb);
        ce = max(ce, re);
      }
    }
    cta_bounds[0] = (cb < ce) ? cb : 0ULL;
    cta_bounds[1] = (cb < ce) ? ce : 0ULL;
  }

  // Q rows, pre-scaled and zero-padded to D.
  for (int e = tid; e < NCOLS * D; e += TP_THREADS) {
    const int row = e / D;
    const int d = e % D;
    const unsigned long long qi = q0 + (unsigned long long)row;
    float v = 0.0f;
    if (qi < q_seq && (unsigned long long)d < head_size) {
      const unsigned long long qoff = q_is_3d
          ? (b * q_seq + qi) * (q_heads * head_size) + qh * head_size
          : ((b * q_heads + qh) * q_seq + qi) * head_size;
      v = load_float(q, qoff + (unsigned long long)d, dtype) * sqrt_scale;
    }
    q_sh[row * QS + d] = v;
  }
  __syncthreads();
  const unsigned long long cta_begin = cta_bounds[0];
  const unsigned long long cta_end = cta_bounds[1];

  float acc[CPW][VPL];
  float m_i[CPW];
  float l_i[CPW];
  unsigned int nan_rows = 0U;
  #pragma unroll
  for (int r = 0; r < CPW; ++r) {
    m_i[r] = NEG_INF;
    l_i[r] = 0.0f;
    #pragma unroll
    for (int c = 0; c < VPL; ++c) {
      acc[r][c] = 0.0f;
    }
  }

  const unsigned long long kv_base = (b * kv_heads + kvh) * cap * head_size;
  const unsigned long long v_base = (b * kv_heads + kvh) * cap * v_head_size;
  const int k_chunks = (int)((head_size + TP_KC - 1) / TP_KC);
  float* p_rows = p_sh + warp * CPW * PS;
  const float* q_rows = q_sh + warp * CPW * QS;

  for (unsigned long long tile = cta_begin; tile < cta_end; tile += (unsigned long long)TP_NB) {
    const int tile_len = (int)min((unsigned long long)TP_NB, cta_end - tile);

    float s[CPW][2];
    #pragma unroll
    for (int r = 0; r < CPW; ++r) {
      s[r][0] = 0.0f;
      s[r][1] = 0.0f;
    }
    for (int kc = 0; kc < k_chunks; ++kc) {
      __syncthreads();
      #pragma unroll 4
      for (int i = 0; i < (TP_NB * TP_KC) / TP_THREADS; ++i) {
        const int e = tid + i * TP_THREADS;
        const int kj = e / TP_KC;
        const unsigned long long dim = (unsigned long long)(kc * TP_KC + e % TP_KC);
        float v = 0.0f;
        if (kj < tile_len && dim < head_size) {
          v = load_float(key, kv_base + (tile + (unsigned long long)kj) * head_size + dim, kv_dtype) *
              sqrt_scale;
        }
        kv_sh[kj * KS + e % TP_KC] = v;
      }
      __syncthreads();
      const float* k0 = kv_sh + lane * KS;
      const float* k1 = kv_sh + (lane + 32) * KS;
      const float* qc = q_rows + kc * TP_KC;
      #pragma unroll 4
      for (int d = 0; d < TP_KC; d += 4) {
        const float4 a = *(const float4*)(k0 + d);
        const float4 c = *(const float4*)(k1 + d);
        #pragma unroll
        for (int r = 0; r < CPW; ++r) {
          const float4 qv = *(const float4*)(qc + r * QS + d);
          s[r][0] = fmaf(qv.x, a.x, s[r][0]);
          s[r][0] = fmaf(qv.y, a.y, s[r][0]);
          s[r][0] = fmaf(qv.z, a.z, s[r][0]);
          s[r][0] = fmaf(qv.w, a.w, s[r][0]);
          s[r][1] = fmaf(qv.x, c.x, s[r][1]);
          s[r][1] = fmaf(qv.y, c.y, s[r][1]);
          s[r][1] = fmaf(qv.z, c.z, s[r][1]);
          s[r][1] = fmaf(qv.w, c.w, s[r][1]);
        }
      }
    }

    // Online softmax per query row; P is stored pre-multiplied by 0.5/l.
    #pragma unroll
    for (int r = 0; r < CPW; ++r) {
      const int row = warp * CPW + r;
      const unsigned long long qi = q0 + (unsigned long long)row;
      const unsigned long long rb = range_sh[2 * row];
      const unsigned long long re = range_sh[2 * row + 1];
      float v[2];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const unsigned long long j = tile + (unsigned long long)(lane + 32 * h);
        float x = s[r][h];
        if (j < rb || j >= re) {
          x = NEG_INF;
        } else {
          if (softcap != 0.0f) {
            x = softcap * tanhf(x / softcap);
          }
          x += mask_bias(mask, mask_kind, mask_rank, md0, md1, md2, md3, b, qh, qi, j, total_seq);
        }
        v[h] = x;
      }
      if (__any_sync(0xffffffffu, isnan(v[0]) || isnan(v[1]))) {
        nan_rows |= 1U << r;
      }
      float tile_m = fmaxf(v[0], v[1]);
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 16));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 8));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 4));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
      tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));
      float p0 = 0.0f;
      float p1 = 0.0f;
      if (((nan_rows >> r) & 1U) == 0U && tile_m > NEG_INF) {
        const float new_m = fmaxf(m_i[r], tile_m);
        const float rescale = (m_i[r] > NEG_INF) ? expf(m_i[r] - new_m) : 0.0f;
        p0 = (v[0] > NEG_INF) ? expf(v[0] - new_m) : 0.0f;
        p1 = (v[1] > NEG_INF) ? expf(v[1] - new_m) : 0.0f;
        float tile_l = p0 + p1;
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 16);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 8);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 4);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 2);
        tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 1);
        const float new_l = l_i[r] * rescale + tile_l;
        const float inv_new_l = (new_l > 0.0f) ? (1.0f / new_l) : 0.0f;
        // Half-scaled normalized running output, as in the warp-per-row kernel.
        const float o_scale = (l_i[r] * rescale) * inv_new_l;
        #pragma unroll
        for (int c = 0; c < VPL; ++c) {
          acc[r][c] *= o_scale;
        }
        l_i[r] = new_l;
        m_i[r] = new_m;
        const float half_inv = 0.5f * inv_new_l;
        p0 *= half_inv;
        p1 *= half_inv;
      }
      p_rows[r * PS + lane] = p0;
      p_rows[r * PS + lane + 32] = p1;
    }

    for (int vc = 0; vc * VC < tile_len; ++vc) {
      __syncthreads();
      bool non_finite = false;
      #pragma unroll 4
      for (int i = 0; i < (VC * D) / TP_THREADS; ++i) {
        const int e = tid + i * TP_THREADS;
        const int kj = e / D;
        const int d = e % D;
        const int key_in_tile = vc * VC + kj;
        float v = 0.0f;
        if (key_in_tile < tile_len && (unsigned long long)d < v_head_size) {
          v = load_float(value,
                         v_base + (tile + (unsigned long long)key_in_tile) * v_head_size +
                             (unsigned long long)d,
                         kv_dtype);
          non_finite |= !isfinite(v);
        }
        kv_sh[kj * VS + d] = v;
      }
      // A key whose weight is exactly zero when its tile is accumulated
      // contributes nothing, so an infinite or NaN value behind it cannot turn
      // the product into NaN. Like the warp-per-row kernel, whether an early
      // key's weight has underflowed depends on the tile boundary.
      const bool skip_zero = __syncthreads_or(non_finite) != 0;
      if (skip_zero) {
        tp_accumulate_values<D, CPW, true>(acc, p_rows + vc * VC, kv_sh, VC, lane);
      } else {
        tp_accumulate_values<D, CPW, false>(acc, p_rows + vc * VC, kv_sh, VC, lane);
      }
    }
  }

  const float nan_val = __int_as_float(0x7fc00000);
  const float half_flt_max = 0.5f * 3.4028234663852886e38f;
  #pragma unroll
  for (int r = 0; r < CPW; ++r) {
    const unsigned long long qi = q0 + (unsigned long long)(warp * CPW + r);
    if (qi >= q_seq) {
      continue;
    }
    const unsigned long long ybase = out_is_3d
        ? (b * q_seq + qi) * (q_heads * v_head_size) + qh * v_head_size
        : ((b * q_heads + qh) * q_seq + qi) * v_head_size;
    #pragma unroll
    for (int c = 0; c < VPL; ++c) {
      const unsigned long long col = (D == 64)
          ? (unsigned long long)(lane * 2 + c)
          : (unsigned long long)(lane * 4 + 128 * (c / 4) + (c % 4));
      if (col < v_head_size) {
        float out_v;
        if ((nan_rows >> r) & 1U) {
          out_v = nan_val;
        } else if (isfinite(acc[r][c]) && fabsf(acc[r][c]) > half_flt_max) {
          out_v = copysignf(3.4028234663852886e38f, acc[r][c]);
        } else {
          out_v = acc[r][c] * 2.0f;
        }
        store_float(y, ybase + col, out_v, dtype);
      }
    }
  }
}

#define ATTENTION_TILED_PREFILL_ENTRY(NAME, D, CPW)                                         \
  extern "C" __global__ void __launch_bounds__(TP_THREADS, 1) NAME(                        \
      const void* q, const void* key, const void* value, const void* mask, void* y,        \
      const long long* offsets, const long long* pad_limits, long long default_offset,     \
      unsigned long long batch, unsigned long long q_heads, unsigned long long q_seq,      \
      unsigned long long kv_heads, unsigned long long total_seq_arg,                       \
      unsigned long long cap, unsigned long long head_size,                                \
      unsigned long long v_head_size, unsigned long long group, int dtype, int kv_dtype,  \
      int q_is_3d,                                                                      \
      int out_is_3d, int is_causal, float sqrt_scale, float softcap, int mask_kind,        \
      int mask_rank, unsigned long long md0, unsigned long long md1,                       \
      unsigned long long md2, unsigned long long md3, const int* dev_len,                  \
      long long window_left, long long window_right) {                                     \
    attention_tiled_prefill_impl<D, CPW>(                                                  \
        q, key, value, mask, y, offsets, pad_limits, default_offset, batch, q_heads,       \
        q_seq, kv_heads, total_seq_arg, cap, head_size, v_head_size, group, dtype, kv_dtype, \
        q_is_3d, out_is_3d, is_causal, sqrt_scale, softcap, mask_kind, mask_rank, md0,     \
        md1, md2, md3, dev_len, window_left, window_right);                                \
  }

ATTENTION_TILED_PREFILL_ENTRY(attention_tiled_prefill_d64, 64, 8)
ATTENTION_TILED_PREFILL_ENTRY(attention_tiled_prefill_d128, 128, 8)
ATTENTION_TILED_PREFILL_ENTRY(attention_tiled_prefill_d256, 256, 4)
ATTENTION_TILED_PREFILL_ENTRY(attention_tiled_prefill_d512, 512, 2)
