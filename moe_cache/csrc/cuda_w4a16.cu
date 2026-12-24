// Fused CUDA W4A16 (group_size=32) SwiGLU GEMV for B=1 decode.
//
// Computes, for one token x[d_model] and E <= 16 L1-resident experts:
//
//     act_e = silu(gate_e @ x) * (up_e @ x)          (kernel 1)
//     out   = sum_e w_e * (down_e @ act_e)           (kernel 2)
//
// directly from the packed int4 payloads in the L1 VRAM slots.  No BF16
// dequantised weight tensor is ever materialised: the old path wrote and read
// 2x the byte count of the weights and paid a second kernel launch per GEMV.
//
// Payload layout per expert (same as moe_cache.quantization):
//   [packed gate][packed up][packed down][gate bf16 scales][up scales][down scales]
// Nibbles: element 2j = low nibble, 2j+1 = high nibble, stored biased by +8.
//
// Build: nvcc -O3 -std=c++17 -shared -arch=sm_120 -cudart static

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "decode_planner.h"

#if defined(_MSC_VER)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define MOE_MAX_EXPERTS 16
#define MOE_MAX_BWD_EXPERTS 64

struct MoePtrPack {
    const uint8_t* packed[MOE_MAX_EXPERTS];
    const uint16_t* scales[MOE_MAX_EXPERTS];
    float weights[MOE_MAX_EXPERTS];
    int n;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Reference dequantisation produces bf16 weights: w = bf16(q * bf16_scale).
// Reproducing that grid (instead of keeping the exact float32 product) is what
// makes the fused kernel greedy-equivalent to the dequant+bmm path.
__device__ __forceinline__ float bf16_weight(int q, float scale) {
    return bf16_round(static_cast<float>(q) * scale);
}

// One projection row: each lane owns a contiguous chunk of ``chunk`` weights
// (cols / 32) so a warp covers the whole row.  Scale groups are 32 wide, which
// is 16 packed bytes; every 8-element step stays inside one group because
// chunk is a multiple of 8 (enforced on the host).
__device__ __forceinline__ float row_dot_int4(
    const uint8_t* __restrict__ row,
    const uint16_t* __restrict__ srow,
    const float* __restrict__ x,
    int chunk) {
    const int lane = threadIdx.x & 31;
    const uint8_t* p = row + lane * (chunk / 2);
    const int base = lane * chunk;
    float acc = 0.0f;
    for (int k = 0; k < chunk; k += 8) {
        const uint32_t word = *reinterpret_cast<const uint32_t*>(p + k / 2);
        const float scale = __bfloat162float(__ushort_as_bfloat16(srow[(base + k) >> 5]));
        float partial = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
            const float lo = bf16_weight(static_cast<int>(byte & 0x0Fu) - 8, scale);
            const float hi = bf16_weight(static_cast<int>(byte >> 4) - 8, scale);
            partial = fmaf(lo, x[base + k + 2 * b], partial);
            partial = fmaf(hi, x[base + k + 2 * b + 1], partial);
        }
        acc += partial;
    }
    return warp_sum(acc);
}

// Kernel 1: gate/up for every (expert, row).  8 warps per block, one row/warp.
__global__ void w4a16_act_kernel(
    MoePtrPack pack,
    const __nv_bfloat16* __restrict__ x_bf,
    int d_model,
    int d_ff,
    __nv_bfloat16* __restrict__ act) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long row_index =
        static_cast<long long>(blockIdx.x) * 8 + warp;
    const long long total = static_cast<long long>(pack.n) * d_ff;
    if (row_index >= total) return;

    const int e = static_cast<int>(row_index / d_ff);
    const int r = static_cast<int>(row_index % d_ff);
    const long long packed_per = static_cast<long long>(d_ff) * d_model / 2;
    const long long scales_per = static_cast<long long>(d_ff) * d_model / 32;

    // x is only 8 KB; each block stages it once in shared memory.
    const uint8_t* gate = pack.packed[e];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = pack.scales[e] + r * (d_model / 32);
    const uint16_t* su = sg + scales_per;

    const int chunk = d_model / 32;
    extern __shared__ float smem[];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        smem[i] = __bfloat162float(x_bf[i]);
    }
    __syncthreads();
    const uint8_t* row = gate + static_cast<long long>(r) * (d_model / 2);
    const uint8_t* rowu = up + static_cast<long long>(r) * (d_model / 2);
    float g = row_dot_int4(row, sg, smem, chunk);
    float u = row_dot_int4(rowu, su, smem, chunk);
    if (lane == 0) {
        float gb = bf16_round(g);
        float ub = bf16_round(u);
        float silu = bf16_round(gb / (1.0f + expf(-gb)));
        act[row_index] = __float2bfloat16(bf16_round(silu * ub));
    }
}

// Kernel 2: down projection + weighted canonical-order sum into out[d_model].
__global__ void w4a16_down_kernel(
    MoePtrPack pack,
    const __nv_bfloat16* __restrict__ act,
    int d_model,
    int d_ff,
    float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    if (row >= d_model) return;

    const long long packed_per = static_cast<long long>(d_ff) * d_model / 2;
    const long long scales_per = static_cast<long long>(d_ff) * d_model / 32;
    const int chunk = d_ff / 32;

    float total = 0.0f;
    extern __shared__ float smem[];
    for (int e = 0; e < pack.n; ++e) {
        const uint8_t* down = pack.packed[e] + 2 * packed_per;
        const uint16_t* sd = pack.scales[e] + 2 * scales_per +
                             static_cast<long long>(row) * (d_ff / 32);
        const uint8_t* prow = down + static_cast<long long>(row) * (d_ff / 2);
        const __nv_bfloat16* a = act + static_cast<long long>(e) * d_ff;
        for (int i = threadIdx.x; i < d_ff; i += blockDim.x) {
            smem[i] = __bfloat162float(a[i]);
        }
        __syncthreads();
        float d = row_dot_int4(prow, sd, smem, chunk);
        if (lane == 0) {
            // Match the reference's elementwise bf16 chain:
            // y = bf16(bmm), y = bf16(y * bf16_weight), out = bf16(out + y).
            const float w = bf16_round(pack.weights[e]);
            total = bf16_round(total + bf16_round(w * bf16_round(d)));
        }
        __syncthreads();
    }
    if (lane == 0) out[row] = total;
}

EXPORT int moe_w4a16_swiglu_cuda(
    const void* x_bf16,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const float* weights,
    int n_experts,
    int d_ff,
    void* out_f32,
    void* act_bf16,
    void* stream_ptr) {
    if (x_bf16 == nullptr || out_f32 == nullptr || act_bf16 == nullptr) return 1;
    if (n_experts < 1 || n_experts > MOE_MAX_EXPERTS) return 2;
    if (d_model % 256 != 0 || d_ff % 256 != 0) return 3;
    if (packed_ptrs == nullptr || scale_ptrs == nullptr || weights == nullptr) return 4;

    MoePtrPack pack;
    pack.n = n_experts;
    for (int e = 0; e < n_experts; ++e) {
        pack.packed[e] = static_cast<const uint8_t*>(packed_ptrs[e]);
        pack.scales[e] = static_cast<const uint16_t*>(scale_ptrs[e]);
        pack.weights[e] = weights[e];
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int total_act = n_experts * d_ff;
    const int blocks_act = (total_act + 7) / 8;
    const int blocks_down = (d_model + 7) / 8;
    const size_t shared_bytes =
        static_cast<size_t>(d_model > d_ff ? d_model : d_ff) * sizeof(float);

    w4a16_act_kernel<<<blocks_act, 256, shared_bytes, stream>>>(
        pack,
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        d_model,
        d_ff,
        reinterpret_cast<__nv_bfloat16*>(act_bf16));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10000 + static_cast<int>(err);

    w4a16_down_kernel<<<blocks_down, 256, shared_bytes, stream>>>(
        pack,
        reinterpret_cast<const __nv_bfloat16*>(act_bf16),
        d_model,
        d_ff,
        reinterpret_cast<float*>(out_f32));
    err = cudaGetLastError();
    if (err != cudaSuccess) return 20000 + static_cast<int>(err);
    return 0;
}

// ---------------------------------------------------------------------------
// Fused W4A16 SwiGLU backward (VJP with respect to x only)
//
// For every token row t and its routed expert segment e:
//     g = gate_e @ x[t]            [d_ff]
//     u = up_e   @ x[t]            [d_ff]
//     dh = down_e^T @ grad[t]      [d_ff]
//     dg = dh * u * silu'(g)
//     du = dh * silu(g)
//     dx = gate_e^T @ dg + up_e^T @ du
//
// The packed (gate|up|down) slabs are read directly from L1/L2/L3; no BF16
// [E, 3, d_ff, d_model] weight tensor is ever materialised.
//
// Performance notes (v2):
//   * backward work is tiled by **expert segment**: up to ``BWD_BM`` tokens of
//     the same expert share one block, so every 1.77 MB expert slab read from
//     HBM serves up to ``BWD_BM`` tokens instead of one;
//   * no ``packed_at`` division/modulo exists in any inner loop.  A uint32
//     load carries 8 packed nibbles (columns are contiguous) and the scale
//     group is derived with a precomputed shift for power-of-two group sizes;
//   * ``dh`` maps a warp's lanes to the 8-column uint32 tiles of the
//     ``down^T`` row and reduces over ``j`` with fp32 accumulators, replacing
//     the old single-thread-per-row serial scan;
//   * ``dx`` uses the same coalesced 8-nibble layout for ``gate``/``up`` and
//     stages ``dg``/``du`` in shared memory once per (token, r-chunk);
//   * the ``j`` (dh) and ``r`` (dx) reduction dimensions are split across
//     blocks and accumulated with fp32 atomics, so the kernels scale past a
//     single block per token.
//
// A generic scalar fallback (analysed layout, arbitrary group_size) is kept
// for shapes that cannot use the 8-nibble path; it produces the same math.
// ---------------------------------------------------------------------------
#define BWD_BM 4
#define BWD_DX_CHUNK 128

struct BwdSegments {
    int starts[MOE_MAX_BWD_EXPERTS];
    int counts[MOE_MAX_BWD_EXPERTS];
    int n;
};

struct BwdPtrPack {
    const uint8_t* packed[MOE_MAX_BWD_EXPERTS];
    const uint16_t* scales[MOE_MAX_BWD_EXPERTS];
    int n;
};

// Per-segment LoRA factor pointers.  The arrays travel by value inside the
// kernel parameter block (device pointers must never be read through a host
// array address).  A null A or B means "frozen expert/projection".
struct LoraPairPack {
    const float* a[MOE_MAX_BWD_EXPERTS];
    const float* b[MOE_MAX_BWD_EXPERTS];
};

struct LoraPtrPack {
    const float* p[MOE_MAX_BWD_EXPERTS];
};

struct LoraGradPack {
    float* p[MOE_MAX_BWD_EXPERTS];
};

static LoraPtrPack pack_a_of(const LoraPairPack& pack, int chunk_n) {
    LoraPtrPack out;
    for (int i = 0; i < MOE_MAX_BWD_EXPERTS; ++i) {
        out.p[i] = i < chunk_n ? pack.a[i] : nullptr;
    }
    return out;
}

static LoraPtrPack pack_b_of(const LoraPairPack& pack, int chunk_n) {
    LoraPtrPack out;
    for (int i = 0; i < MOE_MAX_BWD_EXPERTS; ++i) {
        out.p[i] = i < chunk_n ? pack.b[i] : nullptr;
    }
    return out;
}

__device__ __forceinline__ int seg_for_token(int t, const BwdSegments& segs) {
    for (int s = 0; s < segs.n; ++s) {
        if (t >= segs.starts[s] && t < segs.starts[s] + segs.counts[s]) return s;
    }
    return -1;
}

// Map a compact segment tile index to (segment, first token, live count).
// ``BM`` tokens of the same expert share one block.  The loop is O(n_seg<=64)
// and runs once per block, never per element.
__device__ __forceinline__ bool tile_for_block(
    int tile,
    const BwdSegments& segs,
    int* seg_out,
    int* token0_out,
    int* count_out) {
    int acc = 0;
    for (int s = 0; s < segs.n; ++s) {
        const int tiles = (segs.counts[s] + BWD_BM - 1) / BWD_BM;
        if (tile < acc + tiles) {
            const int local = tile - acc;
            const int token0 = segs.starts[s] + local * BWD_BM;
            const int remaining =
                segs.starts[s] + segs.counts[s] - token0;
            *seg_out = s;
            *token0_out = token0;
            *count_out = remaining < BWD_BM ? remaining : BWD_BM;
            return true;
        }
        acc += tiles;
    }
    return false;
}

// Dequantise one packed element: row-major [rows, cols], group_size along cols.
__device__ __forceinline__ float packed_at(
    const uint8_t* __restrict__ p,
    const uint16_t* __restrict__ s,
    int row,
    int col,
    int cols,
    int group_size) {
    const long long idx = static_cast<long long>(row) * cols + col;
    const uint8_t byte = p[idx >> 1];
    const int nib = (idx & 1) ? (byte >> 4) : (byte & 0x0F);
    const long long scale_idx =
        static_cast<long long>(row) * (cols / group_size) + (col / group_size);
    const float scale = __bfloat162float(__ushort_as_bfloat16(s[scale_idx]));
    return bf16_weight(nib - 8, scale);
}

// ---------------------------------------------------------------------------
// 8-nibble fast path helpers (group_size % 8 == 0 and dims % 8 == 0)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int group_of(int col, int gs_shift, int group_size) {
    return gs_shift >= 0 ? (col >> gs_shift) : (col / group_size);
}

// 8 consecutive columns from one uint32: element ``e`` is nibble ``e`` from the
// LSB (element 2j low, 2j+1 high as stored by the quantiser).
__device__ __forceinline__ float word_weight(uint32_t word, int e, float scale) {
    return bf16_weight(static_cast<int>((word >> (4 * e)) & 0x0F) - 8, scale);
}

// Kernel 1: gate/up for a tile of BWD_BM same-expert tokens.
// 8 warps per block, one d_ff row per warp, lanes cover 8-column uint32 blocks.
__global__ void w4a16_bwd_gu_tiled_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    float* __restrict__ g_out,
    float* __restrict__ u_out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_model / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    const int total_x = nt * d_model;
    const float* xt = x + static_cast<long long>(token0) * d_model;
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        smem[i] = xt[i];
    }
    __syncthreads();

    const int half = d_model / 2;
    for (int r = warp; r < d_ff; r += 8) {
        float acc_g[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* rowg = gate + static_cast<long long>(r) * half;
        const uint8_t* rowu = up + static_cast<long long>(r) * half;
        const uint16_t* sgrow = sg + static_cast<long long>(r) * groups_row;
        const uint16_t* surow = su + static_cast<long long>(r) * groups_row;
        for (int c0 = lane * 8; c0 < d_model; c0 += 256) {
            const uint32_t wg = *reinterpret_cast<const uint32_t*>(rowg + (c0 >> 1));
            const uint32_t wu = *reinterpret_cast<const uint32_t*>(rowu + (c0 >> 1));
            const int grp = group_of(c0, gs_shift, group_size);
            const float sgc = __bfloat162float(__ushort_as_bfloat16(sgrow[grp]));
            const float suc = __bfloat162float(__ushort_as_bfloat16(surow[grp]));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gv = word_weight(wg, e, sgc);
                const float uv = word_weight(wu, e, suc);
#pragma unroll
                for (int t = 0; t < BWD_BM; ++t) {
                    if (t < nt) {
                        const float xv = smem[t * d_model + c0 + e];
                        acc_g[t] = fmaf(gv, xv, acc_g[t]);
                        acc_u[t] = fmaf(uv, xv, acc_u[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            if (t >= nt) continue;
            const float gsum = warp_sum(acc_g[t]);
            const float usum = warp_sum(acc_u[t]);
            if (lane == 0) {
                const long long off = static_cast<long long>(token0 + t) * d_ff + r;
                g_out[off] = gsum;
                u_out[off] = usum;
            }
        }
    }
}

// Kernel 2: dh = down^T @ grad.  Each thread owns an 8-column uint32 tile of
// one ``down`` row and accumulates over a ``j`` chunk; blocks split ``j`` and
// atomically add the fp32 partials.  One weight load serves BWD_BM tokens.
//
// Why not a warp reduction over ``j`` here?  ``down`` is stored transposed
// [d_model, d_ff], so lanes striding over ``j`` would each touch a different
// 256-byte row (fully uncoalesced).  Assigning *output* columns to threads and
// splitting ``j`` across blocks keeps every warp load coalesced and removes the
// need for a cross-lane reduction entirely.  (``warp_sum`` is used where the
// layout is row-major: the forward GEMV and the gate/up kernel below.)
__global__ void w4a16_bwd_dh_tiled_kernel(
    const float* __restrict__ grad,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    int chunk_j,
    float* __restrict__ dh_out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;
    const int r0 = 8 * (threadIdx.x + blockIdx.z * blockDim.x);
    if (r0 >= d_ff) return;

    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_ff / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;
    const int half = d_ff / 2;
    const int grp = group_of(r0, gs_shift, group_size);
    const int j0 = blockIdx.y * chunk_j;
    const int j1 = min(d_model, j0 + chunk_j);

    float acc[BWD_BM][8];
#pragma unroll
    for (int t = 0; t < BWD_BM; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;
    }

    const float* grad_t = grad + static_cast<long long>(token0) * d_model;
    for (int j = j0; j < j1; ++j) {
        const uint8_t* row = down + static_cast<long long>(j) * half;
        const uint32_t word = *reinterpret_cast<const uint32_t*>(row + (r0 >> 1));
        const float scale = __bfloat162float(
            __ushort_as_bfloat16(sd[static_cast<long long>(j) * groups_row + grp]));
        float gv[BWD_BM];
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            gv[t] = (t < nt) ? grad_t[t * d_model + j] : 0.0f;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float w = word_weight(word, e, scale);
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                acc[t][e] = fmaf(w, gv[t], acc[t][e]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BWD_BM; ++t) {
        if (t >= nt) continue;
        float* out_row = dh_out + static_cast<long long>(token0 + t) * d_ff + r0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            atomicAdd(out_row + e, acc[t][e]);
        }
    }
}

// Kernel 3: dg/du activation + dx = gate^T @ dg + up^T @ du.  Each thread owns
// an 8-column uint32 tile of the gate/up row, accumulates over a ``r`` chunk,
// and atomically adds the result.  ``dg``/``du`` are staged once per tile.
__global__ void w4a16_bwd_dx_tiled_kernel(
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    const float* __restrict__ dh_in,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    int chunk_r,
    int pre_transformed,
    float* __restrict__ dx_out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;
    // Threads beyond the last 8-column tile must still reach __syncthreads()
    // below; they compute a dummy tile and skip the write instead of exiting.
    const int c0_raw = 8 * (threadIdx.x + blockIdx.y * blockDim.x);
    const bool active = c0_raw < d_model;
    const int c0 = active ? c0_raw : 0;

    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_model / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;
    const int half = d_model / 2;
    const int grp = group_of(c0, gs_shift, group_size);
    const int r0 = blockIdx.z * chunk_r;
    const int r1 = min(d_ff, r0 + chunk_r);
    const int width = r1 - r0;

    extern __shared__ float smem[];
    float* sdg = smem;                            // [BWD_BM][chunk_r]
    float* sdu = smem + BWD_BM * BWD_DX_CHUNK;    // [BWD_BM][chunk_r]
    for (int idx = threadIdx.x; idx < nt * width; idx += blockDim.x) {
        const int t = idx / width;
        const int rr = idx - t * width;
        const int r = r0 + rr;
        const long long off = static_cast<long long>(token0 + t) * d_ff + r;
        const float g = g_in[off];
        const float u = u_in[off];
        if (pre_transformed) {
            // The LoRA path already transformed (g, u, dh) in place into
            // (dg, du, h); no extra workspace or recomputation is needed.
            sdg[t * BWD_DX_CHUNK + rr] = g;
            sdu[t * BWD_DX_CHUNK + rr] = u;
        } else {
            const float dh = dh_in[off];
            const float sig = 1.0f / (1.0f + expf(-g));
            const float silu = g * sig;
            const float deriv = sig * (1.0f + g * (1.0f - sig));
            sdg[t * BWD_DX_CHUNK + rr] = dh * u * deriv;
            sdu[t * BWD_DX_CHUNK + rr] = dh * silu;
        }
    }
    __syncthreads();

    float acc[BWD_BM][8];
#pragma unroll
    for (int t = 0; t < BWD_BM; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* rowg = gate + static_cast<long long>(r) * half;
        const uint8_t* rowu = up + static_cast<long long>(r) * half;
        const uint32_t wg = *reinterpret_cast<const uint32_t*>(rowg + (c0 >> 1));
        const uint32_t wu = *reinterpret_cast<const uint32_t*>(rowu + (c0 >> 1));
        const uint16_t* sgrow = sg + static_cast<long long>(r) * groups_row;
        const uint16_t* surow = su + static_cast<long long>(r) * groups_row;
        const float sgc = __bfloat162float(__ushort_as_bfloat16(sgrow[grp]));
        const float suc = __bfloat162float(__ushort_as_bfloat16(surow[grp]));
        const int rr = r - r0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float gv = word_weight(wg, e, sgc);
            const float uv = word_weight(wu, e, suc);
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                if (t < nt) {
                    const float dg = sdg[t * BWD_DX_CHUNK + rr];
                    const float du = sdu[t * BWD_DX_CHUNK + rr];
                    acc[t][e] = fmaf(gv, dg, acc[t][e]);
                    acc[t][e] = fmaf(uv, du, acc[t][e]);
                }
            }
        }
    }
    if (active) {
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            if (t >= nt) continue;
            float* out_row =
                dx_out + static_cast<long long>(token0 + t) * d_model + c0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                atomicAdd(out_row + e, acc[t][e]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Generic scalar fallback (arbitrary group_size; same arithmetic).
// ---------------------------------------------------------------------------
__global__ void w4a16_bwd_gu_generic_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    float* __restrict__ g_out,
    float* __restrict__ u_out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        smem[i] = x[static_cast<long long>(t) * d_model + i];
    }
    __syncthreads();

    for (int r = warp; r < d_ff; r += 8) {
        float g = 0.0f;
        float u = 0.0f;
        for (int c = lane; c < d_model; c += 32) {
            const float xv = smem[c];
            g = fmaf(packed_at(gate, sg, r, c, d_model, group_size), xv, g);
            u = fmaf(packed_at(up, su, r, c, d_model, group_size), xv, u);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) {
            const long long off = static_cast<long long>(t) * d_ff + r;
            g_out[off] = g;
            u_out[off] = u;
        }
    }
}

__global__ void w4a16_bwd_dh_generic_kernel(
    const float* __restrict__ grad,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    float* __restrict__ dh_out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;

    extern __shared__ float smem[];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        smem[i] = grad[static_cast<long long>(t) * d_model + i];
    }
    __syncthreads();
    for (int r = threadIdx.x; r < d_ff; r += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < d_model; ++j) {
            acc = fmaf(packed_at(down, sd, j, r, d_ff, group_size), smem[j], acc);
        }
        dh_out[static_cast<long long>(t) * d_ff + r] = acc;
    }
}

__global__ void w4a16_bwd_dx_generic_kernel(
    const float* __restrict__ g_in,
    const float* __restrict__ u_in,
    const float* __restrict__ dh_in,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int pre_transformed,
    float* __restrict__ dx_out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    float* sdg = smem;
    float* sdu = smem + d_ff;
    const long long base = static_cast<long long>(t) * d_ff;
    for (int r = threadIdx.x; r < d_ff; r += blockDim.x) {
        const float g = g_in[base + r];
        const float u = u_in[base + r];
        if (pre_transformed) {
            sdg[r] = g;
            sdu[r] = u;
        } else {
            const float dh = dh_in[base + r];
            const float sig = 1.0f / (1.0f + expf(-g));
            const float silu = g * sig;
            const float deriv = sig * (1.0f + g * (1.0f - sig));
            sdg[r] = dh * u * deriv;
            sdu[r] = dh * silu;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < d_model; c += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < d_ff; ++r) {
            acc = fmaf(sdg[r], packed_at(gate, sg, r, c, d_model, group_size), acc);
            acc = fmaf(sdu[r], packed_at(up, su, r, c, d_model, group_size), acc);
        }
        dx_out[static_cast<long long>(t) * d_model + c] = acc;
    }
}

static int bwd_dispatch_common(
    const void* x_f32,
    const void* grad_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_dx_f32,
    void* workspace_f32,
    void* stream_ptr) {
    if (x_f32 == nullptr || grad_f32 == nullptr || out_dx_f32 == nullptr ||
        workspace_f32 == nullptr) {
        return 1;
    }
    if (n_tokens < 0 || d_model <= 0 || d_ff <= 0) return 2;
    // The kernel parameter struct holds 64 segments; larger lists are chunked
    // below, so the public API accepts many more routed expert segments.
    if (n_segments < 0 || n_segments > 4096) return 3;
    if (group_size <= 0 || d_model % group_size != 0 || d_ff % group_size != 0) return 4;
    if (d_model % 2 != 0 || d_ff % 2 != 0) return 5;
    if (packed_ptrs == nullptr || scale_ptrs == nullptr ||
        token_starts == nullptr || token_counts == nullptr) {
        return 6;
    }
    if (n_tokens == 0 || n_segments == 0) return 0;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* g = reinterpret_cast<float*>(workspace_f32);
    float* u = g + static_cast<long long>(n_tokens) * d_ff;
    float* dh = u + static_cast<long long>(n_tokens) * d_ff;

    const bool fast8 = (d_model % 8 == 0) && (d_ff % 8 == 0) &&
                       (group_size % 8 == 0);
    int gs_shift = -1;
    for (int shift = 0; shift < 31; ++shift) {
        if ((1 << shift) == group_size) { gs_shift = shift; break; }
    }

    // dh/dx reductions accumulate with atomics on the fast path; the generic
    // path writes disjoint token rows.  Zero both once before any chunk.
    cudaMemsetAsync(dh, 0,
                    static_cast<size_t>(n_tokens) * d_ff * sizeof(float), stream);
    cudaMemsetAsync(out_dx_f32, 0,
                    static_cast<size_t>(n_tokens) * d_model * sizeof(float), stream);

    const size_t shared_gu_fast =
        static_cast<size_t>(BWD_BM * d_model) * sizeof(float);
    const size_t shared_gu_generic =
        static_cast<size_t>(d_model > d_ff ? d_model : d_ff) * sizeof(float);
    const size_t shared_dx_generic =
        static_cast<size_t>(2 * d_ff) * sizeof(float);
    const size_t shared_dx_fast =
        static_cast<size_t>(2 * BWD_BM * BWD_DX_CHUNK) * sizeof(float);

    int dh_threads = ((d_ff + 7) / 8 + 31) / 32 * 32;
    if (dh_threads < 32) dh_threads = 32;
    if (dh_threads > 256) dh_threads = 256;
    const int dh_rblocks = (d_ff + dh_threads * 8 - 1) / (dh_threads * 8);
    int chunk_j = ((d_model + 15) / 16 + 31) / 32 * 32;
    if (chunk_j < 32) chunk_j = 32;
    if (chunk_j > d_model) chunk_j = d_model;
    const int j_chunks = (d_model + chunk_j - 1) / chunk_j;

    int dx_threads = ((d_model + 7) / 8 + 31) / 32 * 32;
    if (dx_threads < 32) dx_threads = 32;
    if (dx_threads > 256) dx_threads = 256;
    const int dx_cblocks = (d_model + dx_threads * 8 - 1) / (dx_threads * 8);
    int chunk_r = BWD_DX_CHUNK;
    if (chunk_r > d_ff) chunk_r = d_ff;
    const int r_chunks = (d_ff + chunk_r - 1) / chunk_r;

    // Large d_model/d_ff can exceed the 48 KB default dynamic shared-memory
    // limit; opt in explicitly (sm_120 supports well above this).
    if (shared_gu_fast > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_bwd_gu_tiled_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_gu_fast));
    }
    if (shared_gu_generic > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_bwd_gu_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_gu_generic));
        cudaFuncSetAttribute(
            w4a16_bwd_dh_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_gu_generic));
    }
    if (shared_dx_generic > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_bwd_dx_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_dx_generic));
    }

    for (int base = 0; base < n_segments; base += MOE_MAX_BWD_EXPERTS) {
        const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                ? (n_segments - base)
                                : MOE_MAX_BWD_EXPERTS;
        BwdSegments segs;
        BwdPtrPack ptrs;
        segs.n = chunk_n;
        ptrs.n = chunk_n;
        for (int i = 0; i < chunk_n; ++i) {
            segs.starts[i] = token_starts[base + i];
            segs.counts[i] = token_counts[base + i];
            ptrs.packed[i] =
                static_cast<const uint8_t*>(packed_ptrs[base + i]);
            ptrs.scales[i] =
                static_cast<const uint16_t*>(scale_ptrs[base + i]);
        }

        if (!fast8) {
            w4a16_bwd_gu_generic_kernel<<<n_tokens, 256, shared_gu_generic, stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs,
                segs, d_ff, group_size, g, u);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return 10000 + static_cast<int>(err);
            w4a16_bwd_dh_generic_kernel<<<n_tokens, 256, shared_gu_generic, stream>>>(
                reinterpret_cast<const float*>(grad_f32), n_tokens, d_model, ptrs,
                segs, d_ff, group_size, dh);
            err = cudaGetLastError();
            if (err != cudaSuccess) return 20000 + static_cast<int>(err);
            w4a16_bwd_dx_generic_kernel<<<n_tokens, 256, shared_dx_generic, stream>>>(
                g, u, dh, n_tokens, d_model, ptrs, segs, d_ff, group_size, 0,
                reinterpret_cast<float*>(out_dx_f32));
            err = cudaGetLastError();
            if (err != cudaSuccess) return 30000 + static_cast<int>(err);
            continue;
        }

        int n_tiles = 0;
        for (int i = 0; i < chunk_n; ++i) {
            n_tiles += (segs.counts[i] + BWD_BM - 1) / BWD_BM;
        }
        if (n_tiles == 0) continue;

        w4a16_bwd_gu_tiled_kernel<<<n_tiles, 256, shared_gu_fast, stream>>>(
            reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs, segs,
            d_ff, group_size, gs_shift, g, u);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return 10000 + static_cast<int>(err);

        dim3 dh_grid(n_tiles, j_chunks, dh_rblocks);
        w4a16_bwd_dh_tiled_kernel<<<dh_grid, dh_threads, 0, stream>>>(
            reinterpret_cast<const float*>(grad_f32), n_tokens, d_model, ptrs,
            segs, d_ff, group_size, gs_shift, chunk_j, dh);
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20000 + static_cast<int>(err);

        dim3 dx_grid(n_tiles, dx_cblocks, r_chunks);
        w4a16_bwd_dx_tiled_kernel<<<dx_grid, dx_threads, shared_dx_fast, stream>>>(
            g, u, dh, n_tokens, d_model, ptrs, segs, d_ff, group_size, gs_shift,
            chunk_r, 0, reinterpret_cast<float*>(out_dx_f32));
        err = cudaGetLastError();
        if (err != cudaSuccess) return 30000 + static_cast<int>(err);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Batched W4A16 SwiGLU forward (arbitrary P tokens, pre-gathered in segment
// order).  Unlike the B=1 decoder above there are no router weights and no
// cross-expert accumulation: the host scatters the per-segment results back
// into canonical token order.
//
//     act[t, r] = silu(gate_e @ x[t]) * (up_e @ x[t])       (kernel 1)
//     out[t, c] = sum_r down_e[c, r] * act[t, r]            (kernel 2)
//
// Kernel 1 shares the ``BWD_BM`` token tile / uint32 nibble unpacking of
// ``w4a16_bwd_gu_tiled_kernel``.  Kernel 2 assigns each thread a unique
// 8-output-column tile and loops the whole ``r`` dimension, so every
// ``out_y[t, c]`` is written by exactly one thread (no atomics).
// ---------------------------------------------------------------------------
__global__ void w4a16_fwd_act_tiled_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    float* __restrict__ act_out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_model / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    const int total_x = nt * d_model;
    const float* xt = x + static_cast<long long>(token0) * d_model;
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        smem[i] = xt[i];
    }
    __syncthreads();

    const int half = d_model / 2;
    for (int r = warp; r < d_ff; r += 8) {
        float acc_g[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* rowg = gate + static_cast<long long>(r) * half;
        const uint8_t* rowu = up + static_cast<long long>(r) * half;
        const uint16_t* sgrow = sg + static_cast<long long>(r) * groups_row;
        const uint16_t* surow = su + static_cast<long long>(r) * groups_row;
        for (int c0 = lane * 8; c0 < d_model; c0 += 256) {
            const uint32_t wg = *reinterpret_cast<const uint32_t*>(rowg + (c0 >> 1));
            const uint32_t wu = *reinterpret_cast<const uint32_t*>(rowu + (c0 >> 1));
            const int grp = group_of(c0, gs_shift, group_size);
            const float sgc = __bfloat162float(__ushort_as_bfloat16(sgrow[grp]));
            const float suc = __bfloat162float(__ushort_as_bfloat16(surow[grp]));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gv = word_weight(wg, e, sgc);
                const float uv = word_weight(wu, e, suc);
#pragma unroll
                for (int t = 0; t < BWD_BM; ++t) {
                    if (t < nt) {
                        const float xv = smem[t * d_model + c0 + e];
                        acc_g[t] = fmaf(gv, xv, acc_g[t]);
                        acc_u[t] = fmaf(uv, xv, acc_u[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            if (t >= nt) continue;
            const float g = warp_sum(acc_g[t]);
            const float u = warp_sum(acc_u[t]);
            if (lane == 0) {
                const float silu = g / (1.0f + expf(-g));
                act_out[static_cast<long long>(token0 + t) * d_ff + r] = silu * u;
            }
        }
    }
}

__global__ void w4a16_fwd_down_tiled_kernel(
    const float* __restrict__ act,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    float* __restrict__ out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;

    // One thread owns the eight output columns ``c0 .. c0+7`` (eight rows of
    // the logically [d_model, d_ff] ``down`` matrix) for every token in the
    // tile.  Loading the eight packed words once serves all ``BWD_BM`` tokens.
    const int c0 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (c0 >= d_model) return;

    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_ff / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;
    const int half = d_ff / 2;

    float acc[8][BWD_BM];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) acc[e][t] = 0.0f;
    }

    const float* act_t = act + static_cast<long long>(token0) * d_ff;
    for (int r0 = 0; r0 < d_ff; r0 += 8) {
        const int grp = group_of(r0, gs_shift, group_size);
        uint32_t words[8];
        float scales[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = c0 + e;
            words[e] = *reinterpret_cast<const uint32_t*>(
                down + static_cast<long long>(row) * half + (r0 >> 1));
            scales[e] = __bfloat162float(__ushort_as_bfloat16(
                sd[static_cast<long long>(row) * groups_row + grp]));
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float xv[BWD_BM];
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                xv[t] = (t < nt) ? act_t[t * d_ff + r0 + q] : 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float w = word_weight(words[e], q, scales[e]);
#pragma unroll
                for (int t = 0; t < BWD_BM; ++t) {
                    acc[e][t] = fmaf(w, xv[t], acc[e][t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < BWD_BM; ++t) {
        if (t >= nt) continue;
        float* out_row = out + static_cast<long long>(token0 + t) * d_model + c0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            out_row[e] = acc[e][t];
        }
    }
}

// Generic scalar fallback: arbitrary group_size, one token per block.
__global__ void w4a16_fwd_act_generic_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    float* __restrict__ act_out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        smem[i] = x[static_cast<long long>(t) * d_model + i];
    }
    __syncthreads();

    for (int r = warp; r < d_ff; r += 8) {
        float g = 0.0f;
        float u = 0.0f;
        for (int c = lane; c < d_model; c += 32) {
            const float xv = smem[c];
            g = fmaf(packed_at(gate, sg, r, c, d_model, group_size), xv, g);
            u = fmaf(packed_at(up, su, r, c, d_model, group_size), xv, u);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) {
            const float silu = g / (1.0f + expf(-g));
            act_out[static_cast<long long>(t) * d_ff + r] = silu * u;
        }
    }
}

__global__ void w4a16_fwd_down_generic_kernel(
    const float* __restrict__ act,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;
    const float* act_t = act + static_cast<long long>(t) * d_ff;
    float* out_t = out + static_cast<long long>(t) * d_model;
    for (int c = threadIdx.x; c < d_model; c += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < d_ff; ++r) {
            acc = fmaf(packed_at(down, sd, c, r, d_ff, group_size), act_t[r], acc);
        }
        out_t[c] = acc;
    }
}

// ---------------------------------------------------------------------------
// Fused W4A16 + expert-LoRA forward / backward building blocks.
//
// A per-segment LoRA entry is active only when both its A and B pointers are
// non-null; a null pointer therefore cleanly means "frozen expert for this
// projection", which lets one wave mix frozen and adapted experts.
//
// Fast path (rank <= 64, group-aligned dims): the low-rank projection
// ``z = A @ x`` of every token in the tile is staged in shared memory inside
// the tiled activation/down kernels.  No extra global ``d_ff`` buffer is
// allocated; the existing [P, d_ff] activation workspace stays the only large
// allocation.  Larger ranks or non-fast8 shapes take the generic path, which
// keeps ``z`` in a small [P, rank] scratch buffer.
// ---------------------------------------------------------------------------
#define MOE_LORA_FAST_RANK 64

__global__ void w4a16_fwd_act_lora_tiled_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    int rank,
    float scaling,
    LoraPairPack gate_lora,
    LoraPairPack up_lora,
    float* __restrict__ act_out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;

    const float* a_gate = gate_lora.a[seg];
    const float* b_gate = gate_lora.b[seg];
    const float* a_up = up_lora.a[seg];
    const float* b_up = up_lora.b[seg];
    const bool lora_gate = a_gate != nullptr && b_gate != nullptr;
    const bool lora_up = a_up != nullptr && b_up != nullptr;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_model / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    float* sx = smem;                        // [nt][d_model]
    float* szg = sx + nt * d_model;          // [nt][rank]
    float* szu = szg + nt * rank;            // [nt][rank]
    const int total_x = nt * d_model;
    const float* xt = x + static_cast<long long>(token0) * d_model;
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        sx[i] = xt[i];
    }
    __syncthreads();

    if (lora_gate || lora_up) {
        const int total_z = nt * rank;
        for (int idx = threadIdx.x; idx < total_z; idx += blockDim.x) {
            const int t = idx / rank;
            const int k = idx - t * rank;
            float zg = 0.0f;
            float zu = 0.0f;
            const float* xr = sx + t * d_model;
            for (int c = 0; c < d_model; ++c) {
                const float xv = xr[c];
                if (lora_gate) {
                    zg = fmaf(a_gate[static_cast<long long>(k) * d_model + c], xv, zg);
                }
                if (lora_up) {
                    zu = fmaf(a_up[static_cast<long long>(k) * d_model + c], xv, zu);
                }
            }
            if (lora_gate) szg[idx] = zg;
            if (lora_up) szu[idx] = zu;
        }
        __syncthreads();
    }

    const int half = d_model / 2;
    for (int r = warp; r < d_ff; r += 8) {
        float acc_g[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[BWD_BM] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t* rowg = gate + static_cast<long long>(r) * half;
        const uint8_t* rowu = up + static_cast<long long>(r) * half;
        const uint16_t* sgrow = sg + static_cast<long long>(r) * groups_row;
        const uint16_t* surow = su + static_cast<long long>(r) * groups_row;
        for (int c0 = lane * 8; c0 < d_model; c0 += 256) {
            const uint32_t wg = *reinterpret_cast<const uint32_t*>(rowg + (c0 >> 1));
            const uint32_t wu = *reinterpret_cast<const uint32_t*>(rowu + (c0 >> 1));
            const int grp = group_of(c0, gs_shift, group_size);
            const float sgc = __bfloat162float(__ushort_as_bfloat16(sgrow[grp]));
            const float suc = __bfloat162float(__ushort_as_bfloat16(surow[grp]));
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float gv = word_weight(wg, e, sgc);
                const float uv = word_weight(wu, e, suc);
#pragma unroll
                for (int t = 0; t < BWD_BM; ++t) {
                    if (t < nt) {
                        const float xv = sx[t * d_model + c0 + e];
                        acc_g[t] = fmaf(gv, xv, acc_g[t]);
                        acc_u[t] = fmaf(uv, xv, acc_u[t]);
                    }
                }
            }
        }
        if (lora_gate) {
            // Fold the low-rank activation inside the same tile so no
            // global d_ff-sized delta buffer is ever produced.  This runs
            // once per output row, outside the c0 loop.
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                if (t < nt) {
                    float lv = 0.0f;
                    for (int k = lane; k < rank; k += 32) {
                        lv = fmaf(b_gate[static_cast<long long>(r) * rank + k],
                                  szg[t * rank + k], lv);
                    }
                    acc_g[t] += scaling * lv;
                }
            }
        }
        if (lora_up) {
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                if (t < nt) {
                    float lv = 0.0f;
                    for (int k = lane; k < rank; k += 32) {
                        lv = fmaf(b_up[static_cast<long long>(r) * rank + k],
                                  szu[t * rank + k], lv);
                    }
                    acc_u[t] += scaling * lv;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            if (t >= nt) continue;
            const float g = warp_sum(acc_g[t]);
            const float u = warp_sum(acc_u[t]);
            if (lane == 0) {
                const float silu = g / (1.0f + expf(-g));
                act_out[static_cast<long long>(token0 + t) * d_ff + r] = silu * u;
            }
        }
    }
}

__global__ void w4a16_fwd_down_lora_tiled_kernel(
    const float* __restrict__ act,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int gs_shift,
    int rank,
    float scaling,
    LoraPairPack down_lora,
    float* __restrict__ out) {
    int seg = 0, token0 = 0, nt = 0;
    if (!tile_for_block(blockIdx.x, segs, &seg, &token0, &nt)) return;
    if (token0 >= n_tokens) return;

    const float* a_down = down_lora.a[seg];
    const float* b_down = down_lora.b[seg];
    const bool lora_down = a_down != nullptr && b_down != nullptr;

    // Threads past the last 8-column tile still have to reach __syncthreads().
    const int c0_raw = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    const bool active = c0_raw < d_model;
    const int c0 = active ? c0_raw : 0;

    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const int groups_row = d_ff / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;
    const int half = d_ff / 2;

    extern __shared__ float smem[];
    float* szd = smem;  // [nt][rank]
    const float* act_t = act + static_cast<long long>(token0) * d_ff;
    if (lora_down) {
        const int total_z = nt * rank;
        for (int idx = threadIdx.x; idx < total_z; idx += blockDim.x) {
            const int t = idx / rank;
            const int k = idx - t * rank;
            float acc = 0.0f;
            const float* ar = act_t + t * d_ff;
            for (int r = 0; r < d_ff; ++r) {
                acc = fmaf(a_down[static_cast<long long>(k) * d_ff + r], ar[r], acc);
            }
            szd[idx] = acc;
        }
        __syncthreads();
    }

    float acc[8][BWD_BM];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) acc[e][t] = 0.0f;
    }

    for (int r0 = 0; r0 < d_ff; r0 += 8) {
        const int grp = group_of(r0, gs_shift, group_size);
        uint32_t words[8];
        float scales[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = c0 + e;
            words[e] = *reinterpret_cast<const uint32_t*>(
                down + static_cast<long long>(row) * half + (r0 >> 1));
            scales[e] = __bfloat162float(__ushort_as_bfloat16(
                sd[static_cast<long long>(row) * groups_row + grp]));
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float xv[BWD_BM];
#pragma unroll
            for (int t = 0; t < BWD_BM; ++t) {
                xv[t] = (t < nt) ? act_t[t * d_ff + r0 + q] : 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float w = word_weight(words[e], q, scales[e]);
#pragma unroll
                for (int t = 0; t < BWD_BM; ++t) {
                    acc[e][t] = fmaf(w, xv[t], acc[e][t]);
                }
            }
        }
    }

    if (active) {
#pragma unroll
        for (int t = 0; t < BWD_BM; ++t) {
            if (t >= nt) continue;
            float* out_row = out + static_cast<long long>(token0 + t) * d_model + c0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float value = acc[e][t];
                if (lora_down) {
                    float lv = 0.0f;
                    const int row = c0 + e;
                    for (int k = 0; k < rank; ++k) {
                        lv = fmaf(b_down[static_cast<long long>(row) * rank + k],
                                  szd[t * rank + k], lv);
                    }
                    value += scaling * lv;
                }
                out_row[e] = value;
            }
        }
    }
}

// Generic (rank > 64 or non-fast8) LoRA activation: low-rank projections live
// in the small [P, rank] scratch, never in a d_ff-sized buffer.
__global__ void w4a16_fwd_act_lora_generic_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int rank,
    float scaling,
    LoraPairPack gate_lora,
    LoraPairPack up_lora,
    const float* __restrict__ z_gate,
    const float* __restrict__ z_up,
    float* __restrict__ act_out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const float* a_gate = gate_lora.a[seg];
    const float* b_gate = gate_lora.b[seg];
    const float* a_up = up_lora.a[seg];
    const float* b_up = up_lora.b[seg];
    const bool lora_gate = a_gate != nullptr && b_gate != nullptr;
    const bool lora_up = a_up != nullptr && b_up != nullptr;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* gate = ptrs.packed[seg];
    const uint8_t* up = gate + packed_per;
    const uint16_t* sg = ptrs.scales[seg];
    const uint16_t* su = sg + scales_per;

    extern __shared__ float smem[];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        smem[i] = x[static_cast<long long>(t) * d_model + i];
    }
    __syncthreads();

    for (int r = warp; r < d_ff; r += 8) {
        float g = 0.0f;
        float u = 0.0f;
        for (int c = lane; c < d_model; c += 32) {
            const float xv = smem[c];
            g = fmaf(packed_at(gate, sg, r, c, d_model, group_size), xv, g);
            u = fmaf(packed_at(up, su, r, c, d_model, group_size), xv, u);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) {
            if (lora_gate) {
                float lv = 0.0f;
                for (int k = 0; k < rank; ++k) {
                    lv = fmaf(b_gate[static_cast<long long>(r) * rank + k],
                              z_gate[static_cast<long long>(t) * rank + k], lv);
                }
                g += scaling * lv;
            }
            if (lora_up) {
                float lv = 0.0f;
                for (int k = 0; k < rank; ++k) {
                    lv = fmaf(b_up[static_cast<long long>(r) * rank + k],
                              z_up[static_cast<long long>(t) * rank + k], lv);
                }
                u += scaling * lv;
            }
            const float silu = g / (1.0f + expf(-g));
            act_out[static_cast<long long>(t) * d_ff + r] = silu * u;
        }
    }
}

__global__ void w4a16_fwd_down_lora_generic_kernel(
    const float* __restrict__ act,
    int n_tokens,
    int d_model,
    BwdPtrPack ptrs,
    BwdSegments segs,
    int d_ff,
    int group_size,
    int rank,
    float scaling,
    LoraPairPack down_lora,
    const float* __restrict__ z_down,
    float* __restrict__ out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const float* a_down = down_lora.a[seg];
    const float* b_down = down_lora.b[seg];
    const bool lora_down = a_down != nullptr && b_down != nullptr;

    const long long proj_elems = static_cast<long long>(d_ff) * d_model;
    const long long packed_per = proj_elems / 2;
    const long long scales_per = proj_elems / group_size;
    const uint8_t* down = ptrs.packed[seg] + 2 * packed_per;
    const uint16_t* sd = ptrs.scales[seg] + 2 * scales_per;
    const float* act_t = act + static_cast<long long>(t) * d_ff;
    float* out_t = out + static_cast<long long>(t) * d_model;
    const float* zt = z_down + static_cast<long long>(t) * rank;
    for (int c = threadIdx.x; c < d_model; c += blockDim.x) {
        float acc = 0.0f;
        for (int r = 0; r < d_ff; ++r) {
            acc = fmaf(packed_at(down, sd, c, r, d_ff, group_size), act_t[r], acc);
        }
        if (lora_down) {
            float lv = 0.0f;
            for (int k = 0; k < rank; ++k) {
                lv = fmaf(b_down[static_cast<long long>(c) * rank + k], zt[k], lv);
            }
            acc += scaling * lv;
        }
        out_t[c] = acc;
    }
}

// z[t, k] = sum_i x[t, i] * A[k, i]          (transposed == 0, A [rank, in])
// z[t, k] = sum_i x[t, i] * A[i, k]          (transposed == 1, A [in, rank])
__global__ void lora_project_a_seg_kernel(
    const float* __restrict__ x,
    int n_tokens,
    int in_features,
    LoraPtrPack a_pack,
    int transposed,
    BwdSegments segs,
    int rank,
    float* __restrict__ z) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const float* a = a_pack.p[seg];
    if (a == nullptr) return;
    const float* xr = x + static_cast<long long>(t) * in_features;
    float* zr = z + static_cast<long long>(t) * rank;
    for (int k = threadIdx.x; k < rank; k += blockDim.x) {
        float acc = 0.0f;
        if (transposed) {
            for (int i = 0; i < in_features; ++i) {
                acc = fmaf(a[static_cast<long long>(i) * rank + k], xr[i], acc);
            }
        } else {
            const float* ar = a + static_cast<long long>(k) * in_features;
            for (int i = 0; i < in_features; ++i) {
                acc = fmaf(ar[i], xr[i], acc);
            }
        }
        zr[k] = acc;
    }
}

// y[t, o] += scale * sum_k z[t, k] * B[o, k]       (transposed == 0,
//                                                   B [out, rank])
// y[t, o] += scale * sum_k z[t, k] * A[k, o]       (transposed == 1,
//                                                   A [rank, out])
__global__ void lora_project_b_seg_kernel(
    const float* __restrict__ z,
    LoraPtrPack b_pack,
    BwdSegments segs,
    int n_tokens,
    int rank,
    int out_features,
    int transposed,
    float scale,
    float* __restrict__ y) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int seg = seg_for_token(t, segs);
    if (seg < 0) return;
    const float* b = b_pack.p[seg];
    if (b == nullptr) return;
    const float* zr = z + static_cast<long long>(t) * rank;
    float* yr = y + static_cast<long long>(t) * out_features;
    for (int o = threadIdx.x; o < out_features; o += blockDim.x) {
        float acc = 0.0f;
        if (transposed) {
            for (int k = 0; k < rank; ++k) {
                acc = fmaf(b[static_cast<long long>(k) * out_features + o],
                           zr[k], acc);
            }
        } else {
            const float* br = b + static_cast<long long>(o) * rank;
            for (int k = 0; k < rank; ++k) {
                acc = fmaf(br[k], zr[k], acc);
            }
        }
        yr[o] += scale * acc;
    }
}

// grad_A[k, i] += scale * sum_t g[t, k] * x[t, i]
__global__ void lora_grad_a_seg_kernel(
    const float* __restrict__ g,
    const float* __restrict__ x,
    BwdSegments segs,
    int rank,
    int in_features,
    float scale,
    LoraGradPack grad_pack) {
    const int idx = blockIdx.x;
    const int seg = idx / rank;
    if (seg >= segs.n) return;
    const int k = idx - seg * rank;
    float* ga = grad_pack.p[seg];
    if (ga == nullptr) return;
    const int start = segs.starts[seg];
    const int end = start + segs.counts[seg];
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        float acc = 0.0f;
        for (int t = start; t < end; ++t) {
            acc = fmaf(g[static_cast<long long>(t) * rank + k],
                       x[static_cast<long long>(t) * in_features + i], acc);
        }
        atomicAdd(ga + static_cast<long long>(k) * in_features + i, scale * acc);
    }
}

// grad_B[o, k] += scale * sum_t y[t, o] * z[t, k]
__global__ void lora_grad_b_seg_kernel(
    const float* __restrict__ y,
    const float* __restrict__ z,
    BwdSegments segs,
    int out_features,
    int rank,
    float scale,
    LoraGradPack grad_pack) {
    const int idx = blockIdx.x;
    const int seg = idx / out_features;
    if (seg >= segs.n) return;
    const int o = idx - seg * out_features;
    float* gb = grad_pack.p[seg];
    if (gb == nullptr) return;
    const int start = segs.starts[seg];
    const int end = start + segs.counts[seg];
    for (int k = threadIdx.x; k < rank; k += blockDim.x) {
        float acc = 0.0f;
        for (int t = start; t < end; ++t) {
            acc = fmaf(y[static_cast<long long>(t) * out_features + o],
                       z[static_cast<long long>(t) * rank + k], acc);
        }
        atomicAdd(gb + static_cast<long long>(o) * rank + k, scale * acc);
    }
}

// In-place (g, u, dh) -> (dg, du, h); exactly the elementwise math of
// ExpertLoRABank.swiglu_vjp_with_lora, with zero extra d_ff workspace.
__global__ void w4a16_bwd_lora_transform_kernel(
    float* __restrict__ g_io,
    float* __restrict__ u_io,
    float* __restrict__ dh_io,
    long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
    if (idx >= total) return;
    const float g = g_io[idx];
    const float u = u_io[idx];
    const float dh = dh_io[idx];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float silu = g * sig;
    const float deriv = sig * (1.0f + g * (1.0f - sig));
    g_io[idx] = dh * u * deriv;
    u_io[idx] = dh * silu;
    dh_io[idx] = silu * u;
}

static int fwd_batch_dispatch_common(
    const void* x_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_y_f32,
    void* workspace_f32,
    void* stream_ptr) {
    if (x_f32 == nullptr || out_y_f32 == nullptr || workspace_f32 == nullptr) {
        return 1;
    }
    if (n_tokens < 0 || d_model <= 0 || d_ff <= 0) return 2;
    if (n_segments < 0 || n_segments > 4096) return 3;
    if (group_size <= 0 || d_model % group_size != 0 || d_ff % group_size != 0) {
        return 4;
    }
    if (d_model % 2 != 0 || d_ff % 2 != 0) return 5;
    if (packed_ptrs == nullptr || scale_ptrs == nullptr ||
        token_starts == nullptr || token_counts == nullptr) {
        return 6;
    }
    if (n_tokens == 0 || n_segments == 0) return 0;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool fast8 = (d_model % 8 == 0) && (d_ff % 8 == 0) &&
                       (group_size % 8 == 0);
    int gs_shift = -1;
    for (int shift = 0; shift < 31; ++shift) {
        if ((1 << shift) == group_size) { gs_shift = shift; break; }
    }

    // The 8-nibble path also needs a cheap scale-group index, so a
    // non-power-of-two group size falls back to the scalar kernel.
    const bool use_fast = fast8 && gs_shift >= 0;

    const size_t shared_act_fast =
        static_cast<size_t>(BWD_BM * d_model) * sizeof(float);
    const size_t shared_act_generic =
        static_cast<size_t>(d_model) * sizeof(float);
    if (shared_act_fast > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_fwd_act_tiled_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_act_fast));
    }
    if (shared_act_generic > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_fwd_act_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_act_generic));
    }

    int down_threads = ((d_model + 7) / 8 + 31) / 32 * 32;
    if (down_threads < 32) down_threads = 32;
    if (down_threads > 256) down_threads = 256;
    const int down_cblocks = (d_model + down_threads * 8 - 1) / (down_threads * 8);

    for (int base = 0; base < n_segments; base += MOE_MAX_BWD_EXPERTS) {
        const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                ? (n_segments - base)
                                : MOE_MAX_BWD_EXPERTS;
        BwdSegments segs;
        BwdPtrPack ptrs;
        segs.n = chunk_n;
        ptrs.n = chunk_n;
        for (int i = 0; i < chunk_n; ++i) {
            segs.starts[i] = token_starts[base + i];
            segs.counts[i] = token_counts[base + i];
            ptrs.packed[i] =
                static_cast<const uint8_t*>(packed_ptrs[base + i]);
            ptrs.scales[i] =
                static_cast<const uint16_t*>(scale_ptrs[base + i]);
        }

        if (!use_fast) {
            w4a16_fwd_act_generic_kernel<<<n_tokens, 256, shared_act_generic,
                                           stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs,
                segs, d_ff, group_size, reinterpret_cast<float*>(workspace_f32));
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return 10000 + static_cast<int>(err);
            w4a16_fwd_down_generic_kernel<<<n_tokens, 256, 0, stream>>>(
                reinterpret_cast<const float*>(workspace_f32), n_tokens, d_model,
                ptrs, segs, d_ff, group_size,
                reinterpret_cast<float*>(out_y_f32));
            err = cudaGetLastError();
            if (err != cudaSuccess) return 20000 + static_cast<int>(err);
            continue;
        }

        int n_tiles = 0;
        for (int i = 0; i < chunk_n; ++i) {
            n_tiles += (segs.counts[i] + BWD_BM - 1) / BWD_BM;
        }
        if (n_tiles == 0) continue;

        w4a16_fwd_act_tiled_kernel<<<n_tiles, 256, shared_act_fast, stream>>>(
            reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs, segs,
            d_ff, group_size, gs_shift, reinterpret_cast<float*>(workspace_f32));
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return 10000 + static_cast<int>(err);

        dim3 down_grid(n_tiles, down_cblocks);
        w4a16_fwd_down_tiled_kernel<<<down_grid, down_threads, 0, stream>>>(
            reinterpret_cast<const float*>(workspace_f32), n_tokens, d_model,
            ptrs, segs, d_ff, group_size, gs_shift,
            reinterpret_cast<float*>(out_y_f32));
        err = cudaGetLastError();
        if (err != cudaSuccess) return 20000 + static_cast<int>(err);
    }
    return 0;
}

static bool lora_entry_active(
    const float* const* a_ptrs,
    const float* const* b_ptrs,
    int index) {
    return a_ptrs != nullptr && b_ptrs != nullptr && a_ptrs[index] != nullptr &&
           b_ptrs[index] != nullptr;
}

static bool lora_any_segment(
    const float* const* a_gate_ptrs, const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs, const float* const* b_up_ptrs,
    const float* const* a_down_ptrs, const float* const* b_down_ptrs,
    int n_segments) {
    for (int i = 0; i < n_segments; ++i) {
        if (lora_entry_active(a_gate_ptrs, b_gate_ptrs, i) ||
            lora_entry_active(a_up_ptrs, b_up_ptrs, i) ||
            lora_entry_active(a_down_ptrs, b_down_ptrs, i)) {
            return true;
        }
    }
    return false;
}

#define MOE_LORA_MAX_RANK 65536

static int fwd_batch_lora_dispatch_common(
    const void* x_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_y_f32,
    void* workspace_f32,
    void* stream_ptr,
    int rank,
    float scaling,
    const float* const* a_gate_ptrs,
    const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs,
    const float* const* b_up_ptrs,
    const float* const* a_down_ptrs,
    const float* const* b_down_ptrs) {
    // Without a single adapted segment this is exactly the frozen kernel.
    if (!lora_any_segment(a_gate_ptrs, b_gate_ptrs, a_up_ptrs, b_up_ptrs,
                          a_down_ptrs, b_down_ptrs, n_segments)) {
        return fwd_batch_dispatch_common(
            x_f32, n_tokens, d_model, packed_ptrs, scale_ptrs, token_starts,
            token_counts, n_segments, d_ff, group_size, out_y_f32,
            workspace_f32, stream_ptr);
    }
    if (rank <= 0 || rank > MOE_LORA_MAX_RANK) return 7;
    if (x_f32 == nullptr || out_y_f32 == nullptr || workspace_f32 == nullptr) {
        return 1;
    }
    if (n_tokens < 0 || d_model <= 0 || d_ff <= 0) return 2;
    if (n_segments < 0 || n_segments > 4096) return 3;
    if (group_size <= 0 || d_model % group_size != 0 || d_ff % group_size != 0) {
        return 4;
    }
    if (d_model % 2 != 0 || d_ff % 2 != 0) return 5;
    if (packed_ptrs == nullptr || scale_ptrs == nullptr ||
        token_starts == nullptr || token_counts == nullptr) {
        return 6;
    }
    if (n_tokens == 0 || n_segments == 0) return 0;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool fast8 = (d_model % 8 == 0) && (d_ff % 8 == 0) &&
                       (group_size % 8 == 0);
    int gs_shift = -1;
    for (int shift = 0; shift < 31; ++shift) {
        if ((1 << shift) == group_size) { gs_shift = shift; break; }
    }
    const bool use_fast = fast8 && gs_shift >= 0;

    const bool use_shared_lora = use_fast && rank <= MOE_LORA_FAST_RANK;
    if (use_shared_lora) {
        const size_t shared_act =
            static_cast<size_t>(BWD_BM * d_model + 2 * BWD_BM * rank) *
            sizeof(float);
        const size_t shared_down =
            static_cast<size_t>(BWD_BM * rank) * sizeof(float);
        if (shared_act > 48 * 1024) {
            cudaFuncSetAttribute(
                w4a16_fwd_act_lora_tiled_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_act));
        }
        if (shared_down > 48 * 1024) {
            cudaFuncSetAttribute(
                w4a16_fwd_down_lora_tiled_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(shared_down));
        }

        int down_threads = ((d_model + 7) / 8 + 31) / 32 * 32;
        if (down_threads < 32) down_threads = 32;
        if (down_threads > 256) down_threads = 256;
        const int down_cblocks =
            (d_model + down_threads * 8 - 1) / (down_threads * 8);

        for (int base = 0; base < n_segments; base += MOE_MAX_BWD_EXPERTS) {
            const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                    ? (n_segments - base)
                                    : MOE_MAX_BWD_EXPERTS;
            BwdSegments segs;
            BwdPtrPack ptrs;
            segs.n = chunk_n;
            ptrs.n = chunk_n;
            LoraPairPack gate_pack;
            LoraPairPack up_pack;
            LoraPairPack down_pack;
            for (int i = 0; i < chunk_n; ++i) {
                segs.starts[i] = token_starts[base + i];
                segs.counts[i] = token_counts[base + i];
                ptrs.packed[i] =
                    static_cast<const uint8_t*>(packed_ptrs[base + i]);
                ptrs.scales[i] =
                    static_cast<const uint16_t*>(scale_ptrs[base + i]);
                gate_pack.a[i] =
                    a_gate_ptrs != nullptr ? a_gate_ptrs[base + i] : nullptr;
                gate_pack.b[i] =
                    b_gate_ptrs != nullptr ? b_gate_ptrs[base + i] : nullptr;
                up_pack.a[i] =
                    a_up_ptrs != nullptr ? a_up_ptrs[base + i] : nullptr;
                up_pack.b[i] =
                    b_up_ptrs != nullptr ? b_up_ptrs[base + i] : nullptr;
                down_pack.a[i] =
                    a_down_ptrs != nullptr ? a_down_ptrs[base + i] : nullptr;
                down_pack.b[i] =
                    b_down_ptrs != nullptr ? b_down_ptrs[base + i] : nullptr;
            }
            int n_tiles = 0;
            for (int i = 0; i < chunk_n; ++i) {
                n_tiles += (segs.counts[i] + BWD_BM - 1) / BWD_BM;
            }
            if (n_tiles == 0) continue;

            w4a16_fwd_act_lora_tiled_kernel<<<n_tiles, 256, shared_act, stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs,
                segs, d_ff, group_size, gs_shift, rank, scaling, gate_pack,
                up_pack, reinterpret_cast<float*>(workspace_f32));
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return 10000 + static_cast<int>(err);

            dim3 down_grid(n_tiles, down_cblocks);
            w4a16_fwd_down_lora_tiled_kernel<<<down_grid, down_threads,
                                               shared_down, stream>>>(
                reinterpret_cast<const float*>(workspace_f32), n_tokens, d_model,
                ptrs, segs, d_ff, group_size, gs_shift, rank, scaling,
                down_pack, reinterpret_cast<float*>(out_y_f32));
            err = cudaGetLastError();
            if (err != cudaSuccess) return 20000 + static_cast<int>(err);
        }
        return 0;
    }

    // Generic fallback: A/B never assume the 8-nibble layout, and the small
    // low-rank projections live in [P, rank] scratch instead of shared memory,
    // so an arbitrary rank stays accurate.
    const size_t z_elems = static_cast<size_t>(n_tokens) *
                           static_cast<size_t>(rank);
    float* z_scratch = nullptr;
    cudaError_t alloc_err =
        cudaMallocAsync(&z_scratch, z_elems * 3 * sizeof(float), stream);
    if (alloc_err != cudaSuccess || z_scratch == nullptr) {
        return 8000 + static_cast<int>(alloc_err);
    }
    float* z_gate = z_scratch;
    float* z_up = z_gate + z_elems;
    float* z_down = z_up + z_elems;

    const size_t shared_act_generic =
        static_cast<size_t>(d_model) * sizeof(float);
    if (shared_act_generic > 48 * 1024) {
        cudaFuncSetAttribute(
            w4a16_fwd_act_lora_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_act_generic));
    }

    int rc = 0;
    for (int base = 0; base < n_segments; base += MOE_MAX_BWD_EXPERTS) {
        const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                ? (n_segments - base)
                                : MOE_MAX_BWD_EXPERTS;
        BwdSegments segs;
        BwdPtrPack ptrs;
        segs.n = chunk_n;
        ptrs.n = chunk_n;
        LoraPairPack gate_pack;
        LoraPairPack up_pack;
        LoraPairPack down_pack;
        for (int i = 0; i < chunk_n; ++i) {
            segs.starts[i] = token_starts[base + i];
            segs.counts[i] = token_counts[base + i];
            ptrs.packed[i] =
                static_cast<const uint8_t*>(packed_ptrs[base + i]);
            ptrs.scales[i] = static_cast<const uint16_t*>(scale_ptrs[base + i]);
            gate_pack.a[i] =
                a_gate_ptrs != nullptr ? a_gate_ptrs[base + i] : nullptr;
            gate_pack.b[i] =
                b_gate_ptrs != nullptr ? b_gate_ptrs[base + i] : nullptr;
            up_pack.a[i] = a_up_ptrs != nullptr ? a_up_ptrs[base + i] : nullptr;
            up_pack.b[i] = b_up_ptrs != nullptr ? b_up_ptrs[base + i] : nullptr;
            down_pack.a[i] =
                a_down_ptrs != nullptr ? a_down_ptrs[base + i] : nullptr;
            down_pack.b[i] =
                b_down_ptrs != nullptr ? b_down_ptrs[base + i] : nullptr;
        }
        const LoraPtrPack gate_a = pack_a_of(gate_pack, chunk_n);
        const LoraPtrPack up_a = pack_a_of(up_pack, chunk_n);
        const LoraPtrPack down_a = pack_a_of(down_pack, chunk_n);
        lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
            reinterpret_cast<const float*>(x_f32), n_tokens, d_model, gate_a, 0,
            segs, rank, z_gate);
        lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
            reinterpret_cast<const float*>(x_f32), n_tokens, d_model, up_a, 0,
            segs, rank, z_up);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 10000 + static_cast<int>(err); break; }

        w4a16_fwd_act_lora_generic_kernel<<<n_tokens, 256,
                                            shared_act_generic, stream>>>(
            reinterpret_cast<const float*>(x_f32), n_tokens, d_model, ptrs, segs,
            d_ff, group_size, rank, scaling, gate_pack, up_pack, z_gate, z_up,
            reinterpret_cast<float*>(workspace_f32));
        err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 20000 + static_cast<int>(err); break; }

        lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
            reinterpret_cast<const float*>(workspace_f32), n_tokens, d_ff,
            down_a, 0, segs, rank, z_down);
        err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 25000 + static_cast<int>(err); break; }

        w4a16_fwd_down_lora_generic_kernel<<<n_tokens, 256, 0, stream>>>(
            reinterpret_cast<const float*>(workspace_f32), n_tokens, d_model,
            ptrs, segs, d_ff, group_size, rank, scaling, down_pack, z_down,
            reinterpret_cast<float*>(out_y_f32));
        err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 30000 + static_cast<int>(err); break; }
    }
    cudaFreeAsync(z_scratch, stream);
    return rc;
}

EXPORT int moe_w4a16_swiglu_forward_batch_cuda(
    const void* x_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_y_f32,
    void* workspace_f32,
    void* stream_ptr) {
    return fwd_batch_dispatch_common(
        x_f32, n_tokens, d_model, packed_ptrs, scale_ptrs, token_starts,
        token_counts, n_segments, d_ff, group_size, out_y_f32, workspace_f32,
        stream_ptr);
}

EXPORT int moe_w4a16_swiglu_forward_lora_cuda(
    const void* x_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_y_f32,
    void* workspace_f32,
    void* stream_ptr,
    int rank,
    float scaling,
    const float* const* a_gate_ptrs,
    const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs,
    const float* const* b_up_ptrs,
    const float* const* a_down_ptrs,
    const float* const* b_down_ptrs) {
    return fwd_batch_lora_dispatch_common(
        x_f32, n_tokens, d_model, packed_ptrs, scale_ptrs, token_starts,
        token_counts, n_segments, d_ff, group_size, out_y_f32, workspace_f32,
        stream_ptr, rank, scaling, a_gate_ptrs, b_gate_ptrs, a_up_ptrs,
        b_up_ptrs, a_down_ptrs, b_down_ptrs);
}

EXPORT int moe_w4a16_swiglu_backward_cuda(
    const void* x_f32,
    const void* grad_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_dx_f32,
    void* workspace_f32,
    void* stream_ptr) {
    return bwd_dispatch_common(
        x_f32, grad_f32, n_tokens, d_model, packed_ptrs, scale_ptrs,
        token_starts, token_counts, n_segments, d_ff, group_size,
        out_dx_f32, workspace_f32, stream_ptr);
}

struct LoraBwdChunk {
    BwdSegments segs;
    BwdPtrPack ptrs;
    LoraPairPack gate;
    LoraPairPack up;
    LoraPairPack down;
    LoraGradPack g_a_gate;
    LoraGradPack g_b_gate;
    LoraGradPack g_a_up;
    LoraGradPack g_b_up;
    LoraGradPack g_a_down;
    LoraGradPack g_b_down;
};

static void fill_lora_bwd_chunk(
    LoraBwdChunk* c,
    int base,
    int chunk_n,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    const float* const* a_gate_ptrs,
    const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs,
    const float* const* b_up_ptrs,
    const float* const* a_down_ptrs,
    const float* const* b_down_ptrs,
    float* const* grad_a_gate_ptrs,
    float* const* grad_b_gate_ptrs,
    float* const* grad_a_up_ptrs,
    float* const* grad_b_up_ptrs,
    float* const* grad_a_down_ptrs,
    float* const* grad_b_down_ptrs) {
    c->segs.n = chunk_n;
    c->ptrs.n = chunk_n;
    for (int i = 0; i < chunk_n; ++i) {
        const int src = base + i;
        c->segs.starts[i] = token_starts[src];
        c->segs.counts[i] = token_counts[src];
        c->ptrs.packed[i] = static_cast<const uint8_t*>(packed_ptrs[src]);
        c->ptrs.scales[i] = static_cast<const uint16_t*>(scale_ptrs[src]);
        c->gate.a[i] = a_gate_ptrs != nullptr ? a_gate_ptrs[src] : nullptr;
        c->gate.b[i] = b_gate_ptrs != nullptr ? b_gate_ptrs[src] : nullptr;
        c->up.a[i] = a_up_ptrs != nullptr ? a_up_ptrs[src] : nullptr;
        c->up.b[i] = b_up_ptrs != nullptr ? b_up_ptrs[src] : nullptr;
        c->down.a[i] = a_down_ptrs != nullptr ? a_down_ptrs[src] : nullptr;
        c->down.b[i] = b_down_ptrs != nullptr ? b_down_ptrs[src] : nullptr;
        c->g_a_gate.p[i] =
            grad_a_gate_ptrs != nullptr ? grad_a_gate_ptrs[src] : nullptr;
        c->g_b_gate.p[i] =
            grad_b_gate_ptrs != nullptr ? grad_b_gate_ptrs[src] : nullptr;
        c->g_a_up.p[i] =
            grad_a_up_ptrs != nullptr ? grad_a_up_ptrs[src] : nullptr;
        c->g_b_up.p[i] =
            grad_b_up_ptrs != nullptr ? grad_b_up_ptrs[src] : nullptr;
        c->g_a_down.p[i] =
            grad_a_down_ptrs != nullptr ? grad_a_down_ptrs[src] : nullptr;
        c->g_b_down.p[i] =
            grad_b_down_ptrs != nullptr ? grad_b_down_ptrs[src] : nullptr;
    }
}

static bool chunk_pair_active(const LoraPairPack& pack, int chunk_n) {
    for (int i = 0; i < chunk_n; ++i) {
        if (pack.a[i] != nullptr && pack.b[i] != nullptr) return true;
    }
    return false;
}

static int bwd_lora_dispatch_common(
    const void* x_f32,
    const void* grad_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_dx_f32,
    void* workspace_f32,
    void* stream_ptr,
    int rank,
    float scaling,
    const float* const* a_gate_ptrs,
    const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs,
    const float* const* b_up_ptrs,
    const float* const* a_down_ptrs,
    const float* const* b_down_ptrs,
    float* const* grad_a_gate_ptrs,
    float* const* grad_b_gate_ptrs,
    float* const* grad_a_up_ptrs,
    float* const* grad_b_up_ptrs,
    float* const* grad_a_down_ptrs,
    float* const* grad_b_down_ptrs) {
    if (!lora_any_segment(a_gate_ptrs, b_gate_ptrs, a_up_ptrs, b_up_ptrs,
                          a_down_ptrs, b_down_ptrs, n_segments)) {
        return bwd_dispatch_common(
            x_f32, grad_f32, n_tokens, d_model, packed_ptrs, scale_ptrs,
            token_starts, token_counts, n_segments, d_ff, group_size,
            out_dx_f32, workspace_f32, stream_ptr);
    }
    if (rank <= 0 || rank > MOE_LORA_MAX_RANK) return 7;
    if (x_f32 == nullptr || grad_f32 == nullptr || out_dx_f32 == nullptr ||
        workspace_f32 == nullptr) {
        return 1;
    }
    if (n_tokens < 0 || d_model <= 0 || d_ff <= 0) return 2;
    if (n_segments < 0 || n_segments > 4096) return 3;
    if (group_size <= 0 || d_model % group_size != 0 || d_ff % group_size != 0) {
        return 4;
    }
    if (d_model % 2 != 0 || d_ff % 2 != 0) return 5;
    if (packed_ptrs == nullptr || scale_ptrs == nullptr ||
        token_starts == nullptr || token_counts == nullptr) {
        return 6;
    }
    if (n_tokens == 0 || n_segments == 0) return 0;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* g = reinterpret_cast<float*>(workspace_f32);
    float* u = g + static_cast<long long>(n_tokens) * d_ff;
    float* dh = u + static_cast<long long>(n_tokens) * d_ff;

    const bool fast8 = (d_model % 8 == 0) && (d_ff % 8 == 0) &&
                       (group_size % 8 == 0);
    int gs_shift = -1;
    for (int shift = 0; shift < 31; ++shift) {
        if ((1 << shift) == group_size) { gs_shift = shift; break; }
    }
    const bool use_fast = fast8 && gs_shift >= 0;

    cudaMemsetAsync(dh, 0,
                    static_cast<size_t>(n_tokens) * d_ff * sizeof(float), stream);
    cudaMemsetAsync(out_dx_f32, 0,
                    static_cast<size_t>(n_tokens) * d_model * sizeof(float),
                    stream);

    const size_t shared_gu_fast =
        static_cast<size_t>(BWD_BM * d_model) * sizeof(float);
    const size_t shared_gu_generic =
        static_cast<size_t>(d_model > d_ff ? d_model : d_ff) * sizeof(float);
    const size_t shared_dx_generic = static_cast<size_t>(2 * d_ff) * sizeof(float);
    const size_t shared_dx_fast =
        static_cast<size_t>(2 * BWD_BM * BWD_DX_CHUNK) * sizeof(float);
    if (shared_gu_fast > 48 * 1024) {
        cudaFuncSetAttribute(w4a16_bwd_gu_tiled_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_gu_fast));
    }
    if (shared_gu_generic > 48 * 1024) {
        cudaFuncSetAttribute(w4a16_bwd_gu_generic_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_gu_generic));
        cudaFuncSetAttribute(w4a16_bwd_dh_generic_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_gu_generic));
    }
    if (shared_dx_generic > 48 * 1024) {
        cudaFuncSetAttribute(w4a16_bwd_dx_generic_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(shared_dx_generic));
    }

    int dh_threads = ((d_ff + 7) / 8 + 31) / 32 * 32;
    if (dh_threads < 32) dh_threads = 32;
    if (dh_threads > 256) dh_threads = 256;
    const int dh_rblocks = (d_ff + dh_threads * 8 - 1) / (dh_threads * 8);
    int chunk_j = ((d_model + 15) / 16 + 31) / 32 * 32;
    if (chunk_j < 32) chunk_j = 32;
    if (chunk_j > d_model) chunk_j = d_model;
    const int j_chunks = (d_model + chunk_j - 1) / chunk_j;
    int dx_threads = ((d_model + 7) / 8 + 31) / 32 * 32;
    if (dx_threads < 32) dx_threads = 32;
    if (dx_threads > 256) dx_threads = 256;
    const int dx_cblocks = (d_model + dx_threads * 8 - 1) / (dx_threads * 8);
    int chunk_r = BWD_DX_CHUNK;
    if (chunk_r > d_ff) chunk_r = d_ff;
    const int r_chunks = (d_ff + chunk_r - 1) / chunk_r;

    // Small [P, rank] scratch: six projections.  The large 3*P*d_ff workspace
    // contract is unchanged by the LoRA entry point.
    const size_t z_elems =
        static_cast<size_t>(n_tokens) * static_cast<size_t>(rank);
    float* z_scratch = nullptr;
    cudaError_t alloc_err =
        cudaMallocAsync(&z_scratch, z_elems * 6 * sizeof(float), stream);
    if (alloc_err != cudaSuccess || z_scratch == nullptr) {
        return 8000 + static_cast<int>(alloc_err);
    }
    float* z_gate = z_scratch;
    float* z_up = z_gate + z_elems;
    float* d_down = z_up + z_elems;
    float* dg_b = d_down + z_elems;
    float* du_b = dg_b + z_elems;
    float* z_down = du_b + z_elems;
    // Reuse z_down as the h @ A_down^T scratch after d_down is consumed.
    float* z_dh = z_down;

    int rc = 0;

    // ---- Phase A: g/u, dh, and the input-side LoRA projections -------------
    for (int base = 0; base < n_segments; base += MOE_MAX_BWD_EXPERTS) {
        const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                ? (n_segments - base)
                                : MOE_MAX_BWD_EXPERTS;
        LoraBwdChunk ch;
        fill_lora_bwd_chunk(
            &ch, base, chunk_n, packed_ptrs, scale_ptrs, token_starts,
            token_counts, a_gate_ptrs, b_gate_ptrs, a_up_ptrs, b_up_ptrs,
            a_down_ptrs, b_down_ptrs, grad_a_gate_ptrs, grad_b_gate_ptrs,
            grad_a_up_ptrs, grad_b_up_ptrs, grad_a_down_ptrs, grad_b_down_ptrs);

        const bool has_gate = chunk_pair_active(ch.gate, chunk_n);
        const bool has_up = chunk_pair_active(ch.up, chunk_n);
        const bool has_down = chunk_pair_active(ch.down, chunk_n);
        const LoraPtrPack gate_a = pack_a_of(ch.gate, chunk_n);
        const LoraPtrPack gate_b = pack_b_of(ch.gate, chunk_n);
        const LoraPtrPack up_a = pack_a_of(ch.up, chunk_n);
        const LoraPtrPack up_b = pack_b_of(ch.up, chunk_n);
        const LoraPtrPack down_a = pack_a_of(ch.down, chunk_n);
        const LoraPtrPack down_b = pack_b_of(ch.down, chunk_n);
        if (has_gate) {
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model,
                gate_a, 0, ch.segs, rank, z_gate);
        }
        if (has_up) {
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model,
                up_a, 0, ch.segs, rank, z_up);
        }

        if (use_fast) {
            int n_tiles = 0;
            for (int i = 0; i < chunk_n; ++i) {
                n_tiles += (ch.segs.counts[i] + BWD_BM - 1) / BWD_BM;
            }
            if (n_tiles == 0) continue;
            w4a16_bwd_gu_tiled_kernel<<<n_tiles, 256, shared_gu_fast, stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model,
                ch.ptrs, ch.segs, d_ff, group_size, gs_shift, g, u);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 10000 + static_cast<int>(err); break; }
        } else {
            w4a16_bwd_gu_generic_kernel<<<n_tokens, 256, shared_gu_generic,
                                          stream>>>(
                reinterpret_cast<const float*>(x_f32), n_tokens, d_model,
                ch.ptrs, ch.segs, d_ff, group_size, g, u);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 10000 + static_cast<int>(err); break; }
        }

        // g += s * z_gate @ B_gate^T and u += s * z_up @ B_up^T.
        if (has_gate) {
            lora_project_b_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                z_gate, gate_b, ch.segs, n_tokens, rank, d_ff, 0, scaling, g);
        }
        if (has_up) {
            lora_project_b_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                z_up, up_b, ch.segs, n_tokens, rank, d_ff, 0, scaling, u);
        }

        if (has_down) {
            // d_down = grad @ B_down  (B_down is [d_model, rank]).
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                reinterpret_cast<const float*>(grad_f32), n_tokens, d_model,
                down_b, 1, ch.segs, rank, d_down);
        }

        if (use_fast) {
            int n_tiles = 0;
            for (int i = 0; i < chunk_n; ++i) {
                n_tiles += (ch.segs.counts[i] + BWD_BM - 1) / BWD_BM;
            }
            if (n_tiles == 0) continue;
            dim3 dh_grid(n_tiles, j_chunks, dh_rblocks);
            w4a16_bwd_dh_tiled_kernel<<<dh_grid, dh_threads, 0, stream>>>(
                reinterpret_cast<const float*>(grad_f32), n_tokens, d_model,
                ch.ptrs, ch.segs, d_ff, group_size, gs_shift, chunk_j, dh);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 20000 + static_cast<int>(err); break; }
        } else {
            w4a16_bwd_dh_generic_kernel<<<n_tokens, 256, shared_gu_generic,
                                          stream>>>(
                reinterpret_cast<const float*>(grad_f32), n_tokens, d_model,
                ch.ptrs, ch.segs, d_ff, group_size, dh);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 20000 + static_cast<int>(err); break; }
        }

        // dh += s * (grad @ B_down) @ A_down.
        if (has_down) {
            lora_project_b_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                d_down, down_a, ch.segs, n_tokens, rank, d_ff, 1, scaling, dh);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 25000 + static_cast<int>(err); break; }
    }

    if (rc == 0) {
        // (g, u, dh) -> (dg, du, h) in place, exactly once.
        const long long total =
            static_cast<long long>(n_tokens) * static_cast<long long>(d_ff);
        const int threads = 256;
        const long long blocks = (total + threads - 1) / threads;
        if (blocks > 0) {
            w4a16_bwd_lora_transform_kernel<<<static_cast<unsigned int>(blocks),
                                              threads, 0, stream>>>(g, u, dh,
                                                                    total);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) rc = 30000 + static_cast<int>(err);
        }
    }

    // ---- Phase B: dx, output-side LoRA projections and parameter grads -----
    for (int base = 0; base < n_segments && rc == 0;
         base += MOE_MAX_BWD_EXPERTS) {
        const int chunk_n = (n_segments - base) < MOE_MAX_BWD_EXPERTS
                                ? (n_segments - base)
                                : MOE_MAX_BWD_EXPERTS;
        LoraBwdChunk ch;
        fill_lora_bwd_chunk(
            &ch, base, chunk_n, packed_ptrs, scale_ptrs, token_starts,
            token_counts, a_gate_ptrs, b_gate_ptrs, a_up_ptrs, b_up_ptrs,
            a_down_ptrs, b_down_ptrs, grad_a_gate_ptrs, grad_b_gate_ptrs,
            grad_a_up_ptrs, grad_b_up_ptrs, grad_a_down_ptrs, grad_b_down_ptrs);
        const bool has_gate = chunk_pair_active(ch.gate, chunk_n);
        const bool has_up = chunk_pair_active(ch.up, chunk_n);
        const bool has_down = chunk_pair_active(ch.down, chunk_n);
        const LoraPtrPack gate_a = pack_a_of(ch.gate, chunk_n);
        const LoraPtrPack gate_b = pack_b_of(ch.gate, chunk_n);
        const LoraPtrPack up_a = pack_a_of(ch.up, chunk_n);
        const LoraPtrPack up_b = pack_b_of(ch.up, chunk_n);
        const LoraPtrPack down_a = pack_a_of(ch.down, chunk_n);

        if (use_fast) {
            int n_tiles = 0;
            for (int i = 0; i < chunk_n; ++i) {
                n_tiles += (ch.segs.counts[i] + BWD_BM - 1) / BWD_BM;
            }
            if (n_tiles == 0) continue;
            dim3 dx_grid(n_tiles, dx_cblocks, r_chunks);
            w4a16_bwd_dx_tiled_kernel<<<dx_grid, dx_threads, shared_dx_fast,
                                        stream>>>(
                g, u, dh, n_tokens, d_model, ch.ptrs, ch.segs, d_ff, group_size,
                gs_shift, chunk_r, 1, reinterpret_cast<float*>(out_dx_f32));
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 40000 + static_cast<int>(err); break; }
        } else {
            w4a16_bwd_dx_generic_kernel<<<n_tokens, 256, shared_dx_generic,
                                          stream>>>(
                g, u, dh, n_tokens, d_model, ch.ptrs, ch.segs, d_ff, group_size,
                1, reinterpret_cast<float*>(out_dx_f32));
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) { rc = 40000 + static_cast<int>(err); break; }
        }

        if (has_gate) {
            // dgB = dg @ B_gate (B_gate is [d_ff, rank]).
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                g, n_tokens, d_ff, gate_b, 1, ch.segs, rank, dg_b);
            // dx += s * dgB @ A_gate^T.
            lora_project_b_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                dg_b, gate_a, ch.segs, n_tokens, rank, d_model, 1, scaling,
                reinterpret_cast<float*>(out_dx_f32));
            // grad_A_gate += s * dgB^T @ x.
            const int grid = chunk_n * rank;
            lora_grad_a_seg_kernel<<<grid, 128, 0, stream>>>(
                dg_b, reinterpret_cast<const float*>(x_f32), ch.segs, rank,
                d_model, scaling, ch.g_a_gate);
            // grad_B_gate += s * dg^T @ z_gate.
            lora_grad_b_seg_kernel<<<chunk_n * d_ff, 128, 0, stream>>>(
                g, z_gate, ch.segs, d_ff, rank, scaling, ch.g_b_gate);
        }
        if (has_up) {
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                u, n_tokens, d_ff, up_b, 1, ch.segs, rank, du_b);
            lora_project_b_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                du_b, up_a, ch.segs, n_tokens, rank, d_model, 1, scaling,
                reinterpret_cast<float*>(out_dx_f32));
            const int grid = chunk_n * rank;
            lora_grad_a_seg_kernel<<<grid, 128, 0, stream>>>(
                du_b, reinterpret_cast<const float*>(x_f32), ch.segs, rank,
                d_model, scaling, ch.g_a_up);
            lora_grad_b_seg_kernel<<<chunk_n * d_ff, 128, 0, stream>>>(
                u, z_up, ch.segs, d_ff, rank, scaling, ch.g_b_up);
        }
        if (has_down) {
            // z_dh = h @ A_down^T.
            lora_project_a_seg_kernel<<<n_tokens, 128, 0, stream>>>(
                dh, n_tokens, d_ff, down_a, 0, ch.segs, rank, z_dh);
            // grad_B_down += s * grad^T @ z_dh.
            lora_grad_b_seg_kernel<<<chunk_n * d_model, 128, 0, stream>>>(
                reinterpret_cast<const float*>(grad_f32), z_dh, ch.segs,
                d_model, rank, scaling, ch.g_b_down);
            // grad_A_down += s * d_down^T @ h.
            const int grid = chunk_n * rank;
            lora_grad_a_seg_kernel<<<grid, 128, 0, stream>>>(
                d_down, dh, ch.segs, rank, d_ff, scaling, ch.g_a_down);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { rc = 50000 + static_cast<int>(err); break; }
    }

    cudaFreeAsync(z_scratch, stream);
    return rc;
}

EXPORT int moe_w4a16_swiglu_backward_lora_cuda(
    const void* x_f32,
    const void* grad_f32,
    int n_tokens,
    int d_model,
    const void* const* packed_ptrs,
    const void* const* scale_ptrs,
    const int* token_starts,
    const int* token_counts,
    int n_segments,
    int d_ff,
    int group_size,
    void* out_dx_f32,
    void* workspace_f32,
    void* stream_ptr,
    int rank,
    float scaling,
    const float* const* a_gate_ptrs,
    const float* const* b_gate_ptrs,
    const float* const* a_up_ptrs,
    const float* const* b_up_ptrs,
    const float* const* a_down_ptrs,
    const float* const* b_down_ptrs,
    float* const* grad_a_gate_ptrs,
    float* const* grad_b_gate_ptrs,
    float* const* grad_a_up_ptrs,
    float* const* grad_b_up_ptrs,
    float* const* grad_a_down_ptrs,
    float* const* grad_b_down_ptrs) {
    return bwd_lora_dispatch_common(
        x_f32, grad_f32, n_tokens, d_model, packed_ptrs, scale_ptrs,
        token_starts, token_counts, n_segments, d_ff, group_size, out_dx_f32,
        workspace_f32, stream_ptr, rank, scaling, a_gate_ptrs, b_gate_ptrs,
        a_up_ptrs, b_up_ptrs, a_down_ptrs, b_down_ptrs, grad_a_gate_ptrs,
        grad_b_gate_ptrs, grad_a_up_ptrs, grad_b_up_ptrs, grad_a_down_ptrs,
        grad_b_down_ptrs);
}

EXPORT int moe_cuda_device_info(int* major, int* minor, int* sm_count) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (major) *major = prop.major;
    if (minor) *minor = prop.minor;
    if (sm_count) *sm_count = prop.multiProcessorCount;
    return 0;
}

// ---------------------------------------------------------------------------
// Fused INT8 weight-only lm_head / dense GEMV (M <= 4 decode).
//
// One warp per output row; lanes read a coalesced 4-byte int8 chunk and four
// BF16 activations per step.  The per-output-channel scale is applied once at
// the end, so the 1 GB lm_head is read directly from int8 VRAM with no BF16
// materialisation and no PyTorch dispatch.  Training / M > 4 never reaches
// this kernel (l0_quantize.Int8Linear keeps the differentiable chunked path).
// ---------------------------------------------------------------------------
__global__ void int8_linear_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    const void* __restrict__ bias,
    int M,
    int N,
    int K,
    int per_channel,
    int bias_f32,
    __nv_bfloat16* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 8 + warp;
    const int m = blockIdx.y;
    if (row >= N || m >= M) return;

    const __nv_bfloat16* xr = x + static_cast<long long>(m) * K;
    const int8_t* wr = w + static_cast<long long>(row) * K;
    float acc = 0.0f;
    int k = lane * 4;
    for (; k + 3 < K; k += 128) {
        const int32_t w4 = *reinterpret_cast<const int32_t*>(wr + k);
        const __nv_bfloat162* xp =
            reinterpret_cast<const __nv_bfloat162*>(xr + k);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        acc = fmaf(static_cast<float>(static_cast<int8_t>(w4 & 0xFF)),
                   x0.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFF)),
                   x0.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFF)),
                   x1.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFF)),
                   x1.y, acc);
    }
    for (; k < K; ++k) {
        acc = fmaf(static_cast<float>(static_cast<int>(wr[k])),
                   __bfloat162float(xr[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        const float s = per_channel ? scale[row] : scale[0];
        float value = acc * s;
        if (bias != nullptr) {
            value += bias_f32
                         ? reinterpret_cast<const float*>(bias)[row]
                         : __bfloat162float(
                               reinterpret_cast<const __nv_bfloat16*>(bias)[row]);
        }
        out[static_cast<long long>(m) * N + row] = __float2bfloat16(value);
    }
}

EXPORT int moe_int8_linear_cuda(
    const void* x,
    const void* weight,
    const void* scale,
    const void* bias,
    int M,
    int N,
    int K,
    int per_channel,
    int bias_f32,
    void* out,
    void* stream_ptr) {
    if (x == nullptr || weight == nullptr || scale == nullptr || out == nullptr) {
        return 1;
    }
    if (M < 1 || M > 4 || N <= 0 || K <= 0 || (K & 3) != 0) return 2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const dim3 grid((N + 7) / 8, M);
    int8_linear_gemv_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const int8_t*>(weight),
        reinterpret_cast<const float*>(scale), bias, M, N, K,
        per_channel ? 1 : 0, bias_f32 ? 1 : 0,
        reinterpret_cast<__nv_bfloat16*>(out));
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10000 + static_cast<int>(err);
    return 0;
}

// ---------------------------------------------------------------------------
// Native 2Q/LRU decode planner + batched L2->L1 H2D + fused W4A16 launch.
//
// Python calls this once per MoE layer with the routed expert ids and the host
// pointers of the miss payloads.  The planner keeps the flat residency table,
// the fixed 2Q queues and the free-slot stack; the CUDA half stages all misses
// into one pinned block, issues a single contiguous H2D + per-slot D2D copies
// on the copy stream, then launches the existing fused W4A16 kernels.  The
// copy stream waits on the previous layer's compute watermark, so a victim slot
// is never overwritten while the previous kernel is still reading it.
// ---------------------------------------------------------------------------
struct MoePlannerHandle {
    moe_planner::DecodePlanner plan;
    cudaEvent_t compute_event = nullptr;
    cudaEvent_t copy_event = nullptr;
    bool has_compute_event = false;
    bool copy_pending = false;

    MoePlannerHandle(int layers, int experts, int slots, int policy,
                     float ratio, bool balanced, int target_per_layer,
                     int n_scratch, int stream_promote_after)
        : plan(layers, experts, slots, policy, ratio, balanced,
               target_per_layer, n_scratch, stream_promote_after) {}
};

static int launch_w4a16_pack(const void* x_bf16,
                             int d_model,
                             const uint8_t* const* packed_ptrs,
                             const float* weights,
                             int n_experts,
                             int d_ff,
                             void* out_f32,
                             void* act_bf16,
                             cudaStream_t stream) {
    if (x_bf16 == nullptr || out_f32 == nullptr || act_bf16 == nullptr) return 1;
    if (n_experts < 1 || n_experts > MOE_MAX_EXPERTS) return 2;
    if (d_model % 256 != 0 || d_ff % 256 != 0) return 3;
    if (packed_ptrs == nullptr || weights == nullptr) return 4;

    MoePtrPack pack;
    pack.n = n_experts;
    const long long packed_per =
        static_cast<long long>(d_ff) * d_model / 2;
    for (int e = 0; e < n_experts; ++e) {
        pack.packed[e] = packed_ptrs[e];
        pack.scales[e] = reinterpret_cast<const uint16_t*>(
            packed_ptrs[e] + 3 * packed_per);
        pack.weights[e] = weights[e];
    }
    const int total_act = n_experts * d_ff;
    const int blocks_act = (total_act + 7) / 8;
    const int blocks_down = (d_model + 7) / 8;
    const size_t shared_bytes =
        static_cast<size_t>(d_model > d_ff ? d_model : d_ff) * sizeof(float);
    w4a16_act_kernel<<<blocks_act, 256, shared_bytes, stream>>>(
        pack, reinterpret_cast<const __nv_bfloat16*>(x_bf16), d_model, d_ff,
        reinterpret_cast<__nv_bfloat16*>(act_bf16));
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return 10000 + static_cast<int>(err);
    w4a16_down_kernel<<<blocks_down, 256, shared_bytes, stream>>>(
        pack, reinterpret_cast<const __nv_bfloat16*>(act_bf16), d_model, d_ff,
        reinterpret_cast<float*>(out_f32));
    err = cudaGetLastError();
    if (err != cudaSuccess) return 20000 + static_cast<int>(err);
    return 0;
}

EXPORT void* moe_planner_create(
    int num_layers, int num_experts, int n_slots, int policy,
    float probation_ratio, int balanced, int target_per_layer, int n_scratch,
    int stream_promote_after) {
    if (num_layers <= 0 || num_experts <= 0 || n_slots <= 0) return nullptr;
    try {
        auto* handle = new MoePlannerHandle(
            num_layers, num_experts, n_slots, policy, probation_ratio,
            balanced != 0, target_per_layer, n_scratch,
            stream_promote_after);
        cudaEventCreateWithFlags(&handle->compute_event, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&handle->copy_event, cudaEventDisableTiming);
        return handle;
    } catch (...) {
        return nullptr;
    }
}

EXPORT void moe_planner_destroy(void* ptr) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return;
    if (handle->compute_event != nullptr) cudaEventDestroy(handle->compute_event);
    if (handle->copy_event != nullptr) cudaEventDestroy(handle->copy_event);
    delete handle;
}

EXPORT void moe_planner_reset(void* ptr) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return;
    handle->plan.reset();
    handle->has_compute_event = false;
    handle->copy_pending = false;
}

EXPORT int moe_planner_sync(
    void* ptr,
    const int8_t* loc,
    const int32_t* slot_layer,
    const int32_t* slot_expert,
    const int8_t* slot_state,
    const int8_t* slot_pinned,
    const int32_t* order,
    const int8_t* queue_id,
    int n_order) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    handle->plan.sync(loc, slot_layer, slot_expert, slot_state, slot_pinned,
                      order, queue_id, n_order);
    return 0;
}

EXPORT int moe_planner_export(
    void* ptr,
    int8_t* loc,
    int32_t* slot_layer,
    int32_t* slot_expert,
    int8_t* slot_state,
    int8_t* slot_pinned,
    int8_t* queue_id,
    int32_t* queue_pos,
    int32_t* free_ids,
    int* free_count) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    handle->plan.export_state(loc, slot_layer, slot_expert, slot_state,
                              slot_pinned, queue_id, queue_pos, free_ids,
                              free_count);
    return 0;
}

EXPORT int moe_planner_set_l2(
    void* ptr, int layer, int expert, int in_l2) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    handle->plan.set_l2(layer, expert, in_l2);
    return 0;
}

EXPORT int moe_planner_set_pinned(
    void* ptr, int layer, int expert, int pinned) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    handle->plan.set_pinned(layer, expert, pinned);
    return 0;
}

EXPORT void moe_planner_info(
    void* ptr, int* used, int* probation, int* protected_q, int* free_count,
    int* capacity_used) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return;
    if (used) *used = handle->plan.l1_used();
    if (probation) *probation = handle->plan.probation_size();
    if (protected_q) *protected_q = handle->plan.protected_size();
    if (free_count) *free_count = handle->plan.free_count();
    if (capacity_used) *capacity_used = handle->plan.pinned_count();
}

EXPORT void moe_planner_copy_loc(
    void* ptr, int8_t* out, int n) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr || out == nullptr) return;
    const int total = handle->plan.num_layers() * handle->plan.num_experts();
    if (n > total) n = total;
    memcpy(out, handle->plan.loc(), static_cast<size_t>(n));
}

EXPORT int moe_planner_classify(
    void* ptr, int layer, const int32_t* experts, int n_experts,
    int32_t* out_slot, int8_t* out_hit) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    handle->plan.classify(layer, experts, n_experts, out_slot, out_hit);
    return 0;
}

EXPORT int moe_planner_plan(
    void* ptr,
    int layer,
    const int32_t* experts,
    int n_experts,
    int32_t* out_slot,
    int8_t* out_hit,
    int8_t* out_tier,
    int8_t* out_scratch,
    int32_t* out_ev_layer,
    int32_t* out_ev_expert,
    int64_t* out_stats) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr) return 1;
    if (n_experts < 0) return 2;
    std::vector<moe_planner::EvictedKey> evicted(
        static_cast<size_t>(n_experts));
    moe_planner::Stats stats{};
    const int rc = handle->plan.plan(layer, experts, n_experts, out_slot,
                                     out_hit, out_tier, out_scratch,
                                     evicted.data(), &stats);
    if (out_ev_layer != nullptr) {
        for (int i = 0; i < n_experts; ++i) {
            out_ev_layer[i] = evicted[i].layer;
            out_ev_expert[i] = evicted[i].expert;
        }
    }
    if (out_stats != nullptr) {
        out_stats[0] = stats.hits;
        out_stats[1] = stats.misses;
        out_stats[2] = stats.evictions;
        out_stats[3] = stats.admissions;
        out_stats[4] = stats.l2_misses;
        out_stats[5] = stats.l3_misses;
    }
    return rc;
}

// Plan + stage all miss payloads + enqueue the L2/L3 -> L1 copies.  Returns:
//   0  success
//   1  invalid handle/arguments
//   2  a miss payload pointer is NULL (caller must materialise it and retry)
//   3  no evictable slot (all pinned)
//   4  the planner selected a wave-ring scratch slot but no scratch arena /
//      valid scratch stride was supplied
//   *  CUDA error codes
EXPORT int moe_cache_plan_and_copy_cuda(
    void* ptr,
    int layer,
    const int32_t* experts,
    int n_experts,
    const void* const* host_rows,
    int row_bytes,
    void* arena,
    long long slot_stride,
    void* scratch_arena,
    long long scratch_stride,
    void* pinned_stage,
    void* device_stage,
    void* copy_stream_ptr,
    void* compute_stream_ptr,
    int32_t* out_slot,
    int8_t* out_hit,
    int8_t* out_tier,
    int8_t* out_scratch,
    int32_t* out_ev_layer,
    int32_t* out_ev_expert,
    int64_t* out_stats) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr || experts == nullptr || n_experts <= 0 ||
        out_slot == nullptr || out_hit == nullptr || out_tier == nullptr ||
        out_scratch == nullptr) {
        return 1;
    }
    if (n_experts > 64) return 1;

    // A miss with a NULL source must not commit the plan: the caller reads the
    // cold L3 payload and retries with the same (unchanged) residency state.
    for (int i = 0; i < n_experts; ++i) {
        if (handle->plan.slot_for(layer, experts[i]) < 0 &&
            (host_rows == nullptr || host_rows[i] == nullptr)) {
            return 2;
        }
    }

    std::vector<moe_planner::EvictedKey> evicted(
        static_cast<size_t>(n_experts));
    moe_planner::Stats stats{};
    const int rc = handle->plan.plan(layer, experts, n_experts, out_slot,
                                     out_hit, out_tier, out_scratch,
                                     evicted.data(), &stats);
    if (out_ev_layer != nullptr) {
        for (int i = 0; i < n_experts; ++i) {
            out_ev_layer[i] = evicted[i].layer;
            out_ev_expert[i] = evicted[i].expert;
        }
    }
    if (out_stats != nullptr) {
        out_stats[0] = stats.hits;
        out_stats[1] = stats.misses;
        out_stats[2] = stats.evictions;
        out_stats[3] = stats.admissions;
        out_stats[4] = stats.l2_misses;
        out_stats[5] = stats.l3_misses;
    }
    if (rc != 0) return 3;
    // Streaming admission stores the excess expert in the wave-ring scratch
    // arena instead of evicting a hot resident.  The caller must provide that
    // arena whenever the plan reports a scratch slot.
    if (out_scratch != nullptr) {
        for (int i = 0; i < n_experts; ++i) {
            if (out_scratch[i] && (scratch_arena == nullptr ||
                                   scratch_stride < row_bytes)) {
                return 4;
            }
        }
    }
    if (stats.misses == 0 || pinned_stage == nullptr ||
        device_stage == nullptr || copy_stream_ptr == nullptr) {
        return 0;
    }

    cudaStream_t copy_stream =
        reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    cudaStream_t compute_stream =
        reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    // Victim safety: wait for the previous layer's fused kernel before any
    // slot is overwritten.  The shared-expert kernel of the *current* layer is
    // enqueued after that watermark, so it still overlaps this transfer.
    if (handle->has_compute_event && handle->compute_event != nullptr &&
        compute_stream != nullptr) {
        cudaStreamWaitEvent(copy_stream, handle->compute_event, 0);
    }

    int miss = 0;
    uint8_t* pin = static_cast<uint8_t*>(pinned_stage);
    uint8_t* dev = static_cast<uint8_t*>(device_stage);
    for (int i = 0; i < n_experts; ++i) {
        if (out_hit[i]) continue;
        if (host_rows == nullptr || host_rows[i] == nullptr) return 2;
        ++miss;
    }
    miss = 0;
    for (int i = 0; i < n_experts; ++i) {
        if (out_hit[i]) continue;
        memcpy(pin + static_cast<size_t>(miss) * row_bytes, host_rows[i],
               static_cast<size_t>(row_bytes));
        ++miss;
    }
    if (miss > 0) {
        cudaError_t err = cudaMemcpyAsync(
            dev, pin, static_cast<size_t>(miss) * row_bytes,
            cudaMemcpyHostToDevice, copy_stream);
        if (err != cudaSuccess) return 10000 + static_cast<int>(err);
        // WDDM does not reliably order a device-local fan-out behind an
        // earlier cross-stream event wait when the source block is a reused
        // staging buffer.  The bulk H2D still overlaps the shared expert
        // (enqueued before this call on the compute stream); joining here
        // costs ~1 ms/layer and removes any chance of the fused kernel reading
        // a half-written slot.
        err = cudaStreamSynchronize(copy_stream);
        if (err != cudaSuccess) return 12000 + static_cast<int>(err);
        int j = 0;
        for (int i = 0; i < n_experts; ++i) {
            if (out_hit[i]) continue;
            uint8_t* dst;
            if (out_scratch != nullptr && out_scratch[i]) {
                dst = static_cast<uint8_t*>(scratch_arena) +
                      static_cast<size_t>(out_slot[i]) * scratch_stride;
            } else {
                dst = static_cast<uint8_t*>(arena) +
                      static_cast<size_t>(out_slot[i]) * slot_stride;
            }
            err = cudaMemcpyAsync(dst, dev + static_cast<size_t>(j) * row_bytes,
                                  static_cast<size_t>(row_bytes),
                                  cudaMemcpyDeviceToDevice, compute_stream);
            if (err != cudaSuccess) return 11000 + static_cast<int>(err);
            ++j;
        }
        handle->copy_pending = false;
    }
    return 0;
}

EXPORT int moe_cache_launch_fused_cuda(
    void* ptr,
    const int32_t* slots,
    const int8_t* is_scratch,
    int n_experts,
    const float* weights,
    void* arena,
    long long slot_stride,
    void* scratch_arena,
    long long scratch_stride,
    int d_model,
    int d_ff,
    void* x_bf16,
    void* out_f32,
    void* act_bf16,
    void* compute_stream_ptr) {
    auto* handle = static_cast<MoePlannerHandle*>(ptr);
    if (handle == nullptr || slots == nullptr || weights == nullptr ||
        arena == nullptr) {
        return 1;
    }
    if (n_experts < 1 || n_experts > MOE_MAX_EXPERTS) return 2;
    const uint8_t* packed[MOE_MAX_EXPERTS];
    for (int i = 0; i < n_experts; ++i) {
        if (slots[i] < 0) return 3;
        bool scratch = is_scratch != nullptr && is_scratch[i] != 0;
        if (scratch && (scratch_arena == nullptr || scratch_stride <= 0)) {
            return 4;
        }
        packed[i] = static_cast<const uint8_t*>(scratch ? scratch_arena : arena) +
                    static_cast<size_t>(slots[i]) *
                        static_cast<size_t>(scratch ? scratch_stride
                                                    : slot_stride);
    }
    cudaStream_t compute_stream =
        reinterpret_cast<cudaStream_t>(compute_stream_ptr);
    // Re-assert the copy dependency immediately before the kernel launch.  On
    // WDDM a wait enqueued earlier can be coalesced away when the host returns
    // before the copy stream has processed it; the second wait is cheap and
    // guarantees the fused kernel never reads a half-copied arena slot.
    if (handle->copy_pending && handle->copy_event != nullptr &&
        compute_stream != nullptr) {
        cudaStreamWaitEvent(compute_stream, handle->copy_event, 0);
        handle->copy_pending = false;
    }
    const int rc = launch_w4a16_pack(x_bf16, d_model, packed, weights,
                                     n_experts, d_ff, out_f32, act_bf16,
                                     compute_stream);
    if (rc != 0) return rc;
    if (handle->compute_event != nullptr) {
        cudaEventRecord(handle->compute_event, compute_stream);
        handle->has_compute_event = true;
    }
    return 0;
}

// One-call variant used outside the profiler: plan + H2D + fused launch.
EXPORT int moe_cache_plan_and_launch_cuda(
    void* ptr,
    int layer,
    const int32_t* experts,
    int n_experts,
    const void* const* host_rows,
    int row_bytes,
    void* arena,
    long long slot_stride,
    void* scratch_arena,
    long long scratch_stride,
    void* pinned_stage,
    void* device_stage,
    void* x_bf16,
    const float* weights,
    int d_model,
    int d_ff,
    void* out_f32,
    void* act_bf16,
    void* copy_stream_ptr,
    void* compute_stream_ptr,
    int32_t* out_slot,
    int8_t* out_hit,
    int8_t* out_tier,
    int8_t* out_scratch,
    int32_t* out_ev_layer,
    int32_t* out_ev_expert,
    int64_t* out_stats) {
    const int rc = moe_cache_plan_and_copy_cuda(
        ptr, layer, experts, n_experts, host_rows, row_bytes, arena,
        slot_stride, scratch_arena, scratch_stride, pinned_stage, device_stage,
        copy_stream_ptr, compute_stream_ptr, out_slot, out_hit, out_tier,
        out_scratch, out_ev_layer, out_ev_expert, out_stats);
    if (rc != 0) return rc;
    return moe_cache_launch_fused_cuda(
        ptr, out_slot, out_scratch, n_experts, weights, arena, slot_stride,
        scratch_arena, scratch_stride, d_model, d_ff, x_bf16, out_f32,
        act_bf16, compute_stream_ptr);
}

#include <cuda_fp16.h>

// Each thread owns one group. Vector loads keep the common 32-value case
// to a single packed transaction and a single scale per thread.
template<class T>
__global__ void unpack_groups(const uint8_t* src, T* dst, size_t pitch,
                              size_t groups, size_t total, int group) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += size_t(blockDim.x) * gridDim.x) {
        const uint8_t* row = src + (i / groups) * pitch;
        size_t j = i % groups;
        float scale = float(T(float(reinterpret_cast<const __nv_bfloat16*>(
            row + groups * group / 2)[j])));
        for (int k = 0; k < group; k += 32) {
            uint4 bytes = *reinterpret_cast<const uint4*>(row + (j * group + k) / 2);
            const unsigned char* data = reinterpret_cast<const unsigned char*>(&bytes);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                alignas(16) T values[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int v = data[4*b+p];
                    values[2*p] = T(((v & 15)-8)*scale);
                    values[2*p+1] = T(((v >> 4)-8)*scale);
                }
                *reinterpret_cast<uint4*>(dst + i*group + k + b*8) =
                    *reinterpret_cast<uint4*>(values);
            }
        }
    }
}

template<class T>
__global__ void unpack_groups_ptrs(const uint8_t* const* src_ptrs, T* dst,
                                   size_t groups, size_t total, int group) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += size_t(blockDim.x) * gridDim.x) {
        const uint8_t* row = src_ptrs[i / groups];
        size_t j = i % groups;
        float scale = float(T(float(reinterpret_cast<const __nv_bfloat16*>(
            row + groups * group / 2)[j])));
        for (int k = 0; k < group; k += 32) {
            uint4 bytes = *reinterpret_cast<const uint4*>(row + (j * group + k) / 2);
            const unsigned char* data = reinterpret_cast<const unsigned char*>(&bytes);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                alignas(16) T values[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int v = data[4*b+p];
                    values[2*p] = T(((v & 15)-8)*scale);
                    values[2*p+1] = T(((v >> 4)-8)*scale);
                }
                *reinterpret_cast<uint4*>(dst + i*group + k + b*8) =
                    *reinterpret_cast<uint4*>(values);
            }
        }
    }
}

EXPORT int dequant_w4a16_to_bf16(const uint8_t* src, void* dst, size_t pitch,
    size_t rows, size_t proj, int group, int half_out, cudaStream_t stream) {
    if (!rows || !proj || group <= 0 || group % 32 || proj % group ||
        (uintptr_t(src) | uintptr_t(dst) | pitch) % 16) return cudaErrorInvalidValue;
    size_t groups = 3 * proj / group, total = rows * groups;
    int blocks = int(total > 65535*128 ? 65535 : (total+127)/128);
    if (half_out)
        unpack_groups<<<blocks,128,0,stream>>>(src, (__half*)dst, pitch, groups, total, group);
    else
        unpack_groups<<<blocks,128,0,stream>>>(src, (__nv_bfloat16*)dst, pitch, groups, total, group);
    return cudaGetLastError();
}

EXPORT int dequant_w4a16_ptrs_to_bf16(const uint8_t* const* src_ptrs, void* dst,
    size_t rows, size_t proj, int group, int half_out, cudaStream_t stream) {
    if (!src_ptrs || uintptr_t(src_ptrs) % 8 || !dst || !rows || !proj || group <= 0 || group % 32 || proj % group ||
        uintptr_t(dst) % 16) return cudaErrorInvalidValue;
    size_t groups = 3 * proj / group, total = rows * groups;
    int blocks = int(total > 65535*128 ? 65535 : (total+127)/128);
    if (half_out)
        unpack_groups_ptrs<<<blocks,128,0,stream>>>(src_ptrs, (__half*)dst, groups, total, group);
    else
        unpack_groups_ptrs<<<blocks,128,0,stream>>>(src_ptrs, (__nv_bfloat16*)dst, groups, total, group);
    return cudaGetLastError();
}

// Caller owns pinned storage through stream completion. Return 1 for batch,
// 0 for individual submission, negative runtime status on failure.
EXPORT int cuda_memcpy_batch_h2d_async(const void** dsts, const void** srcs,
    const size_t* sizes, int count, cudaStream_t stream, int prefer_overlap) {
#if CUDART_VERSION >= 13000
    if (count >= 2 && count <= 128 && prefer_overlap >= 0) {
        cudaMemcpyAttributes attrs{};
        attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
        if (prefer_overlap) attrs.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
        size_t index = 0;
        cudaError_t err = cudaMemcpyBatchAsync(const_cast<void**>(dsts),
            const_cast<void**>(srcs), const_cast<size_t*>(sizes), count,
            &attrs, &index, 1, stream);
        if (err == cudaSuccess) return 1;
        if (err != cudaErrorNotSupported && err != cudaErrorInvalidValue) return -int(err);
        cudaGetLastError();
    }
#endif
    for (int i = 0; i < count; ++i) {
        cudaError_t err = cudaMemcpyAsync(const_cast<void*>(dsts[i]), srcs[i],
            sizes[i], cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return -int(err);
    }
    return 0;
}

// Row strides also support the two halves of a packed grouped GEMM output.
template<bool VJP>
__global__ void wave_activation(const __nv_bfloat162* g, const __nv_bfloat162* u,
    const __nv_bfloat162* dh, __nv_bfloat162* out, int pairs, int stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= pairs) return;
    int t = blockIdx.y;
    float2 a = __bfloat1622float2(g[t*stride+c]);
    float2 b = __bfloat1622float2(u[t*stride+c]);
    float2 h = VJP ? __bfloat1622float2(dh[t*pairs+c]) : make_float2(1,1);
    float x = 1.f/(1.f+expf(-a.x)), y = 1.f/(1.f+expf(-a.y));
    if (VJP) {
        out[t*2*pairs+c] = __floats2bfloat162_rn(
            h.x*b.x*x*(1.f+a.x*(1.f-x)), h.y*b.y*y*(1.f+a.y*(1.f-y)));
        out[(t*2+1)*pairs+c] = __floats2bfloat162_rn(h.x*(a.x*x), h.y*(a.y*y));
    } else {
        out[t*pairs+c] = __floats2bfloat162_rn(a.x*x*b.x, a.y*y*b.y);
    }
}
EXPORT int fused_silu_mul_bf16(const __nv_bfloat162* g, const __nv_bfloat162* u,
    __nv_bfloat162* out, int t, int f, int stride, cudaStream_t stream) {
    wave_activation<false><<<dim3((f+255)/256,t),128,0,stream>>>(g,u,nullptr,out,f/2,stride/2);
    return cudaGetLastError();
}
EXPORT int fused_swiglu_vjp_act_bf16(const __nv_bfloat162* g, const __nv_bfloat162* u,
    const __nv_bfloat162* dh, __nv_bfloat162* out, int t, int f, int stride, cudaStream_t stream) {
    wave_activation<true><<<dim3((f+255)/256,t),128,0,stream>>>(g,u,dh,out,f/2,stride/2);
    return cudaGetLastError();
}
__global__ void wave_scatter(float* out, const long long* rows, const __nv_bfloat16* y,
    const void* w, int d, int bf, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= d || rows[t] < 0 || rows[t] >= n) return;
    float weight = bf ? __bfloat162float(((const __nv_bfloat16*)w)[t]) : ((const float*)w)[t];
    atomicAdd(out+rows[t]*d+c, __bfloat162float(y[t*d+c])*weight);
}
EXPORT int fused_weighted_scatter_add_bf16_to_f32(float* out, const long long* rows,
    const __nv_bfloat16* y, const void* w, int t, int d, int bf, int n, cudaStream_t stream) {
    wave_scatter<<<dim3((d+255)/256,t),256,0,stream>>>(out,rows,y,w,d,bf,n);
    return cudaGetLastError();
}

// One block per normalization group. Weight offsets repeat per hidden vector.
template<bool Back, int Threads, int Items>
__global__ void wave_rmsnorm(const __nv_bfloat162* x, const __nv_bfloat162* w,
    const __nv_bfloat162* dy, __nv_bfloat162* out, float* inv,
    int cols, int groups, float eps, int add_one) {
    const int t = threadIdx.x, row = blockIdx.x, pairs = cols / 2;
    const int base = row * pairs, wb = (row % groups) * pairs;
    float2 a[Items], g[Items];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = i * Threads + t;
        if (j < pairs) {
            a[i] = __bfloat1622float2(x[base+j]);
            float2 s = __bfloat1622float2(w[wb+j]);
            s.x += add_one;
            s.y += add_one;
            if (Back) {
                float2 d = __bfloat1622float2(dy[base+j]);
                g[i] = make_float2(d.x*s.x, d.y*s.y);
                sum += a[i].x*g[i].x + a[i].y*g[i].y;
            } else {
                g[i] = s;
                sum += a[i].x*a[i].x + a[i].y*a[i].y;
            }
        }
    }
    for (int k = 16; k; k >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, k);
    if (Threads > 32) {
        __shared__ float partial[Threads/32];
        if (!(t & 31)) partial[t/32] = sum;
        __syncthreads();
        // Repeat the partials in every subgroup so all lanes see the sum.
        sum = partial[t % (Threads/32)];
        for (int k = Threads/64; k; k >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, k);
    }
    float r = Back ? inv[row] : rsqrtf(sum / cols + eps);
    if (!Back && !t) inv[row] = r;
    float proj = (sum / cols) * r * r;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int j = i * Threads + t;
        if (j < pairs) {
            float2 v = a[i], h = g[i];
            out[base+j] = Back
                ? __floats2bfloat162_rn(r*(h.x-v.x*proj), r*(h.y-v.y*proj))
                : __floats2bfloat162_rn(v.x*r*h.x, v.y*r*h.y);
        }
    }
}

template<bool Back>
static int launch_rms(const __nv_bfloat162* x, const __nv_bfloat162* w,
    const __nv_bfloat162* dy, __nv_bfloat162* out, float* inv,
    int rows, int cols, int groups, float eps, int add_one, cudaStream_t stream) {
    if (cols <= 256)
        wave_rmsnorm<Back,32,4><<<rows,32,0,stream>>>(x,w,dy,out,inv,cols,groups,eps,add_one);
    else if (cols <= 2048)
        wave_rmsnorm<Back,256,4><<<rows,256,0,stream>>>(x,w,dy,out,inv,cols,groups,eps,add_one);
    else
        wave_rmsnorm<Back,512,8><<<rows,512,0,stream>>>(x,w,dy,out,inv,cols,groups,eps,add_one);
    return cudaGetLastError();
}

EXPORT int fused_rmsnorm_fwd_bf16(const __nv_bfloat162* x, const __nv_bfloat162* w,
    __nv_bfloat162* out, float* inv, int rows, int cols, int groups, float eps,
    int add_one, cudaStream_t stream) {
    return launch_rms<false>(x,w,nullptr,out,inv,rows,cols,groups,eps,add_one,stream);
}

EXPORT int fused_rmsnorm_bwd_dx_bf16(const __nv_bfloat162* dy, const __nv_bfloat162* x,
    const __nv_bfloat162* w, float* inv, __nv_bfloat162* dx, int rows, int cols,
    int groups, int add_one, cudaStream_t stream) {
    return launch_rms<true>(x,w,dy,dx,inv,rows,cols,groups,0.f,add_one,stream);
}

template<class Weight>
__global__ void hc_inject_kernel(const __nv_bfloat162* residual, const __nv_bfloat162* y,
                                 const Weight* w, __nv_bfloat162* out, int pairs) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= pairs) return;
    float2 v = __bfloat1622float2(y[t * pairs + d]);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int i = (4*t+s)*pairs+d;
        float2 r = __bfloat1622float2(residual[i]);
        float a = float(w[4*t+s]);
        out[i] = __floats2bfloat162_rn(fmaf(v.x,a,r.x), fmaf(v.y,a,r.y));
    }
}

EXPORT int fused_hc_inject_bf16(const __nv_bfloat162* r, const __nv_bfloat162* y,
                               const void* w, __nv_bfloat162* out, int rows, int width,
                               int fp32, cudaStream_t stream) {
    dim3 grid((width+511)/512, rows);
    if (fp32)
        hc_inject_kernel<<<grid,256,0,stream>>>(r,y,(const float*)w,out,width/2);
    else
        hc_inject_kernel<<<grid,256,0,stream>>>(r,y,(const __nv_bfloat16*)w,out,width/2);
    return cudaGetLastError();
}

template<class W>
__global__ void hc_grad_kernel(const __nv_bfloat16* g, const __nv_bfloat16* y,
                               const W* w, __nv_bfloat16* dy, W* dw, int width) {
    int t = blockIdx.x, lane = threadIdx.x;
    float partial[4] = {};
    __shared__ float sums[4][8];
    for (int d = lane; d < width; d += 256) {
        float v = float(y[t*width+d]), grad = 0;
        #pragma unroll
        for (int s=0; s<4; ++s) {
            float a = float(g[(4*t+s)*width+d]);
            grad += a * float(w[4*t+s]);
            partial[s] += a * v;
        }
        dy[t*width+d] = __float2bfloat16(grad);
    }
    #pragma unroll
    for (int s=0; s<4; ++s) {
        for (int j=16; j; j>>=1)
            partial[s] += __shfl_down_sync(0xffffffff,partial[s],j);
        if (lane%32 == 0) sums[s][lane/32] = partial[s];
    }
    __syncthreads();
    if (lane < 4) {
        float result = 0;
        for (int j=0; j<8; ++j) result += sums[lane][j];
        dw[4*t+lane] = W(result);
    }
}

EXPORT int hc_inject_backward(const __nv_bfloat16* g, const __nv_bfloat16* y,
                              const void* w, __nv_bfloat16* dy, void* dw,
                              int rows, int width, int fp32, cudaStream_t stream) {
    if (fp32)
        hc_grad_kernel<<<rows,256,0,stream>>>(g,y,(const float*)w,dy,(float*)dw,width);
    else
        hc_grad_kernel<<<rows,256,0,stream>>>(g,y,(const __nv_bfloat16*)w,dy,(__nv_bfloat16*)dw,width);
    return cudaGetLastError();
}

__device__ __forceinline__ float hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hc_round(float value) {
    return float(__float2bfloat16_rn(value));
}

// PyTorch evaluates sigmoid backward as (grad * (1 - s)) * s in BF16.
__device__ __forceinline__ float hc_logit_grad(float g, float x, float s) {
    return hc_round(hc_round(g * x) * hc_round(1.0f - s)) * s;
}

// Match eager BF16 sigmoid and product rounding before the FP32 reduction.
__global__ void hc_mix_fwd_kernel(const __nv_bfloat162* normed,
                                  const __nv_bfloat162* logits,
                                  __nv_bfloat162* mixed,
                                  int pairs) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= pairs) return;
    float acc_x = 0.0f, acc_y = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t i = size_t(4 * t + s) * pairs + d;
        float2 x = __bfloat1622float2(normed[i]);
        float2 l = __bfloat1622float2(logits[i]);
        acc_x += hc_round(hc_round(hc_sigmoid(l.x)) * x.x);
        acc_y += hc_round(hc_round(hc_sigmoid(l.y)) * x.y);
    }
    mixed[size_t(t) * pairs + d] = __floats2bfloat162_rn(0.25f * acc_x, 0.25f * acc_y);
}

EXPORT int fused_hc_mix_bf16(const __nv_bfloat162* normed,
                             const __nv_bfloat162* logits,
                             __nv_bfloat162* mixed,
                             int rows, int width, cudaStream_t stream) {
    if (rows <= 0 || rows > 65535 || width <= 0 || (width & 1)) return cudaErrorInvalidValue;
    int pairs = width / 2;
    dim3 grid((pairs + 255) / 256, rows);
    hc_mix_fwd_kernel<<<grid,256,0,stream>>>(normed, logits, mixed, pairs);
    return cudaGetLastError();
}

__global__ void hc_mix_bwd_kernel(const __nv_bfloat162* d_mixed,
                                  const __nv_bfloat162* normed,
                                  const __nv_bfloat162* logits,
                                  __nv_bfloat162* d_normed,
                                  __nv_bfloat162* d_logits,
                                  int pairs) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= pairs) return;
    float2 g = __bfloat1622float2(d_mixed[size_t(t) * pairs + d]);
    float gx = 0.25f * g.x, gy = 0.25f * g.y;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t i = size_t(4 * t + s) * pairs + d;
        float2 x = __bfloat1622float2(normed[i]);
        float2 l = __bfloat1622float2(logits[i]);
        float sx = hc_round(hc_sigmoid(l.x)), sy = hc_round(hc_sigmoid(l.y));
        d_normed[i] = __floats2bfloat162_rn(gx * sx, gy * sy);
        d_logits[i] = __floats2bfloat162_rn(hc_logit_grad(gx, x.x, sx),
                                            hc_logit_grad(gy, x.y, sy));
    }
}

EXPORT int hc_mix_backward(const __nv_bfloat162* d_mixed,
                           const __nv_bfloat162* normed,
                           const __nv_bfloat162* logits,
                           __nv_bfloat162* d_normed,
                           __nv_bfloat162* d_logits,
                           int rows, int width, cudaStream_t stream) {
    if (rows <= 0 || rows > 65535 || width <= 0 || (width & 1)) return cudaErrorInvalidValue;
    int pairs = width / 2;
    dim3 grid((pairs + 255) / 256, rows);
    hc_mix_bwd_kernel<<<grid,256,0,stream>>>(d_mixed, normed, logits, d_normed, d_logits, pairs);
    return cudaGetLastError();
}
