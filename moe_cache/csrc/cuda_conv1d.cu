// Fused causal depthwise 1D convolution kernels (fwd / bwd / cache update).
//
// Exact semantics:
//
//   acc = bias[c] + sum_{k=0}^{K-1} w[c, k] * x_pad[b, c, l - (K-1-k)*dilation]
//
// where out-of-range (negative) left indices contribute zero.  Accumulation is
// always float32 regardless of the payload dtype.  Optional SiLU:
//
//   out = acc / (1 + expf(-acc))
//
// The forward kernel walks the caller's logical [B, C, L] tensor through
// explicit element strides, so a `[B, L, C].transpose(1, 2)` channels-last
// tensor runs zero-copy (no `.contiguous()`).
//
// Build (same flags as cuda_w4a16.cu):
//   nvcc -O3 -std=c++17 -shared -arch=sm_120 -cudart static

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(_MSC_VER)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

template <typename T>
__device__ __forceinline__ float conv_load(const T* p);

template <>
__device__ __forceinline__ float conv_load<float>(const float* p) {
    return *p;
}

template <>
__device__ __forceinline__ float conv_load<__half>(const __half* p) {
    return __half2float(*p);
}

template <>
__device__ __forceinline__ float conv_load<__nv_bfloat16>(
    const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

template <typename T>
__device__ __forceinline__ void conv_store(T* p, float value);

template <>
__device__ __forceinline__ void conv_store<float>(float* p, float value) {
    *p = value;
}

template <>
__device__ __forceinline__ void conv_store<__half>(__half* p, float value) {
    *p = __float2half(value);
}

template <>
__device__ __forceinline__ void conv_store<__nv_bfloat16>(
    __nv_bfloat16* p, float value) {
    *p = __float2bfloat16(value);
}

__device__ __forceinline__ float conv_silu(float value) {
    return value / (1.0f + expf(-value));
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
template <typename T>
__global__ void conv1d_fwd_kernel(
    const T* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    T* __restrict__ out,
    int B, int C, int L, int K, int dilation,
    long long x_sb, long long x_sc, long long x_sl,
    long long o_sb, long long o_sc, long long o_sl,
    int silu_act) {
    const long long total = static_cast<long long>(B) * C * L;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         index < total;
         index += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long l = index % L;
        const long long c = (index / L) % C;
        const long long b = index / (static_cast<long long>(L) * C);

        float acc = bias != nullptr ? bias[c] : 0.0f;
        const float* wrow = weight + c * K;
        for (int k = 0; k < K; ++k) {
            const long long src = l - static_cast<long long>(K - 1 - k) * dilation;
            if (src < 0) {
                continue;
            }
            acc += wrow[k] * conv_load(x + b * x_sb + c * x_sc + src * x_sl);
        }
        if (silu_act != 0) {
            acc = conv_silu(acc);
        }
        conv_store(out + b * o_sb + c * o_sc + l * o_sl, acc);
    }
}

// ---------------------------------------------------------------------------
// backward: dy_pre = dout * d(silu)/d(pre) (or dout when silu_act == 0)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void conv1d_dy_pre_kernel(
    const T* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const T* __restrict__ dout,
    float* __restrict__ dy_pre,
    int B, int C, int L, int K, int dilation,
    long long x_sb, long long x_sc, long long x_sl,
    long long d_sb, long long d_sc, long long d_sl,
    int silu_act) {
    const long long total = static_cast<long long>(B) * C * L;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         index < total;
         index += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long l = index % L;
        const long long c = (index / L) % C;
        const long long b = index / (static_cast<long long>(L) * C);

        const float dy = conv_load(dout + b * d_sb + c * d_sc + l * d_sl);
        if (silu_act == 0) {
            dy_pre[index] = dy;
            continue;
        }
        float pre = bias != nullptr ? bias[c] : 0.0f;
        const float* wrow = weight + c * K;
        for (int k = 0; k < K; ++k) {
            const long long src = l - static_cast<long long>(K - 1 - k) * dilation;
            if (src < 0) {
                continue;
            }
            pre += wrow[k] * conv_load(x + b * x_sb + c * x_sc + src * x_sl);
        }
        const float sig = 1.0f / (1.0f + expf(-pre));
        dy_pre[index] = dy * (sig + pre * sig * (1.0f - sig));
    }
}

template <typename T>
__global__ void conv1d_bwd_dx_kernel(
    const float* __restrict__ weight,
    const float* __restrict__ dy_pre,
    T* __restrict__ dx,
    int B, int C, int L, int K, int dilation,
    long long o_sb, long long o_sc, long long o_sl) {
    const long long total = static_cast<long long>(B) * C * L;
    for (long long index = static_cast<long long>(blockIdx.x) * blockDim.x +
                           threadIdx.x;
         index < total;
         index += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long l = index % L;
        const long long c = (index / L) % C;
        const long long b = index / (static_cast<long long>(L) * C);

        const float* wrow = weight + c * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const long long src = l + static_cast<long long>(K - 1 - k) * dilation;
            if (src >= L) {
                continue;
            }
            const long long flat =
                b * static_cast<long long>(C) * L + c * L + src;
            acc += wrow[k] * dy_pre[flat];
        }
        conv_store(dx + b * o_sb + c * o_sc + l * o_sl, acc);
    }
}

__device__ __forceinline__ double block_sum_double(double value) {
    __shared__ double scratch[256];
    const int tid = static_cast<int>(threadIdx.x);
    scratch[tid] = value;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            scratch[tid] += scratch[tid + offset];
        }
        __syncthreads();
    }
    return scratch[0];
}

template <typename T>
__global__ void conv1d_bwd_dweight_kernel(
    const T* __restrict__ x,
    const float* __restrict__ dy_pre,
    float* __restrict__ dweight,
    int B, int C, int L, int K, int dilation,
    long long x_sb, long long x_sc, long long x_sl) {
    const int c = static_cast<int>(blockIdx.x) / K;
    const int k = static_cast<int>(blockIdx.x) % K;
    const long long total = static_cast<long long>(B) * L;
    const int shift = (K - 1 - k) * dilation;
    double sum = 0.0;
    for (long long flat = threadIdx.x; flat < total; flat += blockDim.x) {
        const long long l = flat % L;
        const long long b = flat / L;
        const long long src = l - shift;
        if (src < 0) {
            continue;
        }
        const float dy = dy_pre[b * static_cast<long long>(C) * L + c * L + l];
        sum += static_cast<double>(dy) *
               static_cast<double>(
                   conv_load(x + b * x_sb + c * x_sc + src * x_sl));
    }
    sum = block_sum_double(sum);
    if (threadIdx.x == 0) {
        atomicAdd(dweight + c * K + k, static_cast<float>(sum));
    }
}

__global__ void conv1d_bwd_dbias_kernel(
    const float* __restrict__ dy_pre,
    float* __restrict__ dbias,
    int B, int C, int L) {
    const int c = static_cast<int>(blockIdx.x);
    const long long total = static_cast<long long>(B) * L;
    double sum = 0.0;
    for (long long flat = threadIdx.x; flat < total; flat += blockDim.x) {
        const long long l = flat % L;
        const long long b = flat / L;
        sum += static_cast<double>(
            dy_pre[b * static_cast<long long>(C) * L + c * L + l]);
    }
    sum = block_sum_double(sum);
    if (threadIdx.x == 0) {
        atomicAdd(dbias + c, static_cast<float>(sum));
    }
}

// ---------------------------------------------------------------------------
// fused cache update: shift state in place, then conv the last L positions
// ---------------------------------------------------------------------------
template <typename T>
__global__ void conv1d_update_kernel(
    const T* __restrict__ x,
    T* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    T* __restrict__ out,
    int B, int C, int L, int state_len, int K,
    int silu_act) {
    const int bc = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bc >= B * C) {
        return;
    }
    const int c = bc % C;
    T* state = conv_state + static_cast<long long>(bc) * state_len;
    const T* src = x + static_cast<long long>(bc) * L;
    T* dst = out + static_cast<long long>(bc) * L;

    // Compute the last L outputs against the *pre-shift* cache.  A merged
    // cat(state, x) position m < state_len comes from the old state, and
    // m >= state_len from this wave's x.  This is what makes the fused update
    // bit-equivalent to cat + conv even when L > 1.
    const float* wrow = weight + c * K;
    for (int l = 0; l < L; ++l) {
        float acc = bias != nullptr ? bias[c] : 0.0f;
        for (int k = 0; k < K; ++k) {
            const int m = state_len + l - (K - 1 - k);
            if (m < 0) {
                continue;
            }
            const float value = m < state_len ? conv_load(state + m)
                                              : conv_load(src + (m - state_len));
            acc += wrow[k] * value;
        }
        if (silu_act != 0) {
            acc = conv_silu(acc);
        }
        conv_store(dst + l, acc);
    }

    // Shift / append in place afterwards: conv_state <- cat(state, x)[..., -state_len:].
    if (L >= state_len) {
        for (int i = 0; i < state_len; ++i) {
            state[i] = src[L - state_len + i];
        }
    } else {
        for (int i = 0; i < state_len - L; ++i) {
            state[i] = state[i + L];
        }
        for (int i = 0; i < L; ++i) {
            state[state_len - L + i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// host-side launch helpers
// ---------------------------------------------------------------------------
inline int conv_grid(long long total) {
    if (total <= 0) {
        return 0;
    }
    long long blocks = (total + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    return static_cast<int>(blocks);
}

inline cudaStream_t conv_stream(void* stream) {
    return reinterpret_cast<cudaStream_t>(stream);
}

template <typename T>
void launch_bwd_reductions(
    const void* x,
    const float* dy_pre,
    void* dweight_f32,
    void* dbias_f32,
    int B, int C, int L, int K, int dilation,
    long long x_sb, long long x_sc, long long x_sl,
    cudaStream_t s) {
    if (dweight_f32 != nullptr) {
        conv1d_bwd_dweight_kernel<T><<<C * K, 256, 0, s>>>(
            static_cast<const T*>(x), dy_pre,
            static_cast<float*>(dweight_f32), B, C, L, K, dilation, x_sb,
            x_sc, x_sl);
    }
    if (dbias_f32 != nullptr) {
        conv1d_bwd_dbias_kernel<<<C, 256, 0, s>>>(
            dy_pre, static_cast<float*>(dbias_f32), B, C, L);
    }
}

}  // namespace

EXPORT int moe_causal_conv1d_fwd_cuda(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int B,
    int C,
    int L,
    int K,
    int dilation,
    long long x_stride_b,
    long long x_stride_c,
    long long x_stride_l,
    long long out_stride_b,
    long long out_stride_c,
    long long out_stride_l,
    int silu_act,
    int dtype_code,
    void* stream) {
    if (B <= 0 || C <= 0 || L <= 0 || K <= 0) {
        return 0;
    }
    const int blocks = conv_grid(static_cast<long long>(B) * C * L);
    if (blocks == 0) {
        return 0;
    }
    const float* w = static_cast<const float*>(weight);
    const float* b = static_cast<const float*>(bias);
    cudaStream_t s = conv_stream(stream);
    switch (dtype_code) {
        case 0:
            conv1d_fwd_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(x), w, b, static_cast<float*>(out),
                B, C, L, K, dilation, x_stride_b, x_stride_c, x_stride_l,
                out_stride_b, out_stride_c, out_stride_l, silu_act);
            break;
        case 1:
            conv1d_fwd_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(x), w, b,
                static_cast<__half*>(out), B, C, L, K, dilation, x_stride_b,
                x_stride_c, x_stride_l, out_stride_b, out_stride_c,
                out_stride_l, silu_act);
            break;
        case 2:
            conv1d_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x), w, b,
                static_cast<__nv_bfloat16*>(out), B, C, L, K, dilation,
                x_stride_b, x_stride_c, x_stride_l, out_stride_b,
                out_stride_c, out_stride_l, silu_act);
            break;
        default:
            return 2;
    }
    return static_cast<int>(cudaGetLastError());
}

EXPORT int moe_causal_conv1d_bwd_cuda(
    const void* x,
    const void* weight,
    const void* bias,
    const void* dout,
    void* dx,
    void* dweight_f32,
    void* dbias_f32,
    int B,
    int C,
    int L,
    int K,
    int dilation,
    long long x_stride_b,
    long long x_stride_c,
    long long x_stride_l,
    long long dout_stride_b,
    long long dout_stride_c,
    long long dout_stride_l,
    long long dx_stride_b,
    long long dx_stride_c,
    long long dx_stride_l,
    int silu_act,
    int dtype_code,
    void* stream) {
    if (B <= 0 || C <= 0 || L <= 0 || K <= 0) {
        return 0;
    }
    const long long total = static_cast<long long>(B) * C * L;
    float* dy_pre = nullptr;
    cudaStream_t s = conv_stream(stream);
    bool async_alloc = true;
    if (cudaMallocAsync(reinterpret_cast<void**>(&dy_pre),
                        static_cast<size_t>(total) * sizeof(float), s) !=
        cudaSuccess) {
        async_alloc = false;
        (void)cudaGetLastError();
        if (cudaMalloc(reinterpret_cast<void**>(&dy_pre),
                       static_cast<size_t>(total) * sizeof(float)) !=
            cudaSuccess) {
            return static_cast<int>(cudaGetLastError());
        }
    }
    const float* w = static_cast<const float*>(weight);
    const float* b = static_cast<const float*>(bias);
    const int blocks = conv_grid(total);
    switch (dtype_code) {
        case 0:
            conv1d_dy_pre_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(x), w, b,
                static_cast<const float*>(dout), dy_pre, B, C, L, K,
                dilation, x_stride_b, x_stride_c, x_stride_l, dout_stride_b,
                dout_stride_c, dout_stride_l, silu_act);
            conv1d_bwd_dx_kernel<float><<<blocks, 256, 0, s>>>(
                w, dy_pre, static_cast<float*>(dx), B, C, L, K, dilation,
                dx_stride_b, dx_stride_c, dx_stride_l);
            launch_bwd_reductions<float>(
                x, dy_pre, dweight_f32, dbias_f32, B, C, L, K, dilation,
                x_stride_b, x_stride_c, x_stride_l, s);
            break;
        case 1:
            conv1d_dy_pre_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(x), w, b,
                static_cast<const __half*>(dout), dy_pre, B, C, L, K,
                dilation, x_stride_b, x_stride_c, x_stride_l, dout_stride_b,
                dout_stride_c, dout_stride_l, silu_act);
            conv1d_bwd_dx_kernel<__half><<<blocks, 256, 0, s>>>(
                w, dy_pre, static_cast<__half*>(dx), B, C, L, K, dilation,
                dx_stride_b, dx_stride_c, dx_stride_l);
            launch_bwd_reductions<__half>(
                x, dy_pre, dweight_f32, dbias_f32, B, C, L, K, dilation,
                x_stride_b, x_stride_c, x_stride_l, s);
            break;
        case 2:
            conv1d_dy_pre_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x), w, b,
                static_cast<const __nv_bfloat16*>(dout), dy_pre, B, C, L, K,
                dilation, x_stride_b, x_stride_c, x_stride_l, dout_stride_b,
                dout_stride_c, dout_stride_l, silu_act);
            conv1d_bwd_dx_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
                w, dy_pre, static_cast<__nv_bfloat16*>(dx), B, C, L, K,
                dilation, dx_stride_b, dx_stride_c, dx_stride_l);
            launch_bwd_reductions<__nv_bfloat16>(
                x, dy_pre, dweight_f32, dbias_f32, B, C, L, K, dilation,
                x_stride_b, x_stride_c, x_stride_l, s);
            break;
        default:
            if (async_alloc) {
                (void)cudaFreeAsync(dy_pre, s);
            } else {
                cudaFree(dy_pre);
            }
            return 2;
    }
    int rc = static_cast<int>(cudaGetLastError());
    if (async_alloc) {
        (void)cudaFreeAsync(dy_pre, s);
    } else {
        cudaFree(dy_pre);
    }
    return rc;
}

EXPORT int moe_causal_conv1d_update_cuda(
    const void* x,
    void* conv_state,
    const void* weight,
    const void* bias,
    void* out,
    int B,
    int C,
    int L,
    int state_len,
    int K,
    int silu_act,
    int dtype_code,
    void* stream) {
    if (B <= 0 || C <= 0 || L <= 0 || K <= 0 || state_len < K - 1) {
        return 2;
    }
    const int blocks = (B * C + 255) / 256;
    const float* w = static_cast<const float*>(weight);
    const float* b = static_cast<const float*>(bias);
    cudaStream_t s = conv_stream(stream);
    switch (dtype_code) {
        case 0:
            conv1d_update_kernel<float><<<blocks, 256, 0, s>>>(
                static_cast<const float*>(x), static_cast<float*>(conv_state),
                w, b, static_cast<float*>(out), B, C, L, state_len, K,
                silu_act);
            break;
        case 1:
            conv1d_update_kernel<__half><<<blocks, 256, 0, s>>>(
                static_cast<const __half*>(x),
                static_cast<__half*>(conv_state), w, b,
                static_cast<__half*>(out), B, C, L, state_len, K, silu_act);
            break;
        case 2:
            conv1d_update_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x),
                static_cast<__nv_bfloat16*>(conv_state), w, b,
                static_cast<__nv_bfloat16*>(out), B, C, L, state_len, K,
                silu_act);
            break;
        default:
            return 2;
    }
    return static_cast<int>(cudaGetLastError());
}
