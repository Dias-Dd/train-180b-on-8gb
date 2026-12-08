// Native AVX2 + OpenMP W4A16 (group_size=32) SwiGLU expert kernel.
//
// Computes, for a single token x[2048]:
//
//     out = sum_e  w_e * down_e( silu(gate_e @ x) * (up_e @ x) )
//
// directly from the packed int4 payloads that already live in the pinned L2
// host arena.  No PCIe transfer and no BF16 weight materialisation.
//
// Payload layout (identical to moe_cache.quantization / the compressed-tensors
// checkpoint):
//
//     [packed gate][packed up][packed down][gate bf16 scales][up scales][down scales]
//
// with two signed nibbles per byte: element 2j is the low nibble, 2j+1 the high
// nibble, stored biased by +8 (value = nibble - 8).  Eight consecutive nibbles
// form one int32, matching compressed-tensors' pack-quantized layout.
//
// Build: cl.exe /nologo /LD /O2 /openmp /arch:AVX2 /EHsc /std:c++17

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <mutex>
#include <omp.h>

#if defined(_MSC_VER)
#include <intrin.h>
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

inline float bf16_bits_to_float(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Round-to-nearest-even float32 -> bfloat16 -> float32.  Keeps the CPU kernel
// on the same activation grid as the BF16 reference path.
inline float round_bf16(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return value;  // NaN / Inf
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

#if defined(__AVX2__)

// Dot product of 32 consecutive int4 weights with 32 float activations.
// The group scale is applied once per 32-value group (the reference applies it
// per weight; the difference averages out over 3M weights and is far below the
// bf16 rounding of the projection output).  This keeps the kernel at memory
// bandwidth instead of ALU bound.
inline float dot32_avx2(const uint8_t* __restrict packed,
                        const float* __restrict x) {
    __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(pk, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask);
    __m128i q0 = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), _mm_set1_epi8(8));
    __m128i q1 = _mm_sub_epi8(_mm_unpackhi_epi8(lo, hi), _mm_set1_epi8(8));

    __m256 a0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),
                              _mm256_loadu_ps(x));
    __m256 a1 = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))),
        _mm256_loadu_ps(x + 8));
    __m256 a2 = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),
        _mm256_loadu_ps(x + 16));
    __m256 a3 = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))),
        _mm256_loadu_ps(x + 24));

    __m256 s01 = _mm256_add_ps(a0, a1);
    __m256 s23 = _mm256_add_ps(a2, a3);
    __m256 s = _mm256_add_ps(s01, s23);
    __m128 low = _mm256_castps256_ps128(s);
    __m128 high = _mm256_extractf128_ps(s, 1);
    low = _mm_add_ps(low, high);
    low = _mm_hadd_ps(low, low);
    low = _mm_hadd_ps(low, low);
    return _mm_cvtss_f32(low);
}

#else

inline float dot32_avx2(const uint8_t* __restrict packed,
                        const float* __restrict x) {
    float sum = 0.0f;
    for (int k = 0; k < 16; ++k) {
        uint8_t b = packed[k];
        int lo = static_cast<int>(b & 0x0F) - 8;
        int hi = static_cast<int>(b >> 4) - 8;
        sum = fmaf(static_cast<float>(lo), x[2 * k], sum);
        sum = fmaf(static_cast<float>(hi), x[2 * k + 1], sum);
    }
    return sum;
}

#endif

// One row of an int4 projection: cols weights, group_size weights per scale.
inline float row_dot(const uint8_t* __restrict packed,
                     const uint16_t* __restrict scales,
                     const float* __restrict x,
                     int cols,
                     int group_size) {
    const int chunks_per_scale = group_size / 32;
    const int chunks = cols / 32;
    float total = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        float partial = 0.0f;
        for (int k = 0; k < chunks_per_scale; ++k) {
            partial += dot32_avx2(packed + (c + k) * 16, x + (c + k) * 32);
        }
        total += partial * bf16_bits_to_float(scales[c / chunks_per_scale]);
        c += chunks_per_scale - 1;
    }
    return total;
}

// ---------------------------------------------------------------------------
// PLE (per-layer n-gram embedding) gather helpers
//
// Qwen4's PLE table is a set of 128 mmap'd safetensors shards (FP8).  A decode
// step needs only 16 rows of 128 values; the Python path used to compute every
// row offset and copy every slice through a Python loop.  The function below
// performs the shard lookup, byte-offset arithmetic, row copy and
// FP8/BF16 -> compute-dtype conversion in one C call, straight into the
// caller's reusable staging buffer.
// ---------------------------------------------------------------------------
inline float fp16_bits_to_float(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // Subnormal: normalise into a float32.
            int shift = 0;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                ++shift;
            }
            man &= 0x3FFu;
            bits = sign | static_cast<uint32_t>(127 - 15 - shift) << 23 |
                   man << 13;
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float fp8_e4m3_to_float(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    if (exp == 0xF && man == 0x7) {
        return NAN;  // E4M3FN NaN payloads
    }
    float value;
    if (exp == 0) {
        value = (static_cast<float>(man) / 8.0f) * 0.015625f;  // 2^-6
    } else {
        value = (1.0f + static_cast<float>(man) / 8.0f) *
                ldexpf(1.0f, exp - 7);
    }
    return sign ? -value : value;
}

inline float fp8_e5m2_to_float(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 2) & 0x1F;
    const int man = b & 0x3;
    if (exp == 0x1F) {
        return man ? NAN : (sign ? -INFINITY : INFINITY);
    }
    float value;
    if (exp == 0) {
        value = (static_cast<float>(man) / 4.0f) * 6.103515625e-05f;  // 2^-14
    } else {
        value = (1.0f + static_cast<float>(man) / 4.0f) *
                ldexpf(1.0f, exp - 15);
    }
    return sign ? -value : value;
}

inline const float* fp8_e4m3_table() {
    static float table[256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (int i = 0; i < 256; ++i) {
            table[i] = fp8_e4m3_to_float(static_cast<uint8_t>(i));
        }
    });
    return table;
}

inline const float* fp8_e5m2_table() {
    static float table[256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (int i = 0; i < 256; ++i) {
            table[i] = fp8_e5m2_to_float(static_cast<uint8_t>(i));
        }
    });
    return table;
}

inline uint16_t float_to_bf16_bits(float value) {
    const float rounded = round_bf16(value);
    uint32_t u;
    memcpy(&u, &rounded, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t float_to_fp16_bits(float value) {
    uint32_t u;
    memcpy(&u, &value, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half_man = man >> shift;
        // round to nearest even
        if ((man >> (shift - 1)) & 1u) {
            half_man += 1u;
        }
        return static_cast<uint16_t>(sign | half_man);
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u |
                                     (man ? 0x200u : 0u));
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    if ((man & 0x1FFFu) > 0x1000u ||
        ((man & 0x1FFFu) == 0x1000u && (half & 1u))) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

inline int ple_shard_of(int64_t gid,
                        const int64_t* starts,
                        const int32_t* rows,
                        int n_shards) {
    int lo = 0;
    int hi = n_shards - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (starts[mid] <= gid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if (gid < starts[lo] || gid >= starts[lo] + rows[lo]) {
        return -1;
    }
    return lo;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C ABI
// ---------------------------------------------------------------------------

// Gather rows from the mmap'd PLE shards and convert them to ``out_dtype``.
//
//   in_dtype : 0=BF16 1=FP16 2=FP32 3=FP8_E4M3 4=FP8_E5M2
//   out_dtype: 0=BF16 1=FP16 2=FP32
//
// ``out`` is the caller's reusable staging buffer (n_ids * cols * out_esize
// bytes).  The scale is applied on the BF16 grid, matching
// ``tensor.to(bfloat16) * scale`` in the Python reference.
EXPORT int moe_ple_gather_cpu(
    const int64_t* ids,
    int n_ids,
    const uint8_t* const* shard_ptrs,
    const int64_t* shard_starts,
    const int32_t* shard_rows,
    int n_shards,
    int row_bytes,
    int cols,
    int in_dtype,
    int out_dtype,
    float scale,
    void* out,
    int n_threads) {
    if (ids == nullptr || out == nullptr) return 1;
    if (n_ids < 0 || cols <= 0 || n_shards <= 0) return 2;
    if (shard_ptrs == nullptr || shard_starts == nullptr ||
        shard_rows == nullptr) {
        return 3;
    }
    if (in_dtype < 0 || in_dtype > 4 || out_dtype < 0 || out_dtype > 2) {
        return 4;
    }
    if (n_ids == 0) return 0;

    const int out_esize = out_dtype == 2 ? 4 : 2;
    const float* table =
        in_dtype == 3 ? fp8_e4m3_table()
                      : (in_dtype == 4 ? fp8_e5m2_table() : nullptr);

    if (n_threads <= 0) n_threads = omp_get_max_threads();
    const bool use_omp = n_ids >= 64;

#pragma omp parallel for schedule(static) num_threads(n_threads) if (use_omp)
    for (int i = 0; i < n_ids; ++i) {
        const int64_t gid = ids[i];
        const int shard = ple_shard_of(gid, shard_starts, shard_rows, n_shards);
        if (shard < 0) continue;
        const uint8_t* src =
            shard_ptrs[shard] + (gid - shard_starts[shard]) * row_bytes;
        uint8_t* dst = static_cast<uint8_t*>(out) +
                       static_cast<size_t>(i) * cols * out_esize;
        const bool plain_copy =
            scale == 1.0f && in_dtype == out_dtype && in_dtype != 3 &&
            in_dtype != 4;
        if (plain_copy) {
            memcpy(dst, src, static_cast<size_t>(cols) * out_esize);
            continue;
        }
        for (int j = 0; j < cols; ++j) {
            float value;
            switch (in_dtype) {
                case 0:
                    value = bf16_bits_to_float(
                        reinterpret_cast<const uint16_t*>(src)[j]);
                    break;
                case 1:
                    value = fp16_bits_to_float(
                        reinterpret_cast<const uint16_t*>(src)[j]);
                    break;
                case 2:
                    value = reinterpret_cast<const float*>(src)[j];
                    break;
                default:
                    value = table[src[j]];
                    break;
            }
            if (scale != 1.0f) {
                value = round_bf16(value) * scale;
            }
            if (out_dtype == 0) {
                reinterpret_cast<uint16_t*>(dst)[j] = float_to_bf16_bits(value);
            } else if (out_dtype == 1) {
                reinterpret_cast<uint16_t*>(dst)[j] = float_to_fp16_bits(value);
            } else {
                reinterpret_cast<float*>(dst)[j] = value;
            }
        }
    }
    return 0;
}
EXPORT int moe_w4a16_swiglu_cpu(
    const float* x,
    int d_model,
    const uint8_t* const* packed_ptrs,
    const uint16_t* const* scale_ptrs,
    const float* router_weights,
    int n_experts,
    int d_ff,
    int group_size,
    float* out,
    int n_threads,
    float* act_workspace) {
    if (x == nullptr || out == nullptr) {
        return 1;
    }
    if (n_experts < 0 || d_model <= 0 || d_ff <= 0) {
        return 2;
    }
    if (group_size != 32 && group_size % 32 != 0) {
        return 3;
    }
    if ((d_model & 31) != 0 || (d_ff & 31) != 0) {
        return 4;
    }
    if (n_experts == 0) {
        for (int j = 0; j < d_model; ++j) out[j] = 0.0f;
        return 0;
    }
    if (packed_ptrs == nullptr || scale_ptrs == nullptr ||
        router_weights == nullptr || act_workspace == nullptr) {
        return 5;
    }

    const int scales_gate = d_ff * d_model / group_size;
    const int scales_down = d_model * d_ff / group_size;
    const size_t packed_gate_row = static_cast<size_t>(d_model) / 2;
    const size_t packed_down_row = static_cast<size_t>(d_ff) / 2;
    const size_t scale_gate_row = static_cast<size_t>(d_model) / group_size;
    const size_t scale_down_row = static_cast<size_t>(d_ff) / group_size;
    // Scale block layout: [gate][up][down], each scales_* bf16 entries.
    const size_t scale_up_off = static_cast<size_t>(scales_gate);
    const size_t scale_down_off = 2 * static_cast<size_t>(scales_gate);

    if (n_threads <= 0) {
        n_threads = omp_get_max_threads();
    }

    // Phase 1: gate/up GEMV for every (expert, row) -> BF16-grid activation.
#pragma omp parallel for collapse(2) schedule(static) num_threads(n_threads)
    for (int e = 0; e < n_experts; ++e) {
        for (int r = 0; r < d_ff; ++r) {
            const uint8_t* base = packed_ptrs[e];
            const uint8_t* pg = base + static_cast<size_t>(r) * packed_gate_row;
            const uint8_t* pu = pg + packed_gate_row * d_ff;
            const uint16_t* sg = scale_ptrs[e] +
                                 static_cast<size_t>(r) * scale_gate_row;
            const uint16_t* su = sg + scale_up_off;
            float g = row_dot(pg, sg, x, d_model, group_size);
            float u = row_dot(pu, su, x, d_model, group_size);
            // Match the BF16 reference: round g/u to bf16, silu in bf16 grid,
            // multiply, round the product to bf16 for the down projection.
            g = round_bf16(g);
            u = round_bf16(u);
            float silu = round_bf16(g / (1.0f + expf(-g)));
            act_workspace[static_cast<size_t>(e) * d_ff + r] =
                round_bf16(silu * u);
        }
    }

    // Phase 2: down GEMV and canonical-order weighted accumulation.
#pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int j = 0; j < d_model; ++j) {
        float total = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            const uint8_t* base = packed_ptrs[e];
            const uint8_t* pd = base + static_cast<size_t>(d_ff) * packed_gate_row * 2;
            const uint8_t* row = pd + static_cast<size_t>(j) * packed_down_row;
            const uint16_t* sd = scale_ptrs[e] + scale_down_off +
                                 static_cast<size_t>(j) * scale_down_row;
            const float* act = act_workspace + static_cast<size_t>(e) * d_ff;
            float d = row_dot(row, sd, act, d_ff, group_size);
            // Match the reference's bf16 elementwise chain exactly:
            // y=bf16(bmm); y=bf16(y*w); out=bf16(out+y).
            float w = round_bf16(router_weights[e]);
            total = round_bf16(total + round_bf16(w * round_bf16(d)));
        }
        out[j] = total;
    }
    return 0;
}

// Small capability probe used by tests / the build report.
EXPORT int moe_native_cpu_features(void) {
    int flags = 0;
#if defined(__AVX2__)
    flags |= 1;
#endif
#if defined(__FMA__)
    flags |= 2;
#endif
#ifdef _OPENMP
    flags |= 4;
#endif
    return flags;
}

EXPORT int moe_native_omp_max_threads(void) {
    return omp_get_max_threads();
}
