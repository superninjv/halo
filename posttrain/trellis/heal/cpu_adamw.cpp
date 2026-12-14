// SPDX-License-Identifier: FSL-1.1-ALv2
// High-bandwidth multi-threaded C++/OpenMP CPU optimizer kernels for Trellis QAH offload.
//
// Compiled JIT with `g++ -O3 -march=native -fopenmp -shared -fPIC` so AVX2 / AVX-512 / FMA
// vectorization automatically matches the host CPU (EPYC Genoa/Turin, Xeon, Ryzen).
//
// Eliminates GPU<->CPU PCIe round-trips during AdamW by performing:
//   1. BF16 -> FP32/BF16 gradient accumulation + exact squared L2 norm directly in host RAM.
//   2. Lossless FP32 AdamW OR compact INT16 delta_u + block-128 8-bit m/sqrt(v) AdamW
//      directly in host RAM, running asynchronously on CPU cores while GPUs start step t+1!

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Explicit thread count for all OpenMP regions in this library so calling
// `torch.set_num_threads(1)` elsewhere (e.g. `import halo` or `torchrun`)
// cannot silently throttle host AdamW / BF16 norm back down to 1 thread.
static std::atomic<int> g_cpu_adamw_threads{0};

static inline int effective_num_threads() {
    int n = g_cpu_adamw_threads.load(std::memory_order_relaxed);
    if (n > 0) {
        return n;
    }
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t fp32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    // Round-to-nearest-even.
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal half -> normal float32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t hmant = (mant + round_bit) >> shift;
        return static_cast<uint16_t>(sign | hmant);
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16
    }
    uint32_t round_bits = mant & 0x1FFFu;
    uint32_t hmant = mant >> 13;
    if (round_bits > 0x1000u || (round_bits == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hmant);
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

template <bool NeedClipMask>
static float adamw_step_int16_impl(
    int16_t* __restrict__ delta_u_i16,
    int8_t* __restrict__ m_q,
    uint16_t* __restrict__ m_s_f16,
    uint8_t* __restrict__ sv_q,
    uint16_t* __restrict__ sv_s_f16,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    int64_t n_blocks,
    int32_t block_size,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float du_deq = delta_u_max / 32767.0f;
    const float du_qnt = 32767.0f / delta_u_max;
    const int n_thr = effective_num_threads();
    float global_max_du = 0.0f;

#pragma omp parallel for num_threads(n_thr) reduction(max : global_max_du) schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t base = b * static_cast<int64_t>(block_size);
        int16_t* __restrict__ du_p = delta_u_i16 + base;
        int8_t* __restrict__ mq_p = m_q + base;
        uint8_t* __restrict__ svq_p = sv_q + base;
        uint16_t* __restrict__ gr_p = grad_bf16 + base;

        const float ms_in = std::max(fp16_to_fp32(m_s_f16[b]), 1e-12f) * (1.0f / 127.0f);
        const float svs_in = std::max(fp16_to_fp32(sv_s_f16[b]), 1e-12f) * (1.0f / 255.0f);

        alignas(64) float m_buf[256];
        alignas(64) float sv_buf[256];
        float m_amax = 1e-12f;
        float sv_amax = 1e-12f;
        float block_max_du = 0.0f;

        if constexpr (!NeedClipMask) {
#pragma omp simd reduction(max : m_amax, sv_amax, block_max_du)
            for (int32_t j = 0; j < block_size; ++j) {
                float du = static_cast<float>(du_p[j]) * du_deq;
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float m = static_cast<float>(mq_p[j]) * ms_in;
                float sv = static_cast<float>(svq_p[j]) * svs_in;
                float v = sv * sv;

                m = beta1 * m + one_m_b1 * g;
                v = beta2 * v + one_m_b2 * g * g;
                float sv_new = std::sqrt(v > 0.0f ? v : 0.0f);
                float denom = sv_new * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);

                int32_t qi = static_cast<int32_t>(std::nearbyintf(du_new * du_qnt));
                qi = qi < -32767 ? -32767 : (qi > 32767 ? 32767 : qi);
                du_p[j] = static_cast<int16_t>(qi);
                // Measure stored quantized |delta_u| so deferred STE clip mask never misses 0.5 rounding up!
                float adu = std::fabs(static_cast<float>(qi) * du_deq);
                block_max_du = adu > block_max_du ? adu : block_max_du;

                m_buf[j] = m;
                sv_buf[j] = sv_new;
                float am = std::fabs(m);
                m_amax = am > m_amax ? am : m_amax;
                sv_amax = sv_new > sv_amax ? sv_new : sv_amax;
            }
        } else {
            const int16_t* __restrict__ z_p = z_i16 + base;
            for (int32_t j = 0; j < block_size; ++j) {
                float du = static_cast<float>(du_p[j]) * du_deq;
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float u_lat = flat_table[static_cast<int32_t>(z_p[j])] + du;
                if (std::fabs(u_lat) > clip_max) {
                    g = 0.0f;
                }

                float m = static_cast<float>(mq_p[j]) * ms_in;
                float sv = static_cast<float>(svq_p[j]) * svs_in;
                float v = sv * sv;

                m = beta1 * m + one_m_b1 * g;
                v = beta2 * v + one_m_b2 * g * g;
                float sv_new = std::sqrt(v > 0.0f ? v : 0.0f);
                float denom = sv_new * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);

                int32_t qi = static_cast<int32_t>(std::nearbyintf(du_new * du_qnt));
                qi = qi < -32767 ? -32767 : (qi > 32767 ? 32767 : qi);
                du_p[j] = static_cast<int16_t>(qi);
                float adu = std::fabs(static_cast<float>(qi) * du_deq);
                block_max_du = adu > block_max_du ? adu : block_max_du;

                m_buf[j] = m;
                sv_buf[j] = sv_new;
                float am = std::fabs(m);
                m_amax = am > m_amax ? am : m_amax;
                sv_amax = sv_new > sv_amax ? sv_new : sv_amax;
            }
        }

        if (block_max_du > global_max_du) global_max_du = block_max_du;

        uint16_t ms_h = fp32_to_fp16(m_amax);
        uint16_t svs_h = fp32_to_fp16(sv_amax);
        m_s_f16[b] = ms_h;
        sv_s_f16[b] = svs_h;
        const float ms_inv = 127.0f / std::max(fp16_to_fp32(ms_h), 1e-12f);
        const float svs_inv = 255.0f / std::max(fp16_to_fp32(svs_h), 1e-12f);

#pragma omp simd
        for (int32_t j = 0; j < block_size; ++j) {
            int32_t qm = static_cast<int32_t>(std::nearbyintf(m_buf[j] * ms_inv));
            qm = qm < -127 ? -127 : (qm > 127 ? 127 : qm);
            mq_p[j] = static_cast<int8_t>(qm);

            int32_t qsv = static_cast<int32_t>(std::nearbyintf(sv_buf[j] * svs_inv));
            qsv = qsv < 0 ? 0 : (qsv > 255 ? 255 : qsv);
            svq_p[j] = static_cast<uint8_t>(qsv);
        }
    }
    return global_max_du;
}

template <bool NeedClipMask>
static float adamw_step_int16_per_expert_impl(
    int16_t* __restrict__ delta_u_i16,
    int8_t* __restrict__ m_q,
    uint16_t* __restrict__ m_s_f16,
    uint8_t* __restrict__ sv_q,
    uint16_t* __restrict__ sv_s_f16,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ active_step_sizes,
    const float* __restrict__ active_inv_sqrt_bc2,
    uint8_t* __restrict__ expert_nonzero_residual,
    int32_t n_active,
    int64_t blocks_per_expert,
    int32_t block_size,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float du_deq = delta_u_max / 32767.0f;
    const float du_qnt = 32767.0f / delta_u_max;
    const int64_t total_blocks = static_cast<int64_t>(n_active) * blocks_per_expert;
    const int n_thr = effective_num_threads();
    float global_max_du = 0.0f;

#pragma omp parallel for num_threads(n_thr) reduction(max : global_max_du) schedule(static)
    for (int64_t idx = 0; idx < total_blocks; ++idx) {
        const int32_t a_i = static_cast<int32_t>(idx / blocks_per_expert);
        const int64_t lb = idx - static_cast<int64_t>(a_i) * blocks_per_expert;
        const int32_t e = active_experts[a_i];
        const float step_size = active_step_sizes[a_i];
        const float inv_sqrt_bc2 = active_inv_sqrt_bc2[a_i];
        const int64_t b = static_cast<int64_t>(e) * blocks_per_expert + lb;
        const int64_t base = b * static_cast<int64_t>(block_size);

        int16_t* __restrict__ du_p = delta_u_i16 + base;
        int8_t* __restrict__ mq_p = m_q + base;
        uint8_t* __restrict__ svq_p = sv_q + base;
        uint16_t* __restrict__ gr_p = grad_bf16 + base;

        const float ms_in = std::max(fp16_to_fp32(m_s_f16[b]), 1e-12f) * (1.0f / 127.0f);
        const float svs_in = std::max(fp16_to_fp32(sv_s_f16[b]), 1e-12f) * (1.0f / 255.0f);

        alignas(64) float m_buf[256];
        alignas(64) float sv_buf[256];
        float m_amax = 1e-12f;
        float sv_amax = 1e-12f;
        float block_max_du = 0.0f;
        int32_t or_qi = 0;

        if constexpr (!NeedClipMask) {
#pragma omp simd reduction(max : m_amax, sv_amax, block_max_du) reduction(| : or_qi)
            for (int32_t j = 0; j < block_size; ++j) {
                float du = static_cast<float>(du_p[j]) * du_deq;
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float m = static_cast<float>(mq_p[j]) * ms_in;
                float sv = static_cast<float>(svq_p[j]) * svs_in;
                float v = sv * sv;

                m = beta1 * m + one_m_b1 * g;
                v = beta2 * v + one_m_b2 * g * g;
                float sv_new = std::sqrt(v > 0.0f ? v : 0.0f);
                float denom = sv_new * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);

                int32_t qi = static_cast<int32_t>(std::nearbyintf(du_new * du_qnt));
                qi = qi < -32767 ? -32767 : (qi > 32767 ? 32767 : qi);
                du_p[j] = static_cast<int16_t>(qi);
                or_qi |= qi;
                float adu = std::fabs(static_cast<float>(qi) * du_deq);
                block_max_du = adu > block_max_du ? adu : block_max_du;

                m_buf[j] = m;
                sv_buf[j] = sv_new;
                float am = std::fabs(m);
                m_amax = am > m_amax ? am : m_amax;
                sv_amax = sv_new > sv_amax ? sv_new : sv_amax;
            }
        } else {
            const int16_t* __restrict__ z_p = z_i16 + base;
            for (int32_t j = 0; j < block_size; ++j) {
                float du = static_cast<float>(du_p[j]) * du_deq;
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float u_lat = flat_table[static_cast<int32_t>(z_p[j])] + du;
                if (std::fabs(u_lat) > clip_max) {
                    g = 0.0f;
                }

                float m = static_cast<float>(mq_p[j]) * ms_in;
                float sv = static_cast<float>(svq_p[j]) * svs_in;
                float v = sv * sv;

                m = beta1 * m + one_m_b1 * g;
                v = beta2 * v + one_m_b2 * g * g;
                float sv_new = std::sqrt(v > 0.0f ? v : 0.0f);
                float denom = sv_new * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);

                int32_t qi = static_cast<int32_t>(std::nearbyintf(du_new * du_qnt));
                qi = qi < -32767 ? -32767 : (qi > 32767 ? 32767 : qi);
                du_p[j] = static_cast<int16_t>(qi);
                or_qi |= qi;
                float adu = std::fabs(static_cast<float>(qi) * du_deq);
                block_max_du = adu > block_max_du ? adu : block_max_du;

                m_buf[j] = m;
                sv_buf[j] = sv_new;
                float am = std::fabs(m);
                m_amax = am > m_amax ? am : m_amax;
                sv_amax = sv_new > sv_amax ? sv_new : sv_amax;
            }
        }

        if (block_max_du > global_max_du) global_max_du = block_max_du;
        if (or_qi != 0 && !expert_nonzero_residual[e]) {
            expert_nonzero_residual[e] = 1;
        }

        uint16_t ms_h = fp32_to_fp16(m_amax);
        uint16_t svs_h = fp32_to_fp16(sv_amax);
        m_s_f16[b] = ms_h;
        sv_s_f16[b] = svs_h;
        const float ms_inv = 127.0f / std::max(fp16_to_fp32(ms_h), 1e-12f);
        const float svs_inv = 255.0f / std::max(fp16_to_fp32(svs_h), 1e-12f);

#pragma omp simd
        for (int32_t j = 0; j < block_size; ++j) {
            int32_t qm = static_cast<int32_t>(std::nearbyintf(m_buf[j] * ms_inv));
            qm = qm < -127 ? -127 : (qm > 127 ? 127 : qm);
            mq_p[j] = static_cast<int8_t>(qm);

            int32_t qsv = static_cast<int32_t>(std::nearbyintf(sv_buf[j] * svs_inv));
            qsv = qsv < 0 ? 0 : (qsv > 255 ? 255 : qsv);
            svq_p[j] = static_cast<uint8_t>(qsv);
        }
    }
    return global_max_du;
}

template <bool NeedClipMask>
static float adamw_step_fp32_impl(
    float* __restrict__ delta_u_f32,
    float* __restrict__ m_f32,
    float* __restrict__ v_f32,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    int64_t n,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const int n_thr = effective_num_threads();
    float global_max_du = 0.0f;

    if constexpr (!NeedClipMask) {
#pragma omp parallel for simd num_threads(n_thr) reduction(max : global_max_du) schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            float du = delta_u_f32[i];
            float g = bf16_to_fp32(grad_bf16[i]) * grad_scale;
            grad_bf16[i] = 0;

            float m = beta1 * m_f32[i] + one_m_b1 * g;
            float v = beta2 * v_f32[i] + one_m_b2 * g * g;
            m_f32[i] = m;
            v_f32[i] = v;

            float denom = std::sqrt(v > 0.0f ? v : 0.0f) * inv_sqrt_bc2 + eps;
            float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);
            delta_u_f32[i] = du_new;

            float adu = std::fabs(du_new);
            global_max_du = adu > global_max_du ? adu : global_max_du;
        }
    } else {
#pragma omp parallel for num_threads(n_thr) reduction(max : global_max_du) schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            float du = delta_u_f32[i];
            float g = bf16_to_fp32(grad_bf16[i]) * grad_scale;
            grad_bf16[i] = 0;

            float u_lat = flat_table[static_cast<int32_t>(z_i16[i])] + du;
            if (std::fabs(u_lat) > clip_max) {
                g = 0.0f;
            }

            float m = beta1 * m_f32[i] + one_m_b1 * g;
            float v = beta2 * v_f32[i] + one_m_b2 * g * g;
            m_f32[i] = m;
            v_f32[i] = v;

            float denom = std::sqrt(v > 0.0f ? v : 0.0f) * inv_sqrt_bc2 + eps;
            float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);
            delta_u_f32[i] = du_new;

            float adu = std::fabs(du_new);
            if (adu > global_max_du) global_max_du = adu;
        }
    }
    return global_max_du;
}

template <bool NeedClipMask>
static float adamw_step_fp32_per_expert_impl(
    float* __restrict__ delta_u_f32,
    float* __restrict__ m_f32,
    float* __restrict__ v_f32,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ active_step_sizes,
    const float* __restrict__ active_inv_sqrt_bc2,
    uint8_t* __restrict__ expert_nonzero_residual,
    int32_t n_active,
    int64_t elems_per_expert,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max
) {
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    constexpr int64_t CHUNK = 256;
    const int64_t chunks_per_expert = (elems_per_expert + CHUNK - 1) / CHUNK;
    const int64_t total_chunks = static_cast<int64_t>(n_active) * chunks_per_expert;
    const int n_thr = effective_num_threads();
    float global_max_du = 0.0f;

#pragma omp parallel for num_threads(n_thr) reduction(max : global_max_du) schedule(static)
    for (int64_t cidx = 0; cidx < total_chunks; ++cidx) {
        const int32_t a_i = static_cast<int32_t>(cidx / chunks_per_expert);
        const int64_t lc = cidx - static_cast<int64_t>(a_i) * chunks_per_expert;
        const int32_t e = active_experts[a_i];
        const float step_size = active_step_sizes[a_i];
        const float inv_sqrt_bc2 = active_inv_sqrt_bc2[a_i];
        const int64_t off = lc * CHUNK;
        const int64_t len = std::min(CHUNK, elems_per_expert - off);
        const int64_t base = static_cast<int64_t>(e) * elems_per_expert + off;

        float* __restrict__ du_p = delta_u_f32 + base;
        float* __restrict__ m_p = m_f32 + base;
        float* __restrict__ v_p = v_f32 + base;
        uint16_t* __restrict__ gr_p = grad_bf16 + base;
        float chunk_max_du = 0.0f;

        if constexpr (!NeedClipMask) {
#pragma omp simd reduction(max : chunk_max_du)
            for (int64_t j = 0; j < len; ++j) {
                float du = du_p[j];
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float m = beta1 * m_p[j] + one_m_b1 * g;
                float v = beta2 * v_p[j] + one_m_b2 * g * g;
                m_p[j] = m;
                v_p[j] = v;

                float denom = std::sqrt(v > 0.0f ? v : 0.0f) * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);
                du_p[j] = du_new;

                float adu = std::fabs(du_new);
                chunk_max_du = adu > chunk_max_du ? adu : chunk_max_du;
            }
        } else {
            const int16_t* __restrict__ z_p = z_i16 + base;
            for (int64_t j = 0; j < len; ++j) {
                float du = du_p[j];
                float g = bf16_to_fp32(gr_p[j]) * grad_scale;
                gr_p[j] = 0;

                float u_lat = flat_table[static_cast<int32_t>(z_p[j])] + du;
                if (std::fabs(u_lat) > clip_max) {
                    g = 0.0f;
                }

                float m = beta1 * m_p[j] + one_m_b1 * g;
                float v = beta2 * v_p[j] + one_m_b2 * g * g;
                m_p[j] = m;
                v_p[j] = v;

                float denom = std::sqrt(v > 0.0f ? v : 0.0f) * inv_sqrt_bc2 + eps;
                float du_new = clampf(du - step_size * (m / denom), -delta_u_max, delta_u_max);
                du_p[j] = du_new;

                float adu = std::fabs(du_new);
                if (adu > chunk_max_du) chunk_max_du = adu;
            }
        }
        if (chunk_max_du > 0.0f && !expert_nonzero_residual[e]) {
            expert_nonzero_residual[e] = 1;
        }
        if (chunk_max_du > global_max_du) global_max_du = chunk_max_du;
    }
    return global_max_du;
}

}  // namespace

extern "C" {

// Accumulate BF16 source buffer into BF16 destination buffer (or overwrite if overwrite != 0)
// and return exact double-precision sum of squares of the updated destination buffer.
double cpu_bf16_accum_and_sq_norm(
    uint16_t* __restrict__ dst_bf16,
    const uint16_t* __restrict__ src_bf16,
    int64_t n,
    int overwrite
) {
    const int n_thr = effective_num_threads();
    double sq_sum = 0.0;
    if (overwrite) {
#pragma omp parallel for simd num_threads(n_thr) reduction(+ : sq_sum) schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = src_bf16[i];
            dst_bf16[i] = b;
            double v = static_cast<double>(bf16_to_fp32(b));
            sq_sum += v * v;
        }
    } else {
#pragma omp parallel for simd num_threads(n_thr) reduction(+ : sq_sum) schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            float v = bf16_to_fp32(dst_bf16[i]) + bf16_to_fp32(src_bf16[i]);
            uint16_t out_b = fp32_to_bf16(v);
            dst_bf16[i] = out_b;
            double d = static_cast<double>(bf16_to_fp32(out_b));
            sq_sum += d * d;
        }
    }
    return sq_sum;
}

double cpu_bf16_sq_norm(const uint16_t* __restrict__ buf_bf16, int64_t n) {
    const int n_thr = effective_num_threads();
    double sq_sum = 0.0;
#pragma omp parallel for simd num_threads(n_thr) reduction(+ : sq_sum) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        double v = static_cast<double>(bf16_to_fp32(buf_bf16[i]));
        sq_sum += v * v;
    }
    return sq_sum;
}

// Exact deferred-clip masked squared norm for INT16 delta_u when max_abs_delta_u > 0.5.
double cpu_masked_sq_norm_int16(
    const uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ delta_u_i16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    int64_t n,
    float inv_scale,
    float clip_max,
    float delta_u_max
) {
    const float du_scale = delta_u_max / 32767.0f;
    const int n_thr = effective_num_threads();
    double sq_sum = 0.0;
#pragma omp parallel for num_threads(n_thr) reduction(+ : sq_sum) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float u_lat = flat_table[static_cast<int32_t>(z_i16[i])] + static_cast<float>(delta_u_i16[i]) * du_scale;
        if (std::fabs(u_lat) <= clip_max) {
            double g = static_cast<double>(bf16_to_fp32(grad_bf16[i]) * inv_scale);
            sq_sum += g * g;
        }
    }
    return sq_sum;
}

// Exact deferred-clip masked squared norm for lossless FP32 delta_u when max_abs_delta_u > 0.5.
double cpu_masked_sq_norm_fp32(
    const uint16_t* __restrict__ grad_bf16,
    const float* __restrict__ delta_u_f32,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    int64_t n,
    float inv_scale,
    float clip_max
) {
    const int n_thr = effective_num_threads();
    double sq_sum = 0.0;
#pragma omp parallel for num_threads(n_thr) reduction(+ : sq_sum) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float u_lat = flat_table[static_cast<int32_t>(z_i16[i])] + delta_u_f32[i];
        if (std::fabs(u_lat) <= clip_max) {
            double g = static_cast<double>(bf16_to_fp32(grad_bf16[i]) * inv_scale);
            sq_sum += g * g;
        }
    }
    return sq_sum;
}

// Compact INT16 delta_u + block-B 8-bit m/sqrt(v) AdamW step directly in host RAM.
// Zeroes `grad_bf16` in-place after reading and returns new max(|delta_u|).
float cpu_adamw_step_int16(
    int16_t* __restrict__ delta_u_i16,
    int8_t* __restrict__ m_q,
    uint16_t* __restrict__ m_s_f16,
    uint8_t* __restrict__ sv_q,
    uint16_t* __restrict__ sv_s_f16,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,  // nullptr when need_clip_mask == 0
    const float* __restrict__ flat_table,
    int64_t n_blocks,
    int32_t block_size,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max,
    int need_clip_mask
) {
    if (need_clip_mask) {
        return adamw_step_int16_impl<true>(
            delta_u_i16, m_q, m_s_f16, sv_q, sv_s_f16, grad_bf16, z_i16, flat_table,
            n_blocks, block_size, step_size, inv_sqrt_bc2, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
        );
    }
    return adamw_step_int16_impl<false>(
        delta_u_i16, m_q, m_s_f16, sv_q, sv_s_f16, grad_bf16, z_i16, flat_table,
        n_blocks, block_size, step_size, inv_sqrt_bc2, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
    );
}

// Lossless FP32 delta_u + FP32 m + FP32 v AdamW step directly in host RAM (zero quantization!).
// Zeroes `grad_bf16` in-place after reading and returns new max(|delta_u|).
float cpu_adamw_step_fp32(
    float* __restrict__ delta_u_f32,
    float* __restrict__ m_f32,
    float* __restrict__ v_f32,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,  // nullptr when need_clip_mask == 0
    const float* __restrict__ flat_table,
    int64_t n,
    float step_size,
    float inv_sqrt_bc2,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max,
    int need_clip_mask
) {
    if (need_clip_mask) {
        return adamw_step_fp32_impl<true>(
            delta_u_f32, m_f32, v_f32, grad_bf16, z_i16, flat_table,
            n, step_size, inv_sqrt_bc2, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
        );
    }
    return adamw_step_fp32_impl<false>(
        delta_u_f32, m_f32, v_f32, grad_bf16, z_i16, flat_table,
        n, step_size, inv_sqrt_bc2, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
    );
}

// Single-pass per-expert INT16 AdamW: runs ONE OpenMP parallel loop across all active experts
// (skipping masked experts with step_size <= 0 with zero DRAM traffic), eliminating the thousands
// of tiny OpenMP barriers caused by alternating per-expert LR multipliers (e.g. generalist/bridge rates).
float cpu_adamw_step_int16_per_expert(
    int16_t* __restrict__ delta_u_i16,
    int8_t* __restrict__ m_q,
    uint16_t* __restrict__ m_s_f16,
    uint8_t* __restrict__ sv_q,
    uint16_t* __restrict__ sv_s_f16,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,  // nullptr when need_clip_mask == 0
    const float* __restrict__ flat_table,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ active_step_sizes,
    const float* __restrict__ active_inv_sqrt_bc2,
    uint8_t* __restrict__ expert_nonzero_residual,
    int32_t n_active,
    int64_t blocks_per_expert,
    int32_t block_size,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max,
    int need_clip_mask
) {
    if (n_active <= 0 || blocks_per_expert <= 0) {
        return 0.0f;
    }
    if (need_clip_mask) {
        return adamw_step_int16_per_expert_impl<true>(
            delta_u_i16, m_q, m_s_f16, sv_q, sv_s_f16, grad_bf16, z_i16, flat_table,
            active_experts, active_step_sizes, active_inv_sqrt_bc2, expert_nonzero_residual,
            n_active, blocks_per_expert, block_size, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
        );
    }
    return adamw_step_int16_per_expert_impl<false>(
        delta_u_i16, m_q, m_s_f16, sv_q, sv_s_f16, grad_bf16, z_i16, flat_table,
        active_experts, active_step_sizes, active_inv_sqrt_bc2, expert_nonzero_residual,
        n_active, blocks_per_expert, block_size, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
    );
}

// Single-pass per-expert FP32 AdamW (exact parity with cpu_adamw_step_fp32, zero run fragmentation).
float cpu_adamw_step_fp32_per_expert(
    float* __restrict__ delta_u_f32,
    float* __restrict__ m_f32,
    float* __restrict__ v_f32,
    uint16_t* __restrict__ grad_bf16,
    const int16_t* __restrict__ z_i16,
    const float* __restrict__ flat_table,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ active_step_sizes,
    const float* __restrict__ active_inv_sqrt_bc2,
    uint8_t* __restrict__ expert_nonzero_residual,
    int32_t n_active,
    int64_t elems_per_expert,
    float beta1,
    float beta2,
    float eps,
    float grad_scale,
    float clip_max,
    float delta_u_max,
    int need_clip_mask
) {
    if (n_active <= 0 || elems_per_expert <= 0) {
        return 0.0f;
    }
    if (need_clip_mask) {
        return adamw_step_fp32_per_expert_impl<true>(
            delta_u_f32, m_f32, v_f32, grad_bf16, z_i16, flat_table,
            active_experts, active_step_sizes, active_inv_sqrt_bc2, expert_nonzero_residual,
            n_active, elems_per_expert, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
        );
    }
    return adamw_step_fp32_per_expert_impl<false>(
        delta_u_f32, m_f32, v_f32, grad_bf16, z_i16, flat_table,
        active_experts, active_step_sizes, active_inv_sqrt_bc2, expert_nonzero_residual,
        n_active, elems_per_expert, beta1, beta2, eps, grad_scale, clip_max, delta_u_max
    );
}

void cpu_set_num_threads(int n_threads) {
    if (n_threads > 0) {
        g_cpu_adamw_threads.store(n_threads, std::memory_order_relaxed);
    }
}

int cpu_get_num_threads() {
    return effective_num_threads();
}

}  // extern "C"
