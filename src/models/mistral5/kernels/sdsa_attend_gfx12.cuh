// src/models/mistral5/kernels/sdsa_attend_gfx12.cuh - Barrier-free, zero-spill gfx1201-native sparse MQA
// (global_load_tr_b128 + native 16x16x16 BF16 WMMA + hardware cvt_pk_f32_fp8) for Mistral 5 SDSA.
// Supports both KvFmt::Fp8 and KvFmt::Int8 over Caldera's shared 528-byte KV row layout
// ([256 B K | 256 B V | float4(ks0, ks1, vs0, vs1)]).
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

constexpr int kGfx12MqaWaves = 4;   // 128 threads = 4 independent wave32s, 32 KiB per-wave Q LDS (zero barriers)
constexpr float kGfx12Log2E = 1.4426950408889634f;
constexpr float kGfx12Ln2 = 0.6931471805599453f;

/// Host-testable lane-to-(key_in_16, dim_byte_offset) mapping for `global_load_tr_b128` on gfx12 wave32.
/// Each group of 8 lanes (`c & 7` in `h = 0/1`) loads 16 consecutive V bytes from key `8*h + (c & 7)` at byte
/// offset `32*p + ((c & 8) ? 16 : 0)`. Hardware `global_load_tr_b128` transposes the 8×8 grid of 16-bit pairs
/// across the 8-lane group so each lane `j = c & 7` receives 2 bytes (even/odd dims `32*p + 16*(c>>3) + 2*j + {0,1}`)
/// for all 8 keys `8*h + 0..7` in its half.
struct Gfx12TrVAddr {
    int key_in_16;    // 0..15
    int v_byte_off;   // byte offset within the 256-byte V half of the KV row
};

inline Gfx12TrVAddr gfx12_tr_v_addr(int lane, int p) {
    const int c = lane & 15;
    const int h = lane >> 4;
    return {8 * h + (c & 7), 32 * p + ((c & 8) ? 16 : 0)};
}

/// Runtime toggle: BASALT_MQA_GFX12=1 (default 0 until A/B verified on gfx1201).
inline bool mqa_gfx12_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MQA_GFX12");
        return e && e[0] == '1';
    }();
    return on;
}

#if defined(__HIPCC__)
namespace gfx12_mqa {

using v8f = float __attribute__((ext_vector_type(8)));
using v2f = float __attribute__((ext_vector_type(2)));
using v8bf = __bf16 __attribute__((ext_vector_type(8)));
using v8s = short __attribute__((ext_vector_type(8)));

inline bool device_is_gfx12() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    static std::atomic<int> cache[64];   // 0: unknown, 1: no, 2: yes
    if (dev < 64) {
        const int cached = cache[dev].load(std::memory_order_acquire);
        if (cached != 0) return cached == 2;
    }
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32) {
        auto match_arch = [](const char* arch, const char* target) {
            const size_t n = std::strlen(target);
            return std::strncmp(arch, target, n) == 0 && (arch[n] == '\0' || arch[n] == ':');
        };
        ok = match_arch(prop.gcnArchName, "gfx1200") || match_arch(prop.gcnArchName, "gfx1201");
    }
    if (dev < 64) cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define BASALT_MQA_GFX12_DEV 1
#endif

#if defined(BASALT_MQA_GFX12_DEV)

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t pk_bf16(float x, float y) {
    return (uint32_t) f32_to_bf16_rn(x) | ((uint32_t) f32_to_bf16_rn(y) << 16);
}

__device__ __forceinline__ uint32_t pkv_bf16(v2f x) {
    union { v2f f; uint32_t u[2]; } q;
    q.f = x;
    return __builtin_amdgcn_perm(q.u[1], q.u[0], 0x07060302u);
}

__device__ __forceinline__ v8bf mk_v8bf(uint2 lo, uint2 hi) {
    union { uint32_t w[4]; v8bf f; } u;
    u.w[0] = lo.x; u.w[1] = lo.y; u.w[2] = hi.x; u.w[3] = hi.y;
    return u.f;
}

__device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ v8f wmma_exec_guard(v8f v) {
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ void sched_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ float bperm_f(int src_lane, float v) {
    return __int_as_float(__builtin_amdgcn_ds_bpermute(src_lane << 2, __float_as_int(v)));
}

__device__ __forceinline__ float swap16_fi(float x) {
    return __uint_as_float((uint32_t) __builtin_amdgcn_permlanex16(
        (int) __float_as_uint(x), (int) __float_as_uint(x), 0x76543210u, 0xFEDCBA98u, true, false));
}

__device__ __forceinline__ bool wave_any(bool cond) {
    return __builtin_amdgcn_ballot_w32(cond) != 0u;
}

__device__ __forceinline__ float ex2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ v8s load_tr_b128(const void* p) {
    return __builtin_amdgcn_global_load_tr_b128_v8i16(
        (__attribute__((address_space(1))) v8s*) const_cast<void*>(p));
}

__device__ __forceinline__ uint32_t int8x2_to_bf16x2(uint32_t pair16) {
    const int8_t b0 = static_cast<int8_t>(pair16 & 0xFFu);
    const int8_t b1 = static_cast<int8_t>((pair16 >> 8) & 0xFFu);
    return pk_bf16((float) b0, (float) b1);
}

template <KvFmt F>
__device__ __forceinline__ v8bf kv8_to_v8bf(uint2 w) {
    if constexpr (F == KvFmt::Fp8) {
        const uint32_t a = pkv_bf16(__builtin_amdgcn_cvt_pk_f32_fp8((int) w.x, false));
        const uint32_t b = pkv_bf16(__builtin_amdgcn_cvt_pk_f32_fp8((int) w.x, true));
        const uint32_t c = pkv_bf16(__builtin_amdgcn_cvt_pk_f32_fp8((int) w.y, false));
        const uint32_t d = pkv_bf16(__builtin_amdgcn_cvt_pk_f32_fp8((int) w.y, true));
        return mk_v8bf(make_uint2(a, b), make_uint2(c, d));
    } else {
        const uint32_t a = int8x2_to_bf16x2(w.x);
        const uint32_t b = int8x2_to_bf16x2(w.x >> 16);
        const uint32_t c = int8x2_to_bf16x2(w.y);
        const uint32_t d = int8x2_to_bf16x2(w.y >> 16);
        return mk_v8bf(make_uint2(a, b), make_uint2(c, d));
    }
}

template <KvFmt F, bool ODD>
__device__ __forceinline__ v8bf unpack_vtr_half(v8s tr) {
    union { v8s v; uint32_t w[4]; } u;
    u.v = tr;
    uint32_t out[4];
    constexpr uint32_t kPerm = ODD ? 0x0c0c0301u : 0x0c0c0200u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = __builtin_amdgcn_perm(0u, u.w[q], kPerm);
        if constexpr (F == KvFmt::Fp8) {
            out[q] = pkv_bf16(__builtin_amdgcn_cvt_pk_f32_fp8((int) x, false));
        } else {
            out[q] = int8x2_to_bf16x2(x);
        }
    }
    return mk_v8bf(make_uint2(out[0], out[1]), make_uint2(out[2], out[3]));
}

// Stage 16 heads x 256 FP32 Q dims into bank-conflict-free per-wave BF16 LDS (zero WG barriers).
__device__ __forceinline__ void stage_q_lds_f32(
    uint32_t (&sq)[16][4][32], const float* qp, int lane, int h) {
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        const float* src = qp + 16 * t + 8 * h;
        const float4 f0 = *reinterpret_cast<const float4*>(src);
        const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
        sq[t][0][lane] = pk_bf16(f0.x, f0.y);
        sq[t][1][lane] = pk_bf16(f0.z, f0.w);
        sq[t][2][lane] = pk_bf16(f1.x, f1.y);
        sq[t][3][lane] = pk_bf16(f1.z, f1.w);
        sched_barrier();
    }
}

__device__ __forceinline__ v8bf load_q_lds(const uint32_t (&sq)[16][4][32], int g, int lane) {
    return mk_v8bf(make_uint2(sq[g][0][lane], sq[g][1][lane]),
                   make_uint2(sq[g][2][lane], sq[g][3][lane]));
}

// Barrier-free 16-key step on one wave32 (0 WG barriers, 0 K/V LDS staging, 2-ahead K & V prefetch).
template <KvFmt F>
__device__ __forceinline__ void step_16keys(
    const uint8_t* __restrict__ cache, size_t rb, float sscale,
    int my_key, uint32_t my_mask,
    const uint32_t (&sq)[16][4][32], v8f (&acc)[16], float& m_ref, float& l_i,
    int lane, int c, int h) {
    const uint8_t* kptr = cache + (size_t) my_key * rb;
    const float4 sc4 = *reinterpret_cast<const float4*>(kptr + 2 * kSdsaHeadDim);

    // QK half 0 (dims 0..127)
    v8f s = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    {
        uint2 k_pre[2];
        k_pre[0] = *reinterpret_cast<const uint2*>(kptr + 8 * h);
        k_pre[1] = *reinterpret_cast<const uint2*>(kptr + 16 + 8 * h);
#pragma unroll
        for (int g = 0; g < 8; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 8) {
                k_nxt[0] = *reinterpret_cast<const uint2*>(kptr + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *reinterpret_cast<const uint2*>(kptr + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = kv8_to_v8bf<F>(k_pre[0]);
            const v8bf kf1 = kv8_to_v8bf<F>(k_pre[1]);
            const v8bf q0 = load_q_lds(sq, g + 0, lane);
            const v8bf q1 = load_q_lds(sq, g + 1, lane);
            sched_barrier();
            s = wmma_bf16(kf0, q0, s);
            s = wmma_bf16(kf1, q1, s);
            if (g + 2 < 8) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        s = wmma_exec_guard(s);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s[e] *= bperm_f(8 * h + e, sc4.x);

    // QK half 1 (dims 128..255)
    {
        v8f s1 = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint2 k_pre[2];
        k_pre[0] = *reinterpret_cast<const uint2*>(kptr + 128 + 8 * h);
        k_pre[1] = *reinterpret_cast<const uint2*>(kptr + 144 + 8 * h);
#pragma unroll
        for (int g = 8; g < 16; g += 2) {
            uint2 k_nxt[2];
            if (g + 2 < 16) {
                k_nxt[0] = *reinterpret_cast<const uint2*>(kptr + 16 * (g + 2) + 8 * h);
                k_nxt[1] = *reinterpret_cast<const uint2*>(kptr + 16 * (g + 3) + 8 * h);
            }
            const v8bf kf0 = kv8_to_v8bf<F>(k_pre[0]);
            const v8bf kf1 = kv8_to_v8bf<F>(k_pre[1]);
            const v8bf q0 = load_q_lds(sq, g + 0, lane);
            const v8bf q1 = load_q_lds(sq, g + 1, lane);
            sched_barrier();
            s1 = wmma_bf16(kf0, q0, s1);
            s1 = wmma_bf16(kf1, q1, s1);
            if (g + 2 < 16) { k_pre[0] = k_nxt[0]; k_pre[1] = k_nxt[1]; }
        }
        s1 = wmma_exec_guard(s1);
        const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float k1 = bperm_f(8 * h + e, sc4.y);
            const float sc = (s[e] + s1[e] * k1) * sscale;
            s[e] = ((half_mask >> e) & 1u) ? sc : -INFINITY;
        }
    }

    // Online log2 softmax with wave-uniform max-skip.
    float smax = s[0];
#pragma unroll
    for (int e = 1; e < 8; ++e) smax = fmaxf(smax, s[e]);
    if (wave_any(smax > m_ref)) {
        const float rmax = fmaxf(smax, swap16_fi(smax));
        const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
        const float alpha = ex2(m_ref - mnew);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
        l_i *= alpha;
        m_ref = mnew;
    }

    const uint32_t half_mask = (h == 0) ? (my_mask & 0xFFu) : ((my_mask >> 8) & 0xFFu);
    uint32_t pw0[4], pw1[4];
    float lsum = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int e0 = 2 * q, e1 = 2 * q + 1;
        const bool ok0 = ((half_mask >> e0) & 1u) != 0u;
        const bool ok1 = ((half_mask >> e1) & 1u) != 0u;
        const float p0 = ok0 ? ex2(s[e0] - m_ref) : 0.0f;
        const float p1 = ok1 ? ex2(s[e1] - m_ref) : 0.0f;
        lsum += p0 + p1;
        const float v0_0 = bperm_f(8 * h + e0, sc4.z);
        const float v0_1 = bperm_f(8 * h + e1, sc4.z);
        const float v1_0 = bperm_f(8 * h + e0, sc4.w);
        const float v1_1 = bperm_f(8 * h + e1, sc4.w);
        pw0[q] = pk_bf16(ok0 ? (p0 * v0_0) : 0.0f, ok1 ? (p1 * v0_1) : 0.0f);
        pw1[q] = pk_bf16(ok0 ? (p0 * v1_0) : 0.0f, ok1 ? (p1 * v1_1) : 0.0f);
    }
    l_i += lsum;
    const v8bf pf0 = mk_v8bf(make_uint2(pw0[0], pw0[1]), make_uint2(pw0[2], pw0[3]));
    const v8bf pf1 = mk_v8bf(make_uint2(pw1[0], pw1[1]), make_uint2(pw1[2], pw1[3]));

    // PV: 8x global_load_tr_b128 directly from V cache (2-ahead double buffering).
    const int v_key = __builtin_amdgcn_ds_bpermute((8 * h + (c & 7)) << 2, my_key);
    const uint8_t* vptr = cache + (size_t) v_key * rb + kSdsaHeadDim + ((c & 8) ? 16 : 0);
    v8s tr0 = load_tr_b128(vptr);
    v8s tr1 = load_tr_b128(vptr + 32);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const v8s tr_cur = (p & 1) ? tr1 : tr0;
        if (p + 2 < 8) {
            if (p & 1) tr1 = load_tr_b128(vptr + 32 * (p + 2));
            else       tr0 = load_tr_b128(vptr + 32 * (p + 2));
        }
        const v8bf pf = (p < 4) ? pf0 : pf1;
        const v8bf ve = unpack_vtr_half<F, false>(tr_cur);
        const v8bf vo = unpack_vtr_half<F, true>(tr_cur);
        sched_barrier();
        acc[2 * p + 0] = wmma_bf16(ve, pf, acc[2 * p + 0]);
        acc[2 * p + 1] = wmma_bf16(vo, pf, acc[2 * p + 1]);
    }
}

#endif  // BASALT_MQA_GFX12_DEV

// Prefill: 1 wave32 per (row, 16-head group), 4 waves/WG, 32 KiB per-wave Q LDS, zero WG barriers.
template <KvFmt F>
__global__ __launch_bounds__(kGfx12MqaWaves * 32)
void attend_rows_gfx12_kernel(const float* __restrict__ q, int64_t ld_q,
                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                              int rows, int heads, int top_k, float scale,
                              const uint8_t* __restrict__ cache, size_t rb, float* __restrict__ out) {
#if defined(BASALT_MQA_GFX12_DEV)
    __shared__ __align__(16) uint32_t s_q[kGfx12MqaWaves][16][4][32];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15;
    const int h = lane >> 4;
    const int r = __builtin_amdgcn_readfirstlane((int) blockIdx.x * kGfx12MqaWaves + warp);
    if (r >= rows) return;
    const int h0 = (int) blockIdx.y * 16;
    const int32_t n = __builtin_amdgcn_readfirstlane(pos[r] + 1);
    const int32_t nk = n > top_k ? top_k : n;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    const float* qp = q + (size_t) r * ld_q + (size_t) (h0 + c) * kSdsaHeadDim;
    stage_q_lds_f32(s_q[warp], qp, lane, h);

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i = 0.0f;
    const float sscale = scale * kGfx12Log2E;

    for (int32_t k0 = 0; k0 < nk; k0 += 16) {
        const int32_t idx = k0 + c;
        const bool in_range = idx < nk;
        const int32_t raw = in_range ? (use_sel ? __ldg(sel_r + idx) : idx) : -1;
        const uint32_t ok_mask = __builtin_amdgcn_ballot_w32(in_range && raw >= 0) & 0xFFFFu;
        if (ok_mask == 0u) continue;
        // Clamp invalid lanes to the first valid key in the tile so global loads stay in bounds.
        const int first_lane = __ffs(ok_mask) - 1;
        const int32_t first_key = __builtin_amdgcn_ds_bpermute(first_lane << 2, raw);
        const int32_t safe_key = (in_range && raw >= 0) ? raw : first_key;
        step_16keys<F>(cache, rb, sscale, safe_key, ok_mask, s_q[warp], acc, m_ref, l_i, lane, c, h);
    }

    sched_barrier();
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = wmma_exec_guard(acc[dt]);
    const float lt = l_i + swap16_fi(l_i);
    // Divide as attend_tiles_stage and merge_stage do: a product with the reciprocal rounds differently.
    const float den = lt > 0.0f ? lt : INFINITY;
    float* op = out + ((size_t) r * heads + h0 + c) * kSdsaHeadDim;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const v8f ae = acc[2 * p + 0];
        const v8f ao = acc[2 * p + 1];
        const int d_sub = 32 * p + 16 * h;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<float4*>(op + d_sub + 4 * q4) = make_float4(
                ae[2 * q4 + 0] / den, ao[2 * q4 + 0] / den,
                ae[2 * q4 + 1] / den, ao[2 * q4 + 1] / den);
        }
    }
#else
    (void) q; (void) ld_q; (void) pos; (void) sel; (void) rows; (void) heads;
    (void) top_k; (void) scale; (void) cache; (void) rb; (void) out;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// Decode chunks: 1 wave32 per (chunk, row, 16-head group), writing into Caldera's existing Part* / outs scratch
// for merge_kernel<Q8>.
template <KvFmt F>
__global__ __launch_bounds__(kGfx12MqaWaves * 32)
void attend_chunk_gfx12_kernel(const float* __restrict__ q, int64_t ld_q,
                               const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                               int heads, int top_k, float scale,
                               const uint8_t* __restrict__ cache0,
                               const uint8_t* const* __restrict__ row_cache, size_t rb,
                               int chunks, Part* __restrict__ parts, float* __restrict__ outs, int r0) {
#if defined(BASALT_MQA_GFX12_DEV)
    __shared__ __align__(16) uint32_t s_q[kGfx12MqaWaves][16][4][32];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15;
    const int h = lane >> 4;
    const int chunk = __builtin_amdgcn_readfirstlane((int) blockIdx.x * kGfx12MqaWaves + warp);
    if (chunk >= chunks) return;
    const int rs = (int) blockIdx.y;
    const int r = r0 + rs;
    const int h0 = (int) blockIdx.z * 16;
    const int32_t n = __builtin_amdgcn_readfirstlane(pos[r] + 1);
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = chunk * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = min(nk, k0 + kAttnChunk);
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r] : cache0;

    const float* qp = q + (size_t) r * ld_q + (size_t) (h0 + c) * kSdsaHeadDim;
    stage_q_lds_f32(s_q[warp], qp, lane, h);

    v8f acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = (v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -3.0e38f;
    float l_i = 0.0f;
    const float sscale = scale * kGfx12Log2E;

    for (int32_t t0 = k0; t0 < k1; t0 += 16) {
        const int32_t idx = t0 + c;
        const bool in_range = idx < k1;
        const int32_t raw = in_range ? (use_sel ? __ldg(sel_r + idx) : idx) : -1;
        const uint32_t ok_mask = __builtin_amdgcn_ballot_w32(in_range && raw >= 0) & 0xFFFFu;
        if (ok_mask == 0u) continue;
        const int first_lane = __ffs(ok_mask) - 1;
        const int32_t first_key = __builtin_amdgcn_ds_bpermute(first_lane << 2, raw);
        const int32_t safe_key = (in_range && raw >= 0) ? raw : first_key;
        step_16keys<F>(cache, rb, sscale, safe_key, ok_mask, s_q[warp], acc, m_ref, l_i, lane, c, h);
    }

    sched_barrier();
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = wmma_exec_guard(acc[dt]);
    const float lt = l_i + swap16_fi(l_i);
    const size_t pi = ((size_t) rs * chunks + chunk) * kSdsaMaxHeads + h0;
    float* op = outs + (pi + c) * kSdsaHeadDim;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const v8f ae = acc[2 * p + 0];
        const v8f ao = acc[2 * p + 1];
        const int d_sub = 32 * p + 16 * h;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<float4*>(op + d_sub + 4 * q4) = make_float4(
                ae[2 * q4 + 0], ao[2 * q4 + 0],
                ae[2 * q4 + 1], ao[2 * q4 + 1]);
        }
    }
    if (h == 0) parts[pi + c] = {lt > 0.0f ? m_ref * kGfx12Ln2 : -INFINITY, lt};
#else
    (void) q; (void) ld_q; (void) pos; (void) sel; (void) heads; (void) top_k; (void) scale;
    (void) cache0; (void) row_cache; (void) rb; (void) chunks; (void) parts; (void) outs; (void) r0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

}  // namespace gfx12_mqa
#endif  // __HIPCC__

}  // namespace basalt::models::mistral5
