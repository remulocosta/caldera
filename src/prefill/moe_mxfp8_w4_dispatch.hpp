#pragma once

#include "basalt/prefill/moe_mxfp8.hpp"

#include <cmath>
#include <limits>
#include <string_view>

namespace basalt::prefill::mxfp8::detail {

constexpr int kW4WmmaRows = 16;
constexpr int kW4WmmaCols = 32;
constexpr int kW4WmmaTiles = kBlockTokensW4 / kW4WmmaRows;
static_assert(kBlockTokensW4 % kW4WmmaRows == 0);

constexpr int kGfx12Rows = 32;
constexpr int kGfx12Cols = 128;
constexpr int kGfx12Depth = 64;
static_assert(kBlockTokensW4 % kGfx12Rows == 0 && kBlockTokens % kGfx12Rows == 0);

/// A kernel's launch granularity: output rows and columns of one tile, and the values of K in one step.
struct WmmaTile {
    int rows, cols, depth;
};
constexpr WmmaTile kW4Gfx1101{kW4WmmaRows, kW4WmmaCols, 32};
constexpr WmmaTile kW4Gfx12{kGfx12Rows, kGfx12Cols, kGfx12Depth};
constexpr WmmaTile kRelu2Mx8Gfx12{kGfx12Rows, kGfx12Cols, 128};   // K in whole block_mxfp8 blocks

inline bool is_gfx1101_arch(std::string_view arch) {
    return arch == "gfx1101" || arch.starts_with("gfx1101:");
}
inline bool is_gfx120x_arch(std::string_view arch) {
    const std::string_view id = arch.substr(0, arch.find(':'));
    return id == "gfx1200" || id == "gfx1201";
}

// The kernels use whole output tiles and whole K steps. These are host-visible checks only: as in the scalar path,
// the caller supplies valid device-side bounds, gather and scatter.
inline bool wmma_eligible(const Product& p, const WmmaTile& t) {
    constexpr int64_t kMaxGridDim = 65535;
    constexpr int64_t kMaxRows = std::numeric_limits<int32_t>::max();
    const int tiles = (p.w_mxfp4 ? kBlockTokensW4 : kBlockTokens) / t.rows;
    if (p.swiglu || p.dst_f16 || p.w_off != 0 ||
        p.w_rows <= 0 || p.w_rows % t.cols != 0 || p.w_rows / t.cols > kMaxGridDim ||
        p.w_cols <= 0 || p.w_cols % t.depth != 0 || p.w_cols > kMaxRows ||
        p.n <= 0 || p.n > 1024 || p.blocks <= 0 || p.blocks > kMaxGridDim / tiles ||
        !p.act || p.act_rows <= 0 || p.act_rows > kMaxRows || !p.bounds || !p.blk_off)
        return false;
    const size_t row_bytes = p.w_mxfp4 ? (size_t)(p.w_cols / 32) * 17 : (size_t)(p.w_cols / 128) * 132;
    if (!p.blobs && (!p.base || (p.n > 1 && p.stride < (size_t)p.w_rows * row_bytes))) return false;
    if (p.relu2_act)
        return p.relu2_rows > 0 && p.relu2_rows <= kMaxRows && p.relu2_cap > 0.0f && std::isfinite(p.relu2_cap);
    return p.dst && p.ld_dst >= p.w_rows && p.ld_dst <= kMaxRows;
}
inline bool w4_wmma_eligible(const Product& p, const WmmaTile& t) {
    return p.prefer_w4_wmma && p.w_mxfp4 && wmma_eligible(p, t);
}
inline bool relu2_mx8_wmma_eligible(const Product& p) {
    return p.relu2_act && !p.w_mxfp4 && wmma_eligible(p, kRelu2Mx8Gfx12);
}

/// Shared by the product dispatcher and the direct parity test. True only when they dispatch a WMMA kernel.
bool try_run_w4_wmma(const Product& p, void* stream);
bool try_run_relu2_mx8_wmma(const Product& p, void* stream);
/// The scalar kernel, on every target: the dispatcher's fallback and the parity test's control.
void run_scalar(const Product& p, void* stream);

}  // namespace basalt::prefill::mxfp8::detail
