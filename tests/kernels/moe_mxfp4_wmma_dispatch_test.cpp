// Host-only checks of the WMMA launch contracts of the W4A8 and squared-ReLU products; no runtime or device needed.
#include "prefill/moe_mxfp8_w4_dispatch.hpp"

#include <cstdio>
#include <limits>

namespace mx = basalt::prefill::mxfp8;
namespace w4 = mx::detail;

int main() {
    using namespace std::literals;
    int failures = 0;
    auto check = [&](bool result, const char* what) {
        if (!result) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };
    check(w4::is_gfx1101_arch("gfx1101") && w4::is_gfx1101_arch("gfx1101:xnack-"), "exact target ID and features");
    for (const auto arch : {"gfx1100"sv, "gfx1102"sv, "gfx1101x"sv, "gfx11-generic"sv, "gfx1201"sv, ""sv})
        check(!w4::is_gfx1101_arch(arch), "reject a non-gfx1101 target");
    for (const auto arch : {"gfx1200"sv, "gfx1201"sv, "gfx1201:xnack-"sv})
        check(w4::is_gfx120x_arch(arch), "RDNA 4 target ID and features");
    for (const auto arch : {"gfx1101"sv, "gfx12"sv, "gfx1250"sv, "gfx12010"sv, "gfx12-generic"sv, ""sv})
        check(!w4::is_gfx120x_arch(arch), "reject a non-RDNA 4 target");

    for (const w4::WmmaTile& tile : {w4::kW4Gfx1101, w4::kW4Gfx12}) {
        const int64_t max_blocks = 65535 / (mx::kBlockTokensW4 / tile.rows);

        unsigned long long blobs = 0;
        uint8_t act = 0, quantized = 0;
        int32_t bounds = 0, block_offset = 0;
        float dst = 0;
        uint16_t dst_f16 = 0;
        mx::Product p;
        p.w_mxfp4 = true;
        p.w_rows = 768;
        p.w_cols = 4096;
        p.n = 128;
        p.blobs = &blobs;
        p.act = &act;
        p.act_rows = 512;
        p.bounds = &bounds;
        p.blk_off = &block_offset;
        p.blocks = mx::max_blocks_w4(p.act_rows, p.n);
        p.dst = &dst;
        p.ld_dst = p.w_rows;
        check(!w4::w4_wmma_eligible(p, tile), "default keeps the existing path");
        p.prefer_w4_wmma = true;
        check(w4::w4_wmma_eligible(p, tile), "model-shaped FP32 output");

        auto reject = [&](auto change, const char* what) {
            auto q = p;
            change(q);
            check(!w4::w4_wmma_eligible(q, tile), what);
        };
        reject([](auto& q) { q.w_mxfp4 = false; }, "not an MXFP4 product");
        reject([](auto& q) { q.swiglu = true; }, "non-plain epilogue");
        reject([&](auto& q) { q.dst_f16 = &dst_f16; }, "unsupported FP16 epilogue");
        reject([](auto& q) { q.dst = nullptr; }, "missing FP32 destination");
        reject([](auto& q) { --q.ld_dst; }, "short FP32 destination stride");
        reject([](auto& q) { q.w_rows = 769; }, "partial output tile");
        reject([](auto& q) { q.w_cols = 4097; }, "partial reduction group");
        reject([](auto& q) { q.w_cols = 0; }, "empty reduction");
        reject([](auto& q) { q.n = 1025; }, "invalid expert count");
        reject([](auto& q) { q.blocks = 0; }, "empty block plan");
        reject([&](auto& q) { q.blocks = max_blocks + 1; }, "grid Y overflow");
        reject([](auto& q) { q.w_off = 1; }, "nonzero blob offset");
        reject([](auto& q) { q.act = nullptr; }, "missing activation planes");
        reject([](auto& q) { q.blk_off = nullptr; }, "missing block plan");
        reject([](auto& q) { q.blobs = nullptr; }, "missing expert weights");
        auto linear = p;
        linear.blobs = nullptr;
        linear.base = &act;
        linear.stride = (size_t)p.w_rows * (p.w_cols / 32) * 17;
        check(w4::w4_wmma_eligible(linear, tile), "contiguous expert weights");
        --linear.stride;
        check(!w4::w4_wmma_eligible(linear, tile), "short expert blob stride");

        p.blocks = max_blocks;
        check(w4::w4_wmma_eligible(p, tile), "maximum legal grid Y");
        p.w_rows = 4096;
        p.w_cols = 768;
        p.dst = nullptr;
        p.relu2_act = &quantized;
        p.relu2_rows = 512;
        p.relu2_cap = 16.0f;
        check(w4::w4_wmma_eligible(p, tile), "model-shaped fused ReLU² plus MXFP8");
        reject([](auto& q) { q.relu2_rows = 0; }, "empty fused destination planes");
        reject([](auto& q) { q.relu2_cap = 0.0f; }, "invalid fused cap");
        reject([](auto& q) { q.relu2_cap = std::numeric_limits<float>::infinity(); }, "non-finite fused cap");
    }

    unsigned char planes = 0;
    int32_t plan = 0;
    mx::Product m;   // a dense block's up product, one MXFP8 matrix without a stride
    m.base = &planes;
    m.w_rows = 12288;
    m.w_cols = 3072;
    m.n = 1;
    m.act = &planes;
    m.act_rows = 512;
    m.bounds = &plan;
    m.blk_off = &plan;
    m.blocks = mx::max_blocks(m.act_rows, 1);
    m.relu2_act = &planes;
    m.relu2_rows = 512;
    m.relu2_cap = 16.0f;
    check(w4::relu2_mx8_wmma_eligible(m), "MXFP8 weights with the squared ReLU");
    auto refuse = [&](auto change, const char* what) {
        auto q = m;
        change(q);
        check(!w4::relu2_mx8_wmma_eligible(q), what);
    };
    refuse([](auto& q) { q.relu2_act = nullptr; }, "the plain MXFP8 product has its own kernel");
    refuse([](auto& q) { q.w_mxfp4 = true; }, "MXFP4 weights need the opt-in");
    refuse([](auto& q) { q.w_cols = 3072 + 64; }, "partial MXFP8 block");
    refuse([](auto& q) { q.w_rows = 12288 + 64; }, "partial MXFP8 output tile");
    refuse([](auto& q) { q.blocks = 65535 / 4 + 1; }, "MXFP8 grid Y overflow");
    refuse([](auto& q) { q.n = 2; }, "several experts without a stride");
    return failures != 0;
}
