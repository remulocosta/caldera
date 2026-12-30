#pragma once

#include "basalt/core/expert_cost_policy.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

// On a small single-session, heavily file-spilled tier, processing the prompt
// on the window path avoids staging every off-card expert for each layer.
constexpr bool prefill_window_only(int64_t context, int slots, bool peers, int64_t file, int64_t total) {
    return context <= 4096 && slots == 1 && !peers && total > 0 && file >= (total - 1) / 4 + 1;
}

// The rows from which a read runs as a chunk where the copies' time is not known.
constexpr int kChunkFrom = 320;

// The rows from which a read runs as a chunk rather than windows. A chunk copies in every expert the card lacks, whatever its
// rows, while windows read about kWindowRows a second, so the copy's time says where the chunk gets ahead. gbps: the card's
// measured host-to-device rate, 0 when not measured (kChunkFrom).
constexpr int chunk_from_rows(uint64_t off_card_bytes, double gbps) {
    constexpr int kMost = 2048, kWindowRows = 300, kStep = 64;
    if (gbps <= 0) return kChunkFrom;
    const double rows = std::min((double) off_card_bytes / (gbps * 1e9) * kWindowRows, (double) kMost);
    return std::max(kChunkFrom, (int) rows / kStep * kStep);
}

// Cost-aware chunk threshold: uses the roofline CPU/GPU expert cost model to find the smallest 64-row-aligned chunk
// width where streaming offloaded experts over PCIe to GPU beats executing them on CPU, bounded by [base, 2048].
// Full-VRAM models (off_card_bytes == 0 or p.all_experts_in_vram) return the base threshold unchanged.
inline int chunk_from_rows(uint64_t off_card_bytes, double gbps, const core::policy::ExpertCostParams& p,
                           int n_expert, int n_used) {
    const int base = chunk_from_rows(off_card_bytes, gbps);
    if (off_card_bytes == 0 || p.all_experts_in_vram || gbps <= 0.0 || n_expert <= 0 || n_used <= 0) return base;
    constexpr int kMost = 2048, kStep = 64;
    for (int rows = base; rows <= kMost; rows += kStep) {
        const int avg_toks_per_expert = std::max(1, (rows * n_used) / n_expert);
        if (core::policy::decide_prefill_target(p, avg_toks_per_expert) == core::policy::PrefillTarget::Gpu)
            return rows;
    }
    return kMost;
}

// How many times a read of `rows` copies in the experts off the card: once a pass of `pass` chunks of `width` rows.
constexpr int read_sweeps(int rows, int width, int pass) {
    const int chunks = (rows + width - 1) / width;
    return (chunks + pass - 1) / pass;
}

}  // namespace basalt::models::mistral5
