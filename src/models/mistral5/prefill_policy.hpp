#pragma once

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

}  // namespace basalt::models::mistral5
