#include "models/mistral5/prefill_policy.hpp"

using basalt::models::mistral5::prefill_window_only;

// Heavy file spill is a distinct case: staging the whole off-card tier for
// each layer can be slower than reading the experts actually routed to.
static_assert(prefill_window_only(4096, 1, false, 4031, 14336));
static_assert(prefill_window_only(4096, 1, false, 3584, 14336));
static_assert(!prefill_window_only(4096, 1, false, 3583, 14336));
static_assert(!prefill_window_only(4096, 1, false, 0, 14336));
static_assert(!prefill_window_only(4096, 1, false, 0, 0));
static_assert(!prefill_window_only(4096, 1, true, 4031, 14336));
static_assert(!prefill_window_only(4096, 2, false, 4031, 14336));
static_assert(!prefill_window_only(8192, 1, false, 4031, 14336));

using basalt::models::mistral5::chunk_from_rows;
constexpr uint64_t GB = 1000000000;
static_assert(chunk_from_rows(40 * GB, 0) == 320);      // not measured
static_assert(chunk_from_rows(40 * GB, 50) == 320);     // a fast link
static_assert(chunk_from_rows(40 * GB, 13.7) == 832);   // 2.9 s of copies
static_assert(chunk_from_rows(4 * GB, 13.7) == 320);    // few experts off the card
static_assert(chunk_from_rows(40 * GB, 0.5) == 2048);   // a riser

using basalt::models::mistral5::read_sweeps;
static_assert(read_sweeps(20355, 16384, 1) == 2);   // two wide chunks, each with its own copies
static_assert(read_sweeps(20355, 8192, 3) == 1);    // three narrower ones that share them
static_assert(read_sweeps(39239, 8192, 5) == 1);
static_assert(read_sweeps(39239, 8192, 3) == 2);
static_assert(read_sweeps(16384, 16384, 1) == 1);

int main() {
    basalt::core::policy::ExpertCostParams cp;
    cp.h2d_gbps = 55.7;
    cp.expert_bytes = 3500000;
    cp.expert_flops_per_token = 2ull * 768 * 4096 * 2;
    cp.all_experts_in_vram = true;
    if (chunk_from_rows(0, 55.7, cp, 512, 10) != 320) return 1;
    cp.all_experts_in_vram = false;
    const int thr = chunk_from_rows(26 * GB, 55.7, cp, 512, 10);
    if (thr < 320 || thr > 2048 || (thr % 64) != 0) return 1;
    return 0;
}
