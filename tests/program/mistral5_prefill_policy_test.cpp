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

int main() {}
