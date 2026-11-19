#include "core/weight.h"
#include "ops/sparse_moe/decode/sparse_moe_decode.h"

#include "core/layout.h"

namespace ninfer::ops::detail {

std::size_t sparse_moe_decode_workspace_bytes() {
    WorkspaceLayoutBuilder layout;
    (void)allocate_sparse_moe_decode_workspace(layout);
    return layout.peak_bytes(1);
}

SparseMoeDecodePlan resolve_sparse_moe_decode_plan(QType routed_gate_up, QType routed_down,
                                                   const SparseMoeHints& hints) {
    // Decode runs one step at a time and has a single schedule, so unlike prefill there is no
    // token-count bracket to reject: any routed codec the kernels accept produces the same plan
    // shape, and the plan only carries the workspace size plus the caller's L2 prefetch span.
    (void)routed_gate_up;
    (void)routed_down;
    return {sparse_moe_decode_workspace_bytes(), hints.next_weight_prefetch,
            hints.next_weight_prefetch_bytes};
}

} // namespace ninfer::ops::detail
