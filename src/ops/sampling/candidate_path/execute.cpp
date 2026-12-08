#include "ops/common/host/operands.h"
#include "ops/sampling/candidate_path/plan.h"
#include "ops/sampling/candidate_path/launch.h"
#include "ops/sampling/candidate_path/nvfp4/path.h"
#include <stdexcept>
#include <climits>

namespace ninfer::ops::candidate_path_detail {
int maximum_lattice_batch(CandidateSelectorInput input, int steps) {
    switch (input) {
    case CandidateSelectorInput::Candidates:
        return steps > 4 ? 7 : 0;
    case CandidateSelectorInput::GatheredKeys:
        return steps > 5 ? 2 : 0;
    }
    throw std::invalid_argument("invalid selector input");
}

SelectorPlan select_candidate_path(CandidateSelectorInput input, int steps, int batch) {
    if ((input != CandidateSelectorInput::Candidates &&
         input != CandidateSelectorInput::GatheredKeys) ||
        steps < 1 || steps > 15 || batch < 1 || std::int64_t(steps) * batch > INT_MAX)
        throw std::invalid_argument("invalid selector K/B");
    if (batch > maximum_lattice_batch(input, steps)) return {SelectorRoute::Direct, 16};
    const int warps =
        input == CandidateSelectorInput::Candidates || (batch == 1 && steps <= 9) ? 16 : 8;
    return {SelectorRoute::Lattice, warps};
}

void execute_candidate_path(CandidateSelectorInput input, const Tensor& candidate_ids,
                            const Tensor& unary_scores, const Tensor& keys,
                            const Tensor& projected_hidden, const Tensor& anchors,
                            Codebooks codebooks, const Weight* predecessor_weight,
                            const Weight* successor_weight, const Tensor& base_positions,
                            const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                            const Tensor& confidence, const Tensor& live_rows,
                            std::span<const common::operand::Range> operands,
                            MemoryArena& workspace, cudaStream_t stream) {
    const auto plan = select_candidate_path(input, candidate_ids.ne[1], candidate_ids.ne[2]);
    // One allocation for the whole call, whichever route runs: the NVFP4 route taking its own
    // from the same arena made a Lattice call need twice the queried capacity.
    auto scope      = workspace.scope();
    const auto scratch =
        allocate_selector_workspace(workspace, plan, candidate_ids.ne[1], candidate_ids.ne[2]);
    if (scratch.edges.data) {
        constexpr const char* kWorkspace = "candidate_selector_path workspace";
        const auto range                 = common::operand::range(scratch.edges, kWorkspace);
        for (const auto operand : operands) common::operand::disjoint(range, operand, kWorkspace);
    }
    if (codebooks.type == QType::NVFP4) {
        if (!predecessor_weight || !successor_weight)
            throw std::invalid_argument("candidate_selector_path: NVFP4 requires Weight codebooks");
        execute_candidate_path_nvfp4(plan.route, candidate_ids, unary_scores, projected_hidden,
                                     anchors, *predecessor_weight, *successor_weight,
                                     base_positions, configs, drafts, proposal_q, confidence,
                                     live_rows, scratch, stream);
        return;
    }
    launch_candidate_path(plan, input, candidate_ids, unary_scores, keys, projected_hidden, anchors,
                          codebooks, base_positions, configs, drafts, proposal_q, confidence,
                          live_rows, scratch, stream);
}
} // namespace ninfer::ops::candidate_path_detail
