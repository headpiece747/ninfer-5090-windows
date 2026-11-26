#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/reduction/online_softmax.cuh"
#include "ops/sampling/kernels/random.cuh"

#include <cmath>

namespace ninfer::ops::candidate_path_detail {

// The probabilities written here are the same FP32 values consumed by the draw.
template <int Candidates>
__device__ inline int draw_rank(float edge, float temperature, unsigned long long seed,
                                int position, float* q, float* confidence) {
    constexpr unsigned kFullWarpMask = common::kFullWarpMask;
    const int lane                   = threadIdx.x & 31;
    const float maximum              = common::warp_max(edge);
    if (!(temperature > 0.0F)) {
        if (confidence) {
            const float weight = isfinite(edge) ? __expf(edge - maximum) : 0.0f;
            const float mass   = common::warp_sum(weight);
            if (lane == 0) *confidence = (mass > 0.0F && isfinite(mass)) ? (1.0f / mass) : 0.0F;
        }
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < Candidates && edge == maximum);
        const int selected = winners == 0 ? 0 : __ffs(winners) - 1;
        if (lane < Candidates) q[lane] = lane == selected ? 1.0F : 0.0F;
        return selected;
    }
    const float weight = (lane < Candidates && isfinite(edge) && isfinite(maximum))
                             ? __expf(common::scaled_score_difference(edge, maximum, temperature))
                             : 0.0f;
    const float mass = common::warp_sum(weight);
    if (!(mass > 0.0F) || !isfinite(mass)) {
        if (confidence && lane == 0) *confidence = 0.0F;
        if (lane < Candidates) q[lane] = lane == 0 ? 1.0F : 0.0F;
        return 0;
    }
    if (confidence && lane == 0) *confidence = 1.0f / mass;
    const float probability = weight / mass;
    if (lane < Candidates) q[lane] = probability;
    float uniform = lane == 0 ? sampling_detail::sampling_uniform(
                                    seed, position, kSamplePurposeDFlash2Proposal, 0U)
                              : 0.0F;
    uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < Candidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits =
        __ballot_sync(kFullWarpMask, lane < Candidates && probability > 0 && uniform < cumulative);
    const unsigned positive = __ballot_sync(kFullWarpMask, lane < Candidates && probability > 0);
    return hits ? __ffs(hits) - 1 : (positive ? 31 - __clz(positive) : 0);
}

} // namespace ninfer::ops::candidate_path_detail
