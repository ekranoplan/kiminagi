#pragma once

// Qwen4 greedy sampling on RDNA 3. Split a vocabulary row into tiles
// without changing the original ordering for ties or skipping -infinity.
namespace kiminagi {
struct Candidate {
    float score;
    int id;
};

static constexpr int lanes = 1024;
static constexpr int tiles = 16;
static constexpr int vocab = 248320;

static __global__ void vocabulary_tiles(const float * logits, Candidate * results) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = blockIdx.y;
    Candidate best = {-INFINITY, -1};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int id = (tile * 16 + i) * lanes + lane;
        if (id < vocab) {
            const float score = logits[id];
            if (score > best.score || (best.id < 0 && score == best.score)) best = {score, id};
        }
    }
    results[tile * lanes + lane] = best;
}

static __device__ Candidate wave_winner(Candidate best) {
    // Keep the local candidate on ties at every butterfly stage.
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1) {
        const float score = __shfl_xor(best.score, bit, 32);
        const int id = __shfl_xor(best.id, bit, 32);
        if (score > best.score) best = {score, id};
    }
    return best;
}

static __global__ void select_token(const Candidate * results, int * token) {
    __shared__ Candidate winners[32];
    const int lane = threadIdx.x;
    Candidate best = results[lane];
    #pragma unroll
    for (int i = 1; i < tiles; ++i) {
        const Candidate next = results[i * lanes + lane];
        if (next.score > best.score || (best.id < 0 && next.id >= 0)) best = next;
    }
    best = wave_winner(best);
    if (lane % 32 == 0) winners[lane / 32] = best;
    __syncthreads();
    if (lane < 32) {
        best = wave_winner(winners[lane]);
        if (lane == 0) *token = best.id;
    }
}
} // namespace kiminagi
