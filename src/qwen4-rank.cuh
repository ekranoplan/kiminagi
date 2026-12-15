#pragma once

// All waves evaluate the same softmax. Each wave ranks eight
// experts against the full row. Keep the original summation order for
// selected probabilities, including collisions in the same lane.
static __global__ void qwen4_rank(const float * logits, float * weights, int * ids,
                                 float clamp, float scale, float bias) {
    __shared__ float scores[256];
    __shared__ int selected[8];
    const int id = threadIdx.x;
    const int lane = id % 32;
    float w[8];
    #pragma unroll
    for (int j=0; j<8; ++j) w[j] = logits[32*j+lane];
    softmax_warp_inplace<8,false>(w,256,lane);
    const int wave = id / 32;
    #pragma unroll
    for (int i=0; i<8; ++i)
        if (isnan(w[i])) w[i] = -FLT_MAX;
    if (wave < 8) scores[id] = w[wave];
    // Each wave ranks eight candidates, each lane compares eight scores.
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const float v = __shfl(w[j], wave, 32);
        int rank = 0;
        #pragma unroll
        for (int i=0; i<8; ++i)
            rank += w[i] > v || (w[i] == v && (i < j || (i == j && lane < wave)));
        rank = warp_reduce_sum<32,true>(rank);
        if (lane == 0 && rank < 8) selected[rank] = 32*j+wave;
    }
    __syncthreads();
    if (id >= 32) return;
    float total = 0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        const int sid = selected[j];
        if (sid % 32 == lane) total += scores[sid];
    }
    const float inv = 1.0f / (max(warp_reduce_sum<32>(total), clamp) + bias);
    if (lane < 8) {
        ids[lane] = selected[lane];
        weights[lane] = scores[selected[lane]] * inv * scale;
    }
}
