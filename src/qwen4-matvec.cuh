#pragma once

// Preserve the lane assignment and the ordered eight-wave reduction
// of the RDNA3 MMVQ kernel while exposing all iterations to the scheduler.
template<int K, bool scale = false>
static __global__ void qwen4_q8(const void * weights, const block_q8_1 * x, float * out) {
    static_assert(VDR_Q8_0_Q8_1_MMVQ == 2 && K % 2048 == 0);
    __shared__ float partial[7][32];
    const int tid = threadIdx.x;
    const int wave = tid / 32, lane = tid % 32;
    float v = 0.0f;
    #pragma unroll
    for (int i = 0; i < K/2048; ++i) {
        const int b = 64*i + tid/4;
        v += vec_dot_q8_0_q8_1(weights, x + b, blockIdx.x*(K/32) + b, 2*(tid%4));
    }
    if (wave) partial[wave-1][lane] = v;
    __syncthreads();
    if (wave) return;
    #pragma unroll
    for (int i = 0; i < 7; ++i) v += partial[i][lane];
    v = warp_reduce_sum<32, true>(v);
    if (lane == 0) out[blockIdx.x] = scale ? v * 0.25f + 0.0f : v;
}

// A 512-wide Q8_0 row has two wave partials. Keep the same
// per-lane rounding and reduction tree without an LDS exchange.
static __global__ void qwen4_q8_down(const void * weights, const block_q8_1 * x, float * out) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const int b = 8*w + lane/4;
        float v = vec_dot_q8_0_q8_1(weights, x+b, row*16+b, 2*(lane%4));
        asm volatile("" : "+v"(v));
        sum += v;
    }
    sum = warp_reduce_sum<32, true>(sum);
    if (lane == 0) out[row] = sum;
}

// A Q5_K projection uses four pairs of 256-element blocks per row.
// A routed Q4_K down-projection uses one pair. One wave per output.
template<bool routed>
static __global__ void qwen4_k_matvec(const void * weights, const block_q8_1 * x,
        const int * ids, float * out) {
    static_assert(QI4_K / VDR_Q4_K_Q8_1_MMVQ == 16 && QI5_K / VDR_Q5_K_Q8_1_MMVQ == 16);
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float v = 0.0f;
    if constexpr (routed) {
        const int expert = ids[blockIdx.y];
        if (expert >= 0) {
            const int off = (expert * 2048 + row)*2 + lane/16;
            v += vec_dot_q4_K_q8_1(weights, x + blockIdx.y*16 + (lane/16)*8, off, 2*(lane%16));
        }
        out += blockIdx.y * 2048;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = 2*i + lane/16;
            v += vec_dot_q5_K_q8_1(weights, x + 8*b, 8*row + b, 2*(lane%16));
        }
    }
    asm volatile("" : "+v"(v));
    v = warp_reduce_sum<32, true>(v);
    if (lane == 0) out[row] = v;
}
