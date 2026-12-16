#pragma once

// Read coalesced channels directly from the projection. Only tile zero
// reads and replaces the three history values for its channel. Later
// tiles take their whole window from the immutable projection.
template<int tile>
static __global__ void qwen4_conv(const float * x, size_t stride, const float * weights,
        float * state, float * out, int tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y * tile;
    float window[tile + 3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        window[j] = t == 0 ? state[3*c+j] : x[(t+j-3)*stride+c];
    }
    #pragma unroll
    for (int j = 0; j < tile; ++j) {
        window[j+3] = t+j < tokens ? x[(t+j)*stride+c] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < tile; ++j) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) sum += window[j+k] * weights[4*c+k];
        if (t+j < tokens) out[(t+j)*8192+c] = ggml_cuda_op_silu_single(sum + 0.0f);
    }
    if (t == 0) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            state[3*c+j] = tile == 1 ? window[j+1] : x[(tokens-3+j)*stride+c];
        }
    }
}
