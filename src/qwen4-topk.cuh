#pragma once

// Single-row QSA selection. Keep the ordered keys resident across all
// four radix passes. Each wave owns a contiguous range for tie breaking.
static __global__ void qwen4_topk(const float * scores, int * ids, int n) {
    __shared__ int hist[8][256];
    __shared__ int totals[8], offsets[32];
    __shared__ unsigned prefix;
    __shared__ int rank;
    const int tid = threadIdx.x, wave = tid/32, lane = tid%32;
    const int start = wave*256 + lane;
    unsigned keys[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = start + 32*j;
        keys[j] = i < n ? top_k_float_to_ordered(scores[i]) : 0;
    }
    unsigned value = 0, mask = 0;
    int remaining = 512;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid/256][tid%256] = 0;
        hist[4+tid/256][tid%256] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (start + 32*j < n && (keys[j] & mask) == value)
                atomicAdd(&hist[wave%8][(keys[j] >> shift) & 255], 1);
        }
        __syncthreads();
        int sum = 0, count = 0;
        const int bin = 255 - tid;
        if (tid < 256) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) count += hist[j][bin];
            sum = count;
            #pragma unroll
            for (int j = 1; j < 32; j *= 2) {
                int prev = __shfl_up(sum, j, 32);
                if (lane >= j) sum += prev;
            }
            if (lane == 31) totals[wave] = sum;
        }
        __syncthreads();
        if (tid < 256) {
            int above = sum - count;
            #pragma unroll
            for (int j = 0; j < 7; ++j) if (j < wave) above += totals[j];
            if (above < remaining && remaining <= above + count) {
                prefix = value | (unsigned(bin) << shift);
                rank = remaining - above;
            }
        }
        __syncthreads();
        value = prefix;
        remaining = rank;
        mask |= 255u << shift;
    }
    // Pack both counts into a single prefix scan. Neither can exceed 8192.
    int counts = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        counts += keys[j] > value;
        counts += (start+32*j < n && keys[j] == value) << 16;
    }
    counts = warp_reduce_sum<32,true>(counts);
    if (lane == 0) offsets[wave] = counts;
    __syncthreads();
    int base = offsets[lane];
    #pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int prev = __shfl_up(base, j, 32);
        if (lane >= j) base += prev;
    }
    base = __shfl(base, (wave+31)%32, 32);
    int greater = wave ? base & 65535 : 0;
    int equal = wave ? base >> 16 : 0;
    const unsigned before = (1u << lane) - 1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = start + 32*j;
        const unsigned gt = __ballot(keys[j] > value);
        const unsigned eq = __ballot(i < n && keys[j] == value);
        const int tie = equal + __popc(eq & before);
        if (keys[j] > value) ids[greater + __popc(gt & before)] = i;
        if (i < n && keys[j] == value && tie < remaining) ids[512 - remaining + tie] = i;
        greater += __popc(gt);
        equal += __popc(eq);
    }
}
