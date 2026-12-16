#pragma once
#include "qwen4-matvec.cuh"

// Included by the pinned HIP backend after its graph matching helpers.
// Shared expert gating in single-token decode. Round the product before
// adding the routed experts, as in the separate MUL and ADD kernels.
static __global__ void qwen4_shared_gate(const float * gate, const float * shared,
                                         const float * routed, float * out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float w = 1.0f / (1.0f + expf(-gate[0]));
    asm volatile("" : "+v"(w));
    float product = shared[i] * w;
    asm volatile("" : "+v"(product));
    out[i] = routed[i] + product;
}

// The allocator may reuse a residual row for a different normalized
// row or for packed bytes. Read all four streams before any store.
// Preserve the two wave reductions per 2048-element row.
static __global__ void qwen4_post_norm(const float4 * x, const float4 * residual,
        const float * inject, const float4 * gamma, float4 * post, float4 * norm,
        block_q8_1 * packed, float eps) {
    __shared__ float partial[4][16];
    const int tid = threadIdx.x, lane = tid % 32;
    const float4 a = x[tid % 512];
    float4 rows[2], factors[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 1024*j;
        const float p = 2.0f * (1.0f / (1.0f + expf(-inject[i/512])));
        factors[j] = gamma[i];
        const float4 b = residual[i];
        const float4 r = make_float4(a.x*p+b.x, a.y*p+b.y, a.z*p+b.z, a.w*p+b.w);
        rows[j] = r;
        const float sq = r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
        const float sum = warp_reduce_sum<32>(sq);
        if (lane == 0) partial[i/512][(tid%512)/32] = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = tid + 1024*j;
        const float4 r = rows[j], m = factors[j];
        post[i] = r;
        const float sumsq = warp_reduce_sum<32>(lane < 16 ? partial[i/512][lane] : 0.0f);
        const float scale = rsqrtf(sumsq / 2048.0f + eps);
        const float4 v = make_float4(scale*r.x*m.x, scale*r.y*m.y, scale*r.z*m.z, scale*r.w*m.w);
        norm[i] = v;
        const float peak = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const float d = peak / 127.0f;
        char4 q;
        q.x = peak == 0 ? 0 : roundf(v.x / d);
        q.y = peak == 0 ? 0 : roundf(v.y / d);
        q.z = peak == 0 ? 0 : roundf(v.z / d);
        q.w = peak == 0 ? 0 : roundf(v.w / d);
        const int sum = warp_reduce_sum<8>((int)q.x + q.y + q.z + q.w);
        ((char4 *)packed[i/8].qs)[i%8] = q;
        if (i%8 == 0) packed[i/8].ds = make_half2(d, d * sum);
    }
}

static bool try_qwen4_post(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    if (i + 4 >= graph->n_nodes || ctx.curr_stream_no != 0 ||
        graph->nodes[i]->op != GGML_OP_UNARY || ggml_get_unary_op(graph->nodes[i]) != GGML_UNARY_OP_SIGMOID ||
        !ggml_can_fuse_subgraph(graph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { i+2 }) ||
        !ggml_check_edges(graph, i, {{1, 0, 0}, {2, 2, 1}}) ||
        ggml_get_op_params_f32(graph->nodes[i+1], 1) != 0.0f) return false;
    auto * post = graph->nodes[i+2];
    auto * rms = graph->nodes[i+3];
    auto * norm = graph->nodes[i+4];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != post ||
        norm->op != GGML_OP_MUL || norm->src[0] != rms ||
        !ggml_cuda_can_fuse(graph, i+3, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) ||
        post->src[3] || post->ne[0] != 2048 || post->ne[1] != 4 || ggml_nelements(post) != 8192 ||
        ggml_nelements(post->src[0]) != 2048 || ggml_nelements(graph->nodes[i]->src[0]) != 4 ||
        !ggml_are_same_shape(post, post->src[1]) || !ggml_are_same_shape(post, norm) ||
        !ggml_are_same_shape(post, norm->src[1]) || ggml_get_op_params_f32(graph->nodes[i+1], 0) != 2.0f)
        return false;
    auto * scratch = ggml_cuda_convert_scratch(norm);
    if (!scratch || ggml_nbytes(scratch) < 256*sizeof(block_q8_1)) return false;
    auto * inject = graph->nodes[i]->src[0];
    for (auto * t : { post->src[0], post->src[1], inject, graph->nodes[i], graph->nodes[i+1], post, norm, norm->src[1] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (uintptr_t)t->data % 16) return false;
    }
    // Input/output aliasing is safe across the barrier, but none of
    // the three outputs may overlap each other.
    if (ggml_cuda_tensors_overlap(post, norm) || ggml_cuda_tensors_overlap(post, scratch) ||
        ggml_cuda_tensors_overlap(norm, scratch)) return false;
    ctx.convert_scratch_set(scratch, 4, GGML_TYPE_Q8_1);
    qwen4_post_norm<<<1, 1024, 0, ctx.stream()>>>((float4 *)post->src[0]->data, (float4 *)post->src[1]->data,
        (float *)inject->data, (float4 *)norm->src[1]->data, (float4 *)post->data, (float4 *)norm->data,
        (block_q8_1 *)scratch->data, ggml_get_op_params_f32(rms, 0));
    return true;
}

// Each wave handles one 128-wide GDN head, matching the vectorized
// RMS reduction. Pack all 32 heads as one unpadded projection input.
static __global__ void qwen4_gdn_norm(const float4 * x, const float4 * gamma, const float4 * gate,
        float4 * dst, block_q8_1 * packed, float eps) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    const float4 r = x[i], m = gamma[threadIdx.x], g = gate[i];
    const float sq = r.x*r.x + r.y*r.y + r.z*r.z + r.w*r.w;
    const float scale = rsqrtf(warp_reduce_sum<32>(sq) / 128.0f + eps);
    float4 v = make_float4(scale*r.x*m.x, scale*r.y*m.y, scale*r.z*m.z, scale*r.w*m.w);
    v.x *= 1.0f / (1.0f + expf(-g.x));
    v.y *= 1.0f / (1.0f + expf(-g.y));
    v.z *= 1.0f / (1.0f + expf(-g.z));
    v.w *= 1.0f / (1.0f + expf(-g.w));
    dst[i] = v;
    const float peak = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float d = peak / 127.0f;
    char4 q;
    q.x = peak == 0 ? 0 : roundf(v.x / d);
    q.y = peak == 0 ? 0 : roundf(v.y / d);
    q.z = peak == 0 ? 0 : roundf(v.z / d);
    q.w = peak == 0 ? 0 : roundf(v.w / d);
    const int sum = warp_reduce_sum<8>((int)q.x + q.y + q.z + q.w);
    ((char4 *)packed[i/8].qs)[i%8] = q;
    if (i%8 == 0) packed[i/8].ds = make_half2(d, d * sum);
}

static bool try_qwen4_gdn_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * rms = graph->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || rms->ne[0] != 128 || ggml_nelements(rms) != 4096 ||
        ctx.curr_stream_no != 0 || i+5 >= graph->n_nodes) return false;
    auto * mul = graph->nodes[i+1];
    auto * sig = graph->nodes[i+4];
    auto * dst = graph->nodes[i+5];
    if (mul->op != GGML_OP_MUL || mul->src[0] != rms || ggml_nelements(mul->src[1]) != 128 ||
        graph->nodes[i+2]->op != GGML_OP_VIEW || graph->nodes[i+3]->op != GGML_OP_VIEW ||
        sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        dst->op != GGML_OP_MUL || dst->src[0] != mul || dst->src[1] != sig ||
        !ggml_are_same_shape(rms, sig) || !ggml_node_has_n_uses(graph, i, 1) ||
        !ggml_node_has_n_uses(graph, i+1, 1) || !ggml_node_has_n_uses(graph, i+4, 1)) return false;
    auto * scratch = ggml_cuda_convert_scratch(dst);
    if (!scratch || ggml_nbytes(scratch) < 128*sizeof(block_q8_1)) return false;
    for (auto * t : { rms->src[0], mul->src[1], sig->src[0], dst }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (uintptr_t)t->data % 16 ||
            (t->data != dst->data && ggml_cuda_tensors_overlap(t, dst))) return false;
    }
    ctx.convert_scratch_set(scratch, ggml_nrows(dst), GGML_TYPE_Q8_1);
    qwen4_gdn_norm<<<32, 32, 0, ctx.stream()>>>((const float4 *)rms->src[0]->data,
        (const float4 *)mul->src[1]->data, (const float4 *)sig->src[0]->data,
        (float4 *)dst->data, (block_q8_1 *)scratch->data, ggml_get_op_params_f32(rms, 0));
    return true;
}

// Reproduce the F32 MMVF reduction for a scalar shared-expert gate.
// Each group recomputes the scalar to keep the output writes parallel.
static __global__ void qwen4_gate_dot(const float2 * weights, const float2 * input,
        const float * shared, const float * routed, float * out) {
    __shared__ float partial[8];
    const int tid = threadIdx.x;
    float dot = 0.0f;
    #pragma unroll
    for (int j = tid; j < 1024; j += 256) {
        ggml_cuda_mad(dot, weights[j].x, input[j].x);
        ggml_cuda_mad(dot, weights[j].y, input[j].y);
    }
    dot = warp_reduce_sum<32, true>(dot);
    if (tid % 32 == 0) partial[tid/32] = dot;
    __syncthreads();
    float w = warp_reduce_sum<32, true>(tid % 32 < 8 ? partial[tid % 32] : 0.0f);
    w = 1.0f / (1.0f + expf(-__shfl(w, 0, 32)));
    asm volatile("" : "+v"(w));
    {
        const int j = blockIdx.x * 256 + tid;
        float product = shared[j] * w;
        asm volatile("" : "+v"(product));
        out[j] = routed[j] + product;
    }
}

static bool try_qwen4_gate_dot(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * dot = graph->nodes[i];
    if (dot->op != GGML_OP_MUL_MAT || !ggml_is_scalar(dot) ||
        ggml_nelements(dot->src[0]) != 2048 || ggml_nelements(dot->src[1]) != 2048 ||
        ggml_get_src_scale(dot, 0) || i+3 >= graph->n_nodes ||
        !ggml_can_fuse_subgraph(graph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i+3 }))
        return false;
    auto * sig = graph->nodes[i+1];
    auto * mul = graph->nodes[i+2];
    auto * add = graph->nodes[i+3];
    if (sig->src[0] != dot || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->src[1] != sig || add->src[1] != mul || ggml_nelements(add) != 2048 ||
        !ggml_are_same_shape(mul->src[0], add) || !ggml_are_same_shape(add->src[0], add)) return false;
    for (auto * t : { dot->src[0], dot->src[1], dot, sig, mul->src[0], mul, add->src[0], add }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    for (auto * t : { mul->src[0], add->src[0] })
        if (t->data != add->data && ggml_cuda_tensors_overlap(t, add)) return false;
    if (ggml_cuda_tensors_overlap(dot->src[1], add)) return false;
    qwen4_gate_dot<<<8, 256, 0, ctx.stream()>>>((const float2 *)dot->src[0]->data,
        (const float2 *)dot->src[1]->data, (const float *)mul->src[0]->data,
        (const float *)add->src[0]->data, (float *)add->data);
    return true;
}

// One wave per expert output, one workgroup per Q8_1 block.
template<bool routed>
static __global__ void qwen4_experts(const void * up, const void * gate,
        const block_q8_1 * x, const int * ids, float * out, block_q8_1 * packed) {
    __shared__ float values[32];
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int row = 32*blockIdx.x + threadIdx.x/32;
    const int expert = routed ? ids[slot] : 0;
    if (expert < 0) {
        if (threadIdx.x < 32) out[slot*512 + blockIdx.x*32 + lane] = 0;
        if (threadIdx.x == 0) packed[slot*16 + blockIdx.x] = {};
        return;
    }
    float u = 0, g = 0;
    if constexpr (routed) {
        #pragma unroll
        for (int k = 0; k < 8; k += 4) {
            const int b = k + lane/8;
            const int off = (expert * 512 + row)*8 + b;
            u += vec_dot_iq4_xs_q8_1(up, x+8*b, off, 4*(lane%8));
            g += vec_dot_iq4_xs_q8_1(gate, x+8*b, off, 4*(lane%8));
        }
    } else {
        // Replay the eight Q8_0 wave partials in register order. Round
        // both products before the add, as in the LDS reduction.
        static_assert(VDR_Q8_0_Q8_1_MMVQ == 2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int b = k*8 + lane/4;
            float a = vec_dot_q8_0_q8_1(up, x+b, row*64+b, 2*(lane%4));
            float c = vec_dot_q8_0_q8_1(gate, x+b, row*64+b, 2*(lane%4));
            asm volatile("" : "+v"(a), "+v"(c));
            u += a;
            g += c;
        }
    }
    u = warp_reduce_sum<32, true>(u);
    g = warp_reduce_sum<32, true>(g);
    if (lane == 0) values[threadIdx.x/32] = u * ggml_cuda_op_silu_single(g);
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int id = slot * 16 + blockIdx.x;
    const float v = values[threadIdx.x];
    out[id*32 + lane] = v;
    const float peak = warp_reduce_max<32>(fabsf(v));
    const float d = peak / 127.0f;
    const int8_t q = peak == 0 ? 0 : roundf(v/d);
    const int sum = warp_reduce_sum<32, true>((int)q);
    packed[id].qs[lane] = q;
    if (lane == 0) packed[id].ds = make_half2(d, d*sum);
}

// Interleaved [query | gate] per head. Read the gate in place and
// pack the gated flash-attention output for its Q8_0 projection.
static __global__ void qwen4_attention_gate(const float * x, const float * gate,
        float * out, block_q8_1 * packed) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float v = x[i] * (1.0f / (1.0f + expf(-gate[i + (i/256)*256])));
    out[i] = v;
    const float peak = warp_reduce_max<32>(fabsf(v));
    const float d = peak / 127.0f;
    const int8_t q = peak == 0 ? 0 : roundf(v/d);
    const int sum = warp_reduce_sum<32, true>((int)q);
    packed[i/32].qs[i%32] = q;
    if (i%32 == 0) packed[i/32].ds = make_half2(d, d*sum);
}

static bool try_qwen4_attention(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * c = graph->nodes[i];
    if (c->op != GGML_OP_CONT || c->ne[0] != 4096 || !ggml_is_vector(c) ||
        ctx.curr_stream_no != 0 || i+2 >= graph->n_nodes) return false;
    auto * g = c->src[0];
    auto * sig = graph->nodes[i+1];
    auto * dst = graph->nodes[i+2];
    if (g->ne[0] != 256 || g->ne[1] != 16 || g->nb[0] != 4 || g->nb[1] != 2048 ||
        g->type != GGML_TYPE_F32 || sig->op != GGML_OP_UNARY || sig->src[0] != c ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || dst->op != GGML_OP_MUL ||
        dst->src[1] != sig || !ggml_are_same_shape(dst,c) || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst) || !ggml_is_contiguous(dst->src[0]) ||
        !ggml_node_has_n_uses(graph,i,1) || !ggml_node_has_n_uses(graph,i+1,1) ||
        ggml_cuda_tensors_overlap(g, dst)) return false;
    auto * scratch = ggml_cuda_convert_scratch(dst);
    if (!scratch) return false;
    ctx.convert_scratch_set(scratch, 1, GGML_TYPE_Q8_1);
    qwen4_attention_gate<<<32,128,0,ctx.stream()>>>((float *)dst->src[0]->data, (float *)g->data,
        (float *)dst->data, (block_q8_1 *)scratch->data);
    return true;
}

static bool try_qwen4_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    ggml_tensor * sig = graph->nodes[i];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        !ggml_is_scalar(sig) || !ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 2 })) return false;
    ggml_tensor * mul = graph->nodes[i+1];
    ggml_tensor * add = graph->nodes[i+2];
    if (mul->src[1] != sig || add->src[1] != mul || ggml_nelements(add) != 2048 ||
        !ggml_are_same_shape(mul->src[0], add) || !ggml_are_same_shape(add->src[0], add)) return false;
    for (auto * t : { sig->src[0], sig, mul->src[0], mul, add->src[0], add }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    if (ggml_cuda_tensors_overlap(sig->src[0], add)) return false;
    for (auto * vec : { mul->src[0], add->src[0] }) {
        if (vec->data != add->data && ggml_cuda_tensors_overlap(vec, add)) return false;
    }
    qwen4_shared_gate<<<8, 256, 0, ctx.stream()>>>((const float *) sig->src[0]->data,
        (const float *) mul->src[0]->data, (const float *) add->src[0]->data, (float *) add->data);
    return true;
}

// A wave writes the 32 values and the two scale fields of a Q8_1 block.
static __device__ __forceinline__ void qwen4_hc_pack(float a, block_q8_1 * packed, int i) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(a));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(a / d);
    const int sum = warp_reduce_sum<QK8_1, true>((int) q);
    block_q8_1 & b = packed[i / QK8_1];
    b.qs[i % QK8_1] = q;
    if (i % QK8_1 == 0) b.ds = make_half2(d, d * sum);
}

// Qwen4 HC: scale all 260 outputs, activate the first 256 and prepare the
// Q6_K projection input. The last four scaled values feed the residual path.
static __global__ void qwen4_hc_input(const float * x, float * scaled, float * activated, block_q8_1 * packed) {
    const int i = threadIdx.x;
    const float v = i < 260 ? x[i] * 0.25f + 0.0f : 0.0f;
    __syncthreads(); // an allocator may recycle x for the SiLU result
    if (i < 260) scaled[i] = v;
    if (i >= 256) return;

    const float a = ggml_cuda_op_silu_single(v);
    activated[i] = a;
    qwen4_hc_pack(a, packed, i);
}

// Each 256-column Q6_K row has just 16 nonzero lane contributions.
// RDNA3 reduces the two halves independently before combining them, so
// placing another row in the otherwise empty half preserves the sum tree.
static __global__ void qwen4_hc_up(const void * weights, const block_q8_1 * packed, float * out) {
    static_assert(QI6_K / VDR_Q6_K_Q8_1_MMVQ == 16);
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    const int lane = threadIdx.x % 16;
    float x = vec_dot_q6_K_q8_1(weights, packed, row, lane * VDR_Q6_K_Q8_1_MMVQ);
    asm volatile("" : "+v"(x)); // round before the first DPP addition
    const float sum = warp_reduce_sum<16>(x);
    if (lane == 0) out[row] = sum;
}

// Each half-wave computes four gates for the same feature. Reuse
// their reductions immediately, then pack one Q8_1 block per workgroup.
template<bool fused>
static __global__ void qwen4_hc_mix(const void * weights, const void * input,
        float * gates, const float * x, float * out, block_q8_1 * dst) {
    __shared__ float values[32];
    const int lane = threadIdx.x % 16;
    const int col = blockIdx.x * 32 + threadIdx.x / 16;
    // Repack the same 256 scaled features in LDS in every group.
    // This avoids one launch and one global intermediate per HC step.
    const block_q8_1 * packed = (const block_q8_1 *)input;
    __shared__ block_q8_1 work[8];
    if constexpr (fused) {
        const int i = threadIdx.x;
        if (i < 256) {
            const float a = ggml_cuda_op_silu_single(((const float *)input)[i]);
            qwen4_hc_pack(a, work, i);
        }
        __syncthreads();
        packed = work;
    }
    float sum = 0;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int row = col + 2048*h;
        float v = vec_dot_q6_K_q8_1(weights, packed, row, lane * VDR_Q6_K_Q8_1_MMVQ);
        asm volatile("" : "+v"(v));
        const float gate = warp_reduce_sum<16>(v);
        if (lane == 0) {
            gates[row] = gate;
            sum += x[row] * (1.0f / (1.0f + expf(-gate)));
        }
    }
    if (lane == 0) values[threadIdx.x / 16] = 0.25f * sum;
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const float a = values[threadIdx.x];
    out[blockIdx.x * 32 + threadIdx.x] = a;
    qwen4_hc_pack(a, dst, blockIdx.x * 32 + threadIdx.x);
}

static int try_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int start) {
    const bool fuse = graph->nodes[start]->op == GGML_OP_MUL_MAT;
    const int i = start + int(fuse);
    if (i >= graph->n_nodes) return 0;
    ggml_tensor * scale = graph->nodes[i];
    if (scale->op != GGML_OP_SCALE || scale->ne[0] != 260 || !ggml_is_vector(scale) ||
        ggml_get_op_params_f32(scale, 0) != 0.25f || ggml_get_op_params_f32(scale, 1) != 0.0f) return 0;
    int j = i + 1;
    while (j < graph->n_nodes && graph->nodes[j]->op == GGML_OP_VIEW) ++j;
    if (j + 1 >= graph->n_nodes) return 0;
    ggml_tensor * act = graph->nodes[j];
    ggml_tensor * mm = graph->nodes[j+1];
    if (act->op != GGML_OP_UNARY || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU ||
        act->src[0]->view_src != scale || act->src[0]->view_offs != 0 ||
        act->ne[0] != 256 || !ggml_is_vector(act) ||
        mm->op != GGML_OP_MUL_MAT || mm->src[1] != act || mm->src[0]->type != GGML_TYPE_Q6_K ||
        mm->src[0]->ne[0] != 256 || !ggml_is_contiguous(mm->src[0]) ||
        mm->ne[0] != 8192 || !ggml_is_vector(mm) || ggml_get_src_scale(mm, 0) ||
        !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) || !(act->flags & GGML_TENSOR_FLAG_COMPUTE)) return 0;
    for (auto * t : { scale->src[0], scale, act->src[0], act, mm }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return 0;
    }
    if (ggml_cuda_tensors_overlap(scale, act)) return 0;
    int k = j + 2;
    while (k < graph->n_nodes && graph->nodes[k]->op == GGML_OP_RESHAPE) ++k;
    auto * dst = k < graph->n_nodes ? graph->nodes[k] : nullptr;
    ggml_tensor * scratch = nullptr;
    if (ctx.curr_stream_no == 0 && dst && dst->op == GGML_OP_DSV4_HC_PRE && dst->src[1]->view_src == mm &&
        dst->src[0]->ne[0] == 2048 && dst->src[0]->ne[1] == 4 && ggml_nelements(dst) == 2048 &&
        ggml_get_op_params_f32(dst, 0) == 0.25f && ggml_get_op_params_i32(dst, 1) &&
        dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst->src[0]) && ggml_is_contiguous(dst) &&
        !ggml_cuda_tensors_overlap(dst, mm) && !ggml_cuda_tensors_overlap(dst, dst->src[0])) {
        scratch = ggml_cuda_convert_scratch(dst);
    }

    // Optionally include the Q8_0 projection before SCALE. The four
    // injection values stay live in scale. Only the projection and the
    // SiLU output may be omitted, and only if they have no other uses.
    ggml_cuda_pool_alloc<block_q8_1> packed(ctx.pool());
    if (fuse) {
        auto * proj = graph->nodes[start];
        auto * w = proj->src[0];
        auto * x = proj->src[1];
        if (!scratch || scale->src[0] != proj || !ggml_is_vector(proj) || proj->ne[0] != 260 ||
            w->type != GGML_TYPE_Q8_0 || w->ne[0] != 8192 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            ggml_get_src_scale(proj, 0) || !ggml_is_vector(x) || !x->view_src || !ggml_is_contiguous(x) ||
            !ggml_node_has_n_uses(graph, start, 1) || !ggml_node_has_n_uses(graph, j, 1) ||
            ggml_cuda_tensors_overlap(scale, mm) || ggml_cuda_tensors_overlap(scale, dst) ||
            ggml_cuda_tensors_overlap(scale, scratch) || ggml_cuda_tensors_overlap(scale, dst->src[0])) return 0;
        auto * data = (const block_q8_1 *)ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_Q8_1);
        auto * in = ggml_cuda_convert_scratch(x->view_src);
        if (!data || !in || in->data != data || ggml_cuda_tensors_overlap(scale, in)) return 0;
        qwen4_q8<8192, true><<<260, 256, 0, ctx.stream()>>>(w->data, data, (float *)scale->data);
    } else {
        packed.alloc(256 / QK8_1);
        qwen4_hc_input<<<1, 288, 0, ctx.stream()>>>((const float *)scale->src[0]->data,
            (float *)scale->data, (float *)act->data, packed.get());
    }
    if (scratch) {
        ctx.convert_scratch_set(scratch, 1, GGML_TYPE_Q8_1);
        auto kernel = fuse ? qwen4_hc_mix<true> : qwen4_hc_mix<false>;
        kernel<<<64, 512, 0, ctx.stream()>>>(mm->src[0]->data, fuse ? scale->data : packed.get(),
            (float *)mm->data, (const float *)dst->src[0]->data, (float *)dst->data, (block_q8_1 *)scratch->data);
        return k - start;
    }
    qwen4_hc_up<<<1024, 128, 0, ctx.stream()>>>(mm->src[0]->data, packed.get(), (float *)mm->data);
    return j + 1 - i;
}
