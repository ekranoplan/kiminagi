#pragma once

// Score a pooled KV cache row directly instead of materializing a
// second FP32 copy. The four heads use the same lane order as the lightning indexer.
static __global__ void qwen4_pool_scores(const half * cache, size_t stride, const int * cells,
        const float4 * q, const half * mask, float scale, float * scores, int n) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= n) return;
    const half2 * k = (const half2 *)(cache + cells[row]*stride) + 2*lane;
    const float2 a = __half22float2(k[0]), b = __half22float2(k[1]);
    float sum = 0;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 x = q[32*h + lane];
        float dot = 0;
        ggml_cuda_mad(dot, x.x, a.x);
        ggml_cuda_mad(dot, x.y, a.y);
        ggml_cuda_mad(dot, x.z, b.x);
        ggml_cuda_mad(dot, x.w, b.y);
        dot = warp_reduce_sum<32,true>(dot);
        sum += (dot > 0 ? dot : 0.0f) * scale;
    }
    if (lane == 0) scores[row] = sum + __half2float(mask[row]);
}

static bool try_qwen4_scores(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    auto * get = graph->nodes[i];
    if (get->op != GGML_OP_GET_ROWS || get->ne[0] != 128 || i+3 >= graph->n_nodes) return false;
    auto * view = graph->nodes[i+1];
    auto * fill = graph->nodes[i+2];
    auto * score = graph->nodes[i+3];
    if (view->op != GGML_OP_RESHAPE || view->src[0] != get || fill->op != GGML_OP_FILL ||
        score->op != GGML_OP_LIGHTNING_INDEXER || score->src[1] != view || score->src[2] != fill ||
        !ggml_is_vector(score) || !ggml_node_has_n_uses(graph, i,1) ||
        ggml_node_get_use_count(graph, i+1) != 1 || (view->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        !ggml_node_has_n_uses(graph, i+2,1)) return false;
    auto * k = get->src[0];
    auto * cells = get->src[1];
    auto * q = score->src[0];
    auto * mask = score->src[3];
    if (!mask || !ggml_is_matrix(k) || !ggml_is_vector(cells) || ggml_nelements(mask) != score->ne[0] ||
        mask->ne[0] != score->ne[0] || view->ne[0] != 128 || view->ne[1] != 1 ||
        !ggml_is_contiguous(mask) || ggml_nelements(q) != 512 || ggml_nelements(fill) != 4 ||
        ggml_cuda_tensors_overlap(q, score) || ggml_cuda_tensors_overlap(k, score) || ggml_cuda_tensors_overlap(mask, score) ||
        k->type != GGML_TYPE_F16 || k->nb[0] != 2 || cells->type != GGML_TYPE_I32 ||
        ggml_nelements(cells) != score->ne[0] || q->type != GGML_TYPE_F32 || q->ne[0] != 128 ||
        q->ne[1] != 4 || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(q) ||
        !ggml_is_contiguous(cells) || ggml_cuda_tensors_overlap(cells, score)) return false;
    qwen4_pool_scores<<<(score->ne[0]+7)/8,256,0,ctx.stream()>>>((const half *)k->data, k->nb[1]/2,
        (const int *)cells->data, (const float4 *)q->data, (const half *)mask->data,
        ggml_get_op_params_f32(fill,0), (float *)score->data, score->ne[0]);
    return true;
}
