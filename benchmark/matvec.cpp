// Exercise the dense and routed one-token projections with inputs
// independent of the model. Compare the raw F32 results across images.
#include "ggml-cpp.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

struct Projection {
    ggml_type type;
    int width;
    int rows;
    bool routed = false;
};

bool check(ggml_backend_t backend, Projection p, bool strided, std::mt19937 & rng, int & samples) {
    ggml_context_ptr storage(ggml_init({1024*1024, nullptr, true}));
    auto * ctx = storage.get();
    if (!ctx) return false;
    const int channels = p.routed ? 8 : 1;
    const int stride = p.width + (strided ? 16 : 0);
    auto w = ggml_new_tensor_3d(ctx, p.type, p.width, p.rows, p.routed ? 256 : 1);
    auto data = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride, channels);
    auto x = strided ? ggml_view_2d(ctx, data, p.width, channels, stride*sizeof(float), 0) : data;
    auto ids = p.routed ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, channels) : nullptr;
    auto y = ids ? ggml_mul_mat_id(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    auto graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer || !ggml_backend_supports_op(backend, y)) return false;
    std::vector<float> input(stride*channels), output(ggml_nelements(y));
    constexpr std::array<int32_t, 8> experts{0, 1, 17, 63, 128, 173, 222, 255};
    auto random_float = [&] { return float(int(rng()%65536) - 32768) / 32768; };

    // Quantize in strips to bound host memory. Populate only the experts
    // selected below, including the first and last indices.
    constexpr int strip = 128;
    std::vector<float> weights(p.width*strip);
    std::vector<uint8_t> packed(ggml_row_size(p.type, p.width)*strip);
    for (int c = 0; c < channels; ++c) {
        for (int row = 0; row < p.rows; row += strip) {
            const int n = std::min(p.rows - row, strip);
            std::generate_n(weights.begin(), n*p.width, random_float);
            if (!row) std::fill_n(weights.begin(), p.width, 0.f);
            const size_t size = ggml_quantize_chunk(p.type, weights.data(), packed.data(), 0, n, p.width, nullptr);
            if (size != n * w->nb[1]) return false;
            ggml_backend_tensor_set(w, packed.data(), experts[c]*w->nb[2] + row*w->nb[1], size);
        }
    }

    // Cover signed zero, individual columns, rounding boundaries and random values.
    for (int trial = 0; trial < 16; ++trial) {
        for (size_t j = 0; j < input.size(); ++j) {
            float v = random_float();
            switch (trial) {
                case 0: v = 0; break;
                case 1: v = j%2 ? -0.f : 0.f; break;
                case 2: v = j%2 ? 1.f : -1.f; break;
                case 3: v = (j % stride == 0 || j % stride == unsigned(p.width-1)) ? 1.f : 0.f; break;
                case 4: v *= 1e-6f; break;
                case 5: v *= 128; break;
                case 6: v = j % 32 == 0 ? 1 : 0.5f/127.f; break;
                case 7: v = -1.f; break;
            }
            input[j] = v;
        }
        if (ids) {
            auto picks = experts;
            std::shuffle(picks.begin(), picks.end(), rng);
            if (trial % 3 == 0) picks[1] = picks[0];
            if (trial % 4 == 0) picks[2] = -1;
            ggml_backend_tensor_set(ids, picks.data(), 0, ggml_nbytes(ids));
        }
        ggml_backend_tensor_set(data, input.data(), 0, ggml_nbytes(data));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
        for (float z : output) if (!std::isfinite(z)) return false;
        if (fwrite(output.data(), sizeof(float), output.size(), stdout) != output.size()) return false;
        ++samples;
    }
    return true;
}

} // namespace

int verify_matvec() {
    int samples = 0;
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    if (!backend) return 1;
    std::mt19937 rng(348);
    constexpr Projection projections[] = {
        {GGML_TYPE_Q8_0, 512, 2048}, {GGML_TYPE_Q8_0, 2048, 8192}, {GGML_TYPE_Q8_0, 4096, 2048},
        {GGML_TYPE_Q8_0, 8192, 260}, {GGML_TYPE_Q5_K, 2048, 12288}, {GGML_TYPE_Q4_K, 512, 2048, true}
    };
    for (auto p : projections) {
        if (!check(backend.get(), p, false, rng, samples) ||
            (p.routed && !check(backend.get(), p, true, rng, samples))) {
            fprintf(stderr, "Failed %s %d x %d at sample %d\n", ggml_type_name(p.type), p.width, p.rows, samples);
            return 1;
        }
    }
    ggml_quantize_free();
    fprintf(stderr, "%d samples\n", samples);
    return fflush(stdout) != 0;
}
