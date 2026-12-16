// Exercise the HIP backend through the same ggml graph op as the indexer.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

// The pinned radix path sorts by ordered IEEE bits, including signed
// zeros and NaN payloads. Equal keys prefer the lower column index.
static uint32_t key(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    return bits >> 31 ? ~bits : bits ^ 0x80000000u;
}

int main() {
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) return 1;
    std::mt19937 rng(42);
    constexpr int k = 512;
    int tests = 0;
    for (int n : {1025, 1279, 1280, 2047, 2048, 2049, 4095, 4096,
                  4097, 5952, 6016, 7168, 8191, 8192, 8193}) {
        auto ctx = ggml_init({1024*1024, nullptr, true});
        if (!ctx) return 1;
        auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        auto result = ggml_top_k(ctx, input, k);
        auto graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(graph, result);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer || !ggml_backend_supports_op(backend, result)) return 1;
        std::vector<float> scores(n);
        std::vector<int32_t> expected(n), actual(k);
        for (int trial = 0; trial < 40; ++trial) {
            for (float & x : scores) {
                switch (trial) {
                    case 0: x = -INFINITY; break;
                    case 1: x = INFINITY; break;
                    case 2: x = rng() % 2 ? -0.0f : 0.0f; break;
                    case 3: x = std::bit_cast<float>(UINT32_C(0xffffffff)); break;
                    default: x = trial % 2 ? float(rng() % 8) : std::bit_cast<float>(uint32_t(rng()));
                }
            }
            ggml_backend_tensor_set(input, scores.data(), 0, ggml_nbytes(input));
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
            ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
            std::iota(expected.begin(), expected.end(), 0);
            std::partial_sort(expected.begin(), expected.begin()+k, expected.end(), [&](int a, int b) {
                auto ka = key(scores[a]), kb = key(scores[b]);
                return ka == kb ? a < b : ka > kb;
            });
            // TOP_K promises a set of indices in unspecified order.
            std::sort(expected.begin(), expected.begin()+k);
            std::sort(actual.begin(), actual.end());
            if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
                fprintf(stderr, "top-k mismatch at n=%d trial=%d\n", n, trial);
                return 1;
            }
            ++tests;
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    printf("top-k OK (%d cases)\n", tests);
}
