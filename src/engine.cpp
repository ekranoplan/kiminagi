#include "llama.h"
#include "llama-ext.h"
#include <algorithm>
#include "engine.h"
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr char model_path[] = "/model/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

// This is the only sampler in the chain. The GPU returns a single ID,
// while the host implementation is used when inspecting raw logits.
static llama_sampler * make_greedy() {
    static llama_sampler_i ops = [] {
        llama_sampler_i api{};
        api.name = [](const llama_sampler *) { return "kiminagi-greedy"; };
        api.apply = [](llama_sampler *, llama_token_data_array * candidates) {
            candidates->selected = 0;
            for (size_t i = 1; i < candidates->size; ++i) {
                if (candidates->data[i].logit > candidates->data[candidates->selected].logit)
                    candidates->selected = i;
            }
        };
        api.backend_init = [](llama_sampler *, ggml_backend_buffer_type_t buffer, uint32_t) {
            return ggml_backend_dev_type(ggml_backend_buft_get_device(buffer)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        };
        api.backend_apply = [](llama_sampler *, ggml_context * ctx, ggml_cgraph *, llama_sampler_data * data) {
            data->sampled = ggml_argmax(ctx, data->logits);
            data->logits = nullptr;
        };
        return api;
    }();
    return llama_sampler_init(&ops, nullptr);
}


static void run(const std::vector<Request>& requests, bool benchmark, int capacity) {
    ggml_backend_dev_t devices[3]{};
    int count = 0;
    size_t available[2]{};
    for (size_t i = 0; i < ggml_backend_dev_count() && count < 2; ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        size_t total;
        ggml_backend_dev_memory(dev, &available[count], &total);
        devices[count++] = dev;
    }
    if (count != 2) throw std::runtime_error("Two HIP GPUs required");

    // 40 decoder blocks (~456 MiB each), skipped MTP slot and output slot.
    // Keep a contiguous range per GPU and balance spare memory.
    int first = std::clamp(21 + (int(available[0] >> 20) - int(available[1] >> 20)) / 912, 1, 39);
    float split[] = {first - 0.5f, 42.5f - first};
    fprintf(stderr, "Free MiB %zu/%zu, decoder blocks %d/%d\n",
            available[0] >> 20, available[1] >> 20, first, 40-first);
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 42;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.tensor_split = split;
    // The first HIP buffer clear initializes device code. Overlap it with
    // GGUF metadata and vocabulary loading, after choosing the layer split.
    // The worker owns only its small buffer and never accesses the model.
    auto ready = std::async([type = ggml_backend_dev_buffer_type(devices[0])] {
        if (auto * buffer = ggml_backend_buft_alloc_buffer(type, 4096)) {
            ggml_backend_buffer_clear(buffer, 0);
            ggml_backend_buffer_free(buffer);
        }
    });
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, mp), llama_model_free);
    ready.get();
    if (!model) throw std::runtime_error("Model load failed");
    auto vocab = llama_model_get_vocab(model.get());
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    llama_sampler_chain_add(sampler.get(), make_greedy());
    llama_sampler_seq_config config{0, sampler.get()};
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = capacity;
    cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.samplers = &config;
    cp.n_samplers = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("Context initialization failed");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    auto append = [&](llama_token token, llama_pos pos) {
        int i = llama_batch_ext_add_token(batch.get(), 0, token);
        llama_batch_ext_set_pos(batch.get(), i, &pos);
        return i;
    };
    if (benchmark) puts("case,prompt_tokens,max_tokens,prefill_ms,decode_steps,decode_tok_s");
    bool first_request = true;
    for (const auto& [name, text, limit] : requests) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_sampler_reset(sampler.get());
        llama_batch_ext_clear(batch.get());
        llama_synchronize(ctx.get());
        std::string prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n";
        prompt += text;
        prompt += "<|im_end|>\n<|im_start|>assistant\n<think></think>";
        std::vector<llama_token> tokens(capacity);
        int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), capacity, true, true);
        if (n <= 0 || n + limit > capacity) throw std::runtime_error("Prompt and generation exceed context capacity");

        for (int i = 0; i < n; ++i) append(tokens[i], i);
        llama_batch_ext_set_output_logits(batch.get(), n-1, true);
        auto start = ggml_time_us();
        // The dense decode shortcut changes the graph layout. Restore the
        // full prefill reservation once, not at every growing KV length.
        if (!first_request && n > int(cp.n_ubatch) &&
            !llama_graph_reserve(ctx.get(), cp.n_ubatch, 1, cp.n_ubatch))
            throw std::runtime_error("Prefill reservation failed");
        first_request = false;
        int64_t prefill = 0;
        int steps = 0;
        for (int i = 0; i < limit; ++i) {
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
                throw std::runtime_error("Decode failed");
            auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (!i) prefill = ggml_time_us();
            steps = i;
            if (llama_vocab_is_eog(vocab, token)) break;
            if (!benchmark) {
                char piece[1024];
                int len = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
                if (len < 0) throw std::runtime_error("Token too long");
                fwrite(piece, 1, len, stdout);
                fflush(stdout);
            }
            llama_batch_ext_clear(batch.get());
            llama_batch_ext_set_output_logits(batch.get(), append(token, n+i), true);
        }
        auto end = ggml_time_us();
        double ms = (prefill-start)/1e3;
        double rate = steps*1e6/std::max<int64_t>(1,end-prefill);
        if (benchmark) {
            if (!steps) throw std::runtime_error("No decode steps");
            if (name != "warmup") {
                printf("%s,%d,%d,%.2f,%d,%.2f\n", name.c_str(), n, limit, ms, steps, rate);
                fflush(stdout);
            }
        } else {
            puts("");
            fprintf(stderr, "prefill %d tokens %.1f ms, decode %d steps %.2f tok/s\n", n, ms, steps, rate);
        }
    }
}

int execute(const std::vector<Request>& requests, bool benchmark, int capacity) {
    llama_log_set([](ggml_log_level level, const char * msg, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) fputs(msg, stderr);
    }, nullptr);
    llama_backend_init();
    int status = 1;
    try {
        run(requests, benchmark, capacity);
        status = 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
    }
    llama_backend_free();
    return status;
}
