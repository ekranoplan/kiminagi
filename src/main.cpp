#include "llama.h"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

constexpr char model_path[] = "/model/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
constexpr int context = 4096;

int run(const char * text, int limit) {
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
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, mp), llama_model_free);
    if (!model) throw std::runtime_error("Model load failed");
    auto vocab = llama_model_get_vocab(model.get());
    std::string prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n";
    prompt += text;
    prompt += "<|im_end|>\n<|im_start|>assistant\n<think></think>";
    std::vector<llama_token> tokens(context);
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), context, true, true);
    if (n <= 0 || n + limit > context) throw std::runtime_error("Prompt and generation exceed 4096 tokens");

    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    llama_sampler_seq_config config{0, sampler.get()};
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = context;
    cp.n_ubatch = 256;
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
    for (int i = 0; i < n; ++i) append(tokens[i], i);
    llama_batch_ext_set_output_logits(batch.get(), n-1, true);
    auto start = ggml_time_us();
    int64_t prefill = 0;
    int steps = 0;
    for (int i = 0; i < limit; ++i) {
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            throw std::runtime_error("Decode failed");
        auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (!i) prefill = ggml_time_us();
        steps = i;
        if (llama_vocab_is_eog(vocab, token)) break;
        char piece[1024];
        int len = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
        if (len < 0) throw std::runtime_error("Token too long");
        fwrite(piece, 1, len, stdout);
        fflush(stdout);
        llama_batch_ext_clear(batch.get());
        llama_batch_ext_set_output_logits(batch.get(), append(token, n+i), true);
    }
    auto end = ggml_time_us();
    puts("");
    fprintf(stderr, "prefill %d tokens %.1f ms, decode %d steps %.2f tok/s\n",
            n, (prefill-start)/1e3, steps, steps*1e6/std::max<int64_t>(1,end-prefill));
    return 0;
}

int main(int argc, char ** argv) {
    int limit = 128;
    if (argc == 3) {
        auto end = argv[2] + strlen(argv[2]);
        auto result = std::from_chars(argv[2], end, limit);
        if (result.ec != std::errc{} || result.ptr != end) limit = 0;
    }
    if (argc < 2 || argc > 3 || limit < 1 || limit >= context) {
        fprintf(stderr, "Usage: kiminagi PROMPT [MAX_TOKENS]\n");
        return 2;
    }
    llama_backend_init();
    int status = 1;
    try { status = run(argv[1], limit); }
    catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); }
    llama_backend_free();
    return status;
}
