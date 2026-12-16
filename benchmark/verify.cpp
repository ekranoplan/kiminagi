// Test-only link wrappers. Neither timing executable uses these hooks.
#include "llama.h"
#include "prompts.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

int verify_matvec();

static FILE * output;
static bool logits;
static size_t samples;

extern "C" llama_context * __real_llama_init_from_model(llama_model *, llama_context_params);
extern "C" llama_context * __wrap_llama_init_from_model(llama_model * model, llama_context_params cp) {
    if (logits) {
        // Backend sampling returns a token without copying the full logits.
        cp.samplers = nullptr;
        cp.n_samplers = 0;
    }
    return __real_llama_init_from_model(model, cp);
}

extern "C" llama_token __real_llama_sampler_sample(llama_sampler *, llama_context *, int32_t);
extern "C" llama_token __wrap_llama_sampler_sample(llama_sampler * sampler, llama_context * ctx, int32_t idx) {
    auto id = __real_llama_sampler_sample(sampler, ctx, idx);
    const auto vocab = llama_model_get_vocab(llama_get_model(ctx));
    if (logits) {
        const size_t n = llama_vocab_n_tokens(vocab);
        const float * row = llama_get_logits_ith(ctx, idx);
        if (!row || !std::all_of(row, row+n, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Missing or non-finite logits at sample " + std::to_string(samples));
        if (fwrite(row, sizeof(float), n, output) != n)
            throw std::runtime_error("Could not write logits");
    } else if (fwrite(&id, sizeof(id), 1, output) != 1) {
        throw std::runtime_error("Could not write token");
    }
    ++samples;
    return id;
}

static std::vector<Request> standard_cases() {
    auto cases = suite_round();
    cases.insert(cases.begin(), Request{"warmup", counting(), 8});
    cases.push_back({"early", "日本の首都を一語で答えてください。", 64});
    // Exercise the convolution and GDN dispatch boundaries on the
    // pinned tokenizer. Keep these additional cases out of timing runs.
    if (logits) {
        const auto capital = cases.back().text;
        for (int n : {33, 63, 64, 65}) {
            std::string prefix;
            for (int i = 32; i < n; ++i) prefix += " x";
            cases.push_back({"recurrent", prefix + capital, 8});
        }
    }
    // Each additional " x" contributes one token with the pinned tokenizer.
    for (int n : {511, 512, 513, 2047, 2048, 2049}) {
        if (!logits && n > 513) continue;
        std::string prefix;
        for (int i = 403; i < n; ++i) prefix += " x";
        cases.push_back({"boundary", prefix + counting(), 48});
    }
    if (logits) {
        for (auto & c : cases) c.limit = std::min(8, c.limit);
    }
    return cases;
}

static std::vector<Request> extended_cases() {
    std::vector<Request> cases;
    // Vary the prefix deterministically while keeping one token per letter.
    // The longest prompt leaves eight slots in the suite context.
    for (int n : {34, 47, 55, 60, 62, 66, 71, 72, 73, 127, 128, 129, 255, 256, 257,
                  504, 505, 510, 514, 1023, 1024, 1025, 1537, 2046, 2050, 3073,
                  4095, 4096, 4097, 4100, 4225, 8193, 16385, 28664}) {
        std::string prefix;
        uint32_t r = n;
        for (int i = 32; i < n; ++i) {
            r = r*1664525u + 1013904223u;
            prefix += ' ';
            prefix += char('a' + r%26);
        }
        cases.push_back({"extra", prefix + "日本の首都を一語で答えてください。", 8});
    }
    cases.push_back({"unicode", "😀 café、漢字とひらがなの違いを教えてください。", 32});
    cases.push_back({"code", "Write a C++ class to model a GPS track with named locations.", 32});
    cases.push_back({"blank", "", 16});
    return cases;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    if (!strcmp(argv[1], "matvec")) return verify_matvec();
    const bool extended = !strcmp(argv[1], "extended");
    logits = extended || !strcmp(argv[1], "logits");
    if (!logits && strcmp(argv[1], "tokens")) return 2;
    // Preserve stdout for the comparison data, redirect timing CSV to stderr.
    output = fdopen(dup(STDOUT_FILENO), "wb");
    if (!output || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    const int result = execute(extended ? extended_cases() : standard_cases(), true, 28672);
    fprintf(stderr, "%zu samples\n", samples);
    return result || !samples || fflush(output) || ferror(output);
}
