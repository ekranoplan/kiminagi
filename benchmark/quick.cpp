#include "prompts.h"

int main() {
    const auto prompt = counting();
    return execute({{"warmup", prompt, 8}, {"quick", prompt, 640}}, true);
}
