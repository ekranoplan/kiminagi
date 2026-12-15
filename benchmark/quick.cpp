#include "engine.h"

int main() {
    const char * prompt = "1から100までの整数を順番にカンマ区切りで書いてください。";
    return execute({{"warmup", prompt, 8}, {"quick", prompt, 64}}, true);
}
