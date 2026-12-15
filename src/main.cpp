#include "engine.h"
#include <charconv>
#include <cstdio>
#include <cstring>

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
    return execute({{"cli", argv[1], limit}}, false);
}
