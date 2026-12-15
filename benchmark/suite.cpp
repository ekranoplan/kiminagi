#include "prompts.h"

int main() {
    const auto round = suite_round();
    std::vector<Request> cases{{"warmup", counting(), 8}};
    for (int repeat = 0; repeat < 3; ++repeat)
        cases.insert(cases.end(), round.begin(), round.end());
    return execute(cases, true, 28672);
}
