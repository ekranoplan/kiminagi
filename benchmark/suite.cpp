#include "prompts.h"

int main() {
    const auto count = counting();
    const std::vector<Request> round = {
        {"short", count, 640},
        {"japanese", records(23) + "上の記録とは別に、海の水がなぜ塩辛いかを小学生向けに日本語で説明してください。岩石、川、海底火山、蒸発、水の循環、塩分濃度、実験を各章に分け、各章500字以上で書いてください。", 1280},
        {"code", records(20) + "Write a complete Python merge sort tutorial using these records. Include recursive, iterative and parallel implementations with detailed comments, benchmarks and 30 separate unittest methods. Show all source code without omissions.", 2560},
        {"medium", counting(400), 1280},
        {"long", counting(1550), 1280},
    };
    std::vector<Request> cases{{"warmup", count, 8}};
    for (int repeat = 0; repeat < 3; ++repeat)
        cases.insert(cases.end(), round.begin(), round.end());
    return execute(cases, true, 28672);
}
