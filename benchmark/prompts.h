#pragma once
#include "engine.h"

inline std::string records(int rows) {
    std::string text;
    for (int i = 0; i < rows; ++i)
        text += "Record " + std::to_string(i) + " contains a blue circle and a red square.\n";
    return text;
}

inline std::string counting(int rows = 26) {
    return records(rows) + "上の記録とは別に、1から1000までの整数を省略せず順番にカンマ区切りで書いてください。";
}

inline std::vector<Request> suite_round() {
    const auto count = counting();
    return {
        {"short", count, 640},
        {"japanese", records(23) + "上の記録とは別に、海の水がなぜ塩辛いかを小学生向けに日本語で説明してください。岩石、川、海底火山、蒸発、水の循環、塩分濃度、実験を各章に分け、各章500字以上で書いてください。", 1280},
        {"code", records(20) + "Write a complete Python merge sort tutorial using these records. Include recursive, iterative and parallel implementations with detailed comments, benchmarks and 30 separate unittest methods. Show all source code without omissions.", 2560},
        {"medium", counting(400), 1280},
        {"long", counting(1550), 1280},
    };
}
