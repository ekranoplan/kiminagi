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
