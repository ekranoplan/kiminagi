#include "engine.h"

int main() {
    const std::string count = "1から100までの整数を順番にカンマ区切りで書いてください。";
    std::string records;
    for (int i = 0; i < 160; ++i)
        records += "Record " + std::to_string(i) + " contains a blue circle and a red square.\n";

    std::vector<Request> cases{{"warmup", count, 8}};
    for (int repeat = 0; repeat < 3; ++repeat) {
        cases.push_back({"short", count, 64});
        cases.push_back({"japanese", "日本語で、海の水がなぜ塩辛いかを小学生向けに詳しく説明してください。", 128});
        cases.push_back({"code", "Write a Python merge sort implementation with comments and unit tests.", 256});
        cases.push_back({"medium", records.substr(0, records.find("Record 40 ")) + count, 128});
        cases.push_back({"long", records + count, 128});
    }
    return execute(cases, true);
}
