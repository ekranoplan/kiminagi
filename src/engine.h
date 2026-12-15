#pragma once
#include <string>
#include <vector>

constexpr int context = 4096;
struct Request {
    std::string name;
    std::string text;
    int limit;
};
int execute(const std::vector<Request>& requests, bool benchmark, int capacity = context);
