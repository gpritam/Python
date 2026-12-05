#include <iostream>
#include <string>
#include <print> // C++23 feature (available after gcc-14)

int main()
{
    std::string word;
    std::string rest;
    std::string line;

    // std::cin >> stops at the first whitespace (space, tab or newline)
    std::cin >> word;

    // std::getline reads up to the newline, so it picks up what std::cin left behind
    std::getline(std::cin, rest);

    // std::getline reads a whole line, spaces included
    std::getline(std::cin, line);

    std::println("std::cin >> word           : [{}]", word);
    std::println("std::getline (leftover)    : [{}]", rest);
    std::println("std::getline (next line)   : [{}]", line);

    return 0;
}
