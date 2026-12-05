#include <iostream>
#include <string>
#include <print> // C++23 feature (available after gcc-14)

int main()
{
    std::string name;
    int age{};

    std::println("Enter your name and age:");

    std::cin >> name;
    std::cin >> age;

    std::println("{} is {} years old.", name, age);

    return 0;
}
