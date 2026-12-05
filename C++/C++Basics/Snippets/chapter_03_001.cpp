#include <iostream>
#include <string>
#include <print> // C++23 feature (available after gcc-14)

int main()
{
    std::cout << "Hello World!" << std::endl;
    std::print("Hello world!\n"); // C++23 feature
    std::println("Hello world!"); // C++23 feature

    std::string name{ "Pritam" };
    int age{ 40 };

    std::cout << name << " is " << age << " years old." << std::endl;
    std::print("{} is {} years old.\n", name, age); // C++23 feature
    std::println("{} is {} years old.", name, age); // C++23 feature

    return 0;
}
