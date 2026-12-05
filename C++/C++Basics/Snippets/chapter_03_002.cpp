#include <iostream>
#include <print> // C++23 feature (available after gcc-14)

int add_numbers(int first, int second)
{
    int sum{first + second};
    return sum;
}

int main()
{
    int first{10};
    int second{55};

    std::cout << "Sum: " << add_numbers(first,second) << std::endl;
    std::println("Sum: {}", add_numbers(first,second));

    return 0;
}
