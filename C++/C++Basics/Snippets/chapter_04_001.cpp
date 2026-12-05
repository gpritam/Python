#include <iostream>
#include <print>

int main()
{
    int decimal{15};
    int octal{017};
    int hexadecimal{0xF};
    int binary{0b1111};

    std::cout << "Value mentioned in decimal: " << decimal << std::endl;
    std::cout << "Value mentioned in octal: " << octal << std::endl;
    std::cout << "Value mentioned in hexadecimal: " << hexadecimal << std::endl;
    std::cout << "Value mentioned in binary: " << binary << std::endl;
    std::cout << std::endl;

    std::println("Value mentioned in decimal: {}", decimal);
    std::println("Value mentioned in octal: {}", octal);
    std::println("Value mentioned in hexadecimal: {}", hexadecimal);
    std::println("Value mentioned in binary: {}", binary);
    std::println();

    std::cout << "Value in decimal: " << std::dec << decimal << std::endl;
    std::cout << "Value in octal: " << std::oct << decimal << std::endl;
    std::cout << "Value in hexadecimal: " << std::hex << decimal << std::endl;
    // printing binary with std::cout is not supported without extra work
    std::cout << std::dec << std::endl;
    
    std::println("Value in decimal: {}", decimal);
    std::println("Value in octal: {:#o}", decimal);
    std::println("Value in hexadecimal: {:#x}", decimal);
    std::println("Value in binary: {:#b}", decimal);
    std::println();

    return 0;
}
