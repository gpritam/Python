#include <climits>  // CHAR_BIT
#include <cstdint>  // std::int8_t, std::uint8_t
#include <iostream>
#include <limits>
#include <print>

int main()
{
    // sizeof(char) is always 1, on every compiler and OS
    std::println("sizeof(char): {}, sizeof(signed char): {}, sizeof(unsigned char): {}",
                 sizeof(char), sizeof(signed char), sizeof(unsigned char));
    std::println("Bits in a byte (CHAR_BIT): {}", CHAR_BIT);
    std::println();

    // Whether plain char is signed or unsigned depends on the compiler and OS.
    // signed char and unsigned char are the same everywhere
    std::println("char is signed: {}", std::numeric_limits<char>::is_signed);
    std::println("char range         : {} to {}", static_cast<int>(std::numeric_limits<char>::min()), static_cast<int>(std::numeric_limits<char>::max()));
    std::println("signed char range  : {} to {}", static_cast<int>(std::numeric_limits<signed char>::min()), static_cast<int>(std::numeric_limits<signed char>::max()));
    std::println("unsigned char range: {} to {}", static_cast<int>(std::numeric_limits<unsigned char>::min()), static_cast<int>(std::numeric_limits<unsigned char>::max()));
    std::println();

    // A char stores a small integer: the character's code ('A' is 65)
    char letter{'A'};
    std::println("letter as a character: {}", letter);
    std::println("letter as a number   : {}", static_cast<int>(letter));

    // So integer operations work on it
    char next_letter = letter + 1;   // 66, which is 'B'
    ++letter;                        // letter is now 'B'
    std::println("'A' + 1 = '{}', after ++letter: '{}'", next_letter, letter);
    std::println("'z' - 'a' = {}", 'z' - 'a');   // 25 letters apart
    std::println("'7' - '0' = {}", '7' - '0');   // turns the digit character '7' into the number 7
    char lower{'g'};
    char upper = lower - 'a' + 'A';              // 'g' -> 'G'
    std::println("uppercase of {}: {}", lower, upper);
    std::println("integer value of uppercase of {}: {}", lower, lower - 'a' + 'A');
    std::println();

    // std::int8_t and std::uint8_t are 1-byte integers, but they are usually
    // just other names for signed char and unsigned char.
    // std::cout prints them as characters, std::println prints them as numbers
    std::uint8_t level{65};
    std::cout << "std::cout << level             : " << level << std::endl;
    std::cout << "std::cout << static_cast<int>  : " << static_cast<int>(level) << std::endl;
    std::println("std::println(\"{{}}\", level)      : {}", level);

    static_assert(sizeof(char) == 1);
    static_assert(sizeof(std::int8_t) == 1);
    static_assert(sizeof(std::uint8_t) == 1);

    return 0;
}
