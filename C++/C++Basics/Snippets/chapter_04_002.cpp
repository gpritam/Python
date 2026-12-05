#include <iostream>
#include <print>

int main()
{
    std::println("sizeof(int): {}, sizeof(long): {}, sizeof(long long): {}", sizeof(int), sizeof(long), sizeof(long long));
    std::println("sizeof(float): {}, sizeof(double): {}, sizeof(long double): {}", sizeof(float), sizeof(double), sizeof(long double));
    std::println("sizeof(char): {}", sizeof(char));
    std::println("sizeof(bool): {}", sizeof(bool));
    std::println();

    // Integer types (' is a digit separator, it only makes the number easier to read)
    int population{1'400'000'000};
    long distance_to_sun{149'600'000'000L};             // L suffix: long literal
    long long light_year{9'460'730'472'580'800LL};      // LL suffix: long long literal

    // Groups don't have to be the same size. The compiler ignores ' wherever it is placed,
    // so the Indian lakh/crore grouping (140 crore) gives the same value as 1'400'000'000
    int population_indian_style{1'40'00'00'000};

    std::println("int: {}", population);
    std::println("long: {}", distance_to_sun);
    std::println("long long: {}", light_year);
    std::println("int (Indian grouping): {}", population_indian_style);
    std::println();

    // Floating-point types
    float pi_float{3.141592653589793238f};              // f suffix: float literal
    double pi_double{3.141592653589793238};             // no suffix: double literal
    double pi_with_f_suffix{3.141592653589793238f};     // f suffix but stored in a double
    long double pi_long_double{3.141592653589793238L};  // L suffix: long double literal
                                                        // (a small l also works and gives the same value,
                                                        // but it looks like the digit 1, so prefer L)
    long double pi_no_suffix{3.141592653589793238};     // no suffix: only double precision

    // ' also works in floating-point literals, before and after the decimal point,
    // but not right next to the . or the e
    double avogadro{6.022'140'76e23};
    double big_decimal{1'234'567.891'011};

    std::println("float       : {:.20f}", pi_float);
    std::println("double      : {:.20f}", pi_double);
    std::println("long double : {:.20f}", pi_long_double);
    std::println("double with f suffix: {:.20f}", pi_with_f_suffix);
    std::println("long double without L suffix: {:.20f}", pi_no_suffix);
    std::println("double (Avogadro's number): {}", avogadro);
    std::println("double: {}", big_decimal);
    std::println();

    // Character and boolean types
    char grade{'A'};
    bool is_passed{true};

    std::println("char: {}", grade);
    std::println("bool: {}", is_passed);

    return 0;
}
