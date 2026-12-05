#include <cstdint>  // fixed-width integer types
#include <stdfloat> // fixed-width floating-point types (C++23 feature)
#include <print>
#include <limits>

int main()
{
    // Fixed-width signed integer types: exactly 32 and 64 bits on every compiler and OS
    std::int32_t small_integer{2'147'483'647};
    std::int64_t large_integer{9'223'372'036'854'775'807};

    // Fixed-width unsigned integer types: same sizes, but no negative values,
    // so they can hold positive values twice as large (u suffix: unsigned literal)
    std::uint32_t small_unsigned{4'294'967'295u};
    std::uint64_t large_unsigned{18'446'744'073'709'551'615u};

    // Fixed-width floating-point types: exactly 32 and 64 bits (C++23 feature)
    // There are no unsigned floating-point types: they are always signed
    std::float32_t small_float{3.141592653589793238f32};   // f32 suffix: std::float32_t literal
    std::float64_t large_float{3.141592653589793238f64};   // f64 suffix: std::float64_t literal

    std::println("sizeof(std::int32_t): {}, value: {}", sizeof(std::int32_t), small_integer);
    std::println("sizeof(std::int64_t): {}, value: {}", sizeof(std::int64_t), large_integer);
    std::println("sizeof(std::uint32_t): {}, value: {}", sizeof(std::uint32_t), small_unsigned);
    std::println("sizeof(std::uint64_t): {}, value: {}", sizeof(std::uint64_t), large_unsigned);
    std::println("sizeof(std::float32_t): {}, value: {:.20f}", sizeof(std::float32_t), small_float);
    std::println("sizeof(std::float64_t): {}, value: {:.20f}", sizeof(std::float64_t), large_float);
    std::println();

    // The smallest and largest values each integer type can hold
    std::println("std::int32_t range: {} to {}", std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max());
    std::println("std::int64_t range: {} to {}", std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max());
    std::println("std::uint32_t range: {} to {}", std::numeric_limits<std::uint32_t>::min(), std::numeric_limits<std::uint32_t>::max());
    std::println("std::uint64_t range: {} to {}", std::numeric_limits<std::uint64_t>::min(), std::numeric_limits<std::uint64_t>::max());
    std::println();

    // An unsigned value can't go below 0: it wraps around to the largest value
    std::uint32_t counter{0};
    counter = counter - 1;
    std::println("std::uint32_t 0 - 1 = {}", counter);
    std::println();

    // Limits of floating-point types. Careful: for floating-point types, min() is
    // the smallest POSITIVE value, not the most negative one. Use lowest() for that
    std::println("std::float32_t lowest() : {}", std::numeric_limits<std::float32_t>::lowest());
    std::println("std::float32_t max()    : {}", std::numeric_limits<std::float32_t>::max());
    std::println("std::float32_t min()    : {}", std::numeric_limits<std::float32_t>::min());
    std::println("std::float32_t epsilon(): {}", std::numeric_limits<std::float32_t>::epsilon());
    std::println("std::float32_t digits10 : {}", std::numeric_limits<std::float32_t>::digits10);
    std::println();
    std::println("std::float64_t lowest() : {}", std::numeric_limits<std::float64_t>::lowest());
    std::println("std::float64_t max()    : {}", std::numeric_limits<std::float64_t>::max());
    std::println("std::float64_t min()    : {}", std::numeric_limits<std::float64_t>::min());
    std::println("std::float64_t epsilon(): {}", std::numeric_limits<std::float64_t>::epsilon());
    std::println("std::float64_t digits10 : {}", std::numeric_limits<std::float64_t>::digits10);

    // static_assert checks a condition while compiling. If a type doesn't have
    // the expected size, the program doesn't compile, so the mistake can't 
    // go unnoticed
    static_assert(sizeof(std::int32_t) == 4);
    static_assert(sizeof(std::int64_t) == 8);
    static_assert(sizeof(std::uint32_t) == 4);
    static_assert(sizeof(std::uint64_t) == 8);
    static_assert(sizeof(std::float32_t) == 4);
    static_assert(sizeof(std::float64_t) == 8);

    return 0;
}
