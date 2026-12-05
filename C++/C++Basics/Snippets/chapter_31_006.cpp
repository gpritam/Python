#include <array>
#include <cstdint>
#include <immintrin.h>
#include <print>

int main()
{
    // 2 doubles
    __m128d x{ _mm_setr_pd(1.5, 2.5) };
    std::array<double, 2> xd;
    _mm_storeu_pd(xd.data(), _mm_mul_pd(x, x));
    std::println("x * x (double)  : {}", xd);

    // 4 x 32-bit integers
    __m128i a{ _mm_setr_epi32(1, 2, 3, 2'000'000'000) };
    __m128i b{ _mm_setr_epi32(10, 20, 30, 2'000'000'000) };
    std::array<std::int32_t, 4> r;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(r.data()), _mm_add_epi32(a, b));
    std::println("a + b (int32)   : {}  <- the last one wrapped around", r);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(r.data()), _mm_mullo_epi32(a, a));
    std::println("a * a (int32)   : {}", r);

    // 16 x unsigned 8-bit "pixels"
    std::array<std::uint8_t, 16> pixels{ 0, 10, 50, 100, 150, 200, 210, 220, 230, 240, 245, 250, 252, 254, 255, 128 };
    __m128i p{ _mm_loadu_si128(reinterpret_cast<const __m128i*>(pixels.data())) };
    __m128i plus{ _mm_set1_epi8(40) };
    std::array<std::uint8_t, 16> wrap, sat;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(wrap.data()), _mm_add_epi8(p, plus));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(sat.data()), _mm_adds_epu8(p, plus));
    std::println("pixels          : {}", pixels);
    std::println("+40, wrapping   : {}", wrap);
    std::println("+40, saturating : {}", sat);
    return 0;
}
