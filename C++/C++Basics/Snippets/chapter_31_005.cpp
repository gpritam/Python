#include <array>
#include <immintrin.h>
#include <print>

void show(const char* name, __m128 v)
{
    std::array<float, 4> a;
    _mm_storeu_ps(a.data(), v);
    std::println("{:<22}: {}", name, a); // printed in lane order 0, 1, 2, 3
}

int main()
{
    __m128 a{ _mm_set_ps(4.0f, 3.0f, 2.0f, 1.0f) };  // lanes 3..0
    __m128 b{ _mm_setr_ps(10.0f, 20.0f, 30.0f, 40.0f) }; // lanes 0..3
    __m128 c{ _mm_set1_ps(0.5f) };

    show("a = set(4, 3, 2, 1)", a);
    show("b = setr(10, ..., 40)", b);
    show("c = set1(0.5)", c);
    show("a + b", _mm_add_ps(a, b));
    show("a * c", _mm_mul_ps(a, c));
    show("sqrt(b)", _mm_sqrt_ps(b));
    show("max(a, set1(2.5))", _mm_max_ps(a, _mm_set1_ps(2.5f)));

    float data[6]{ 1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f };
    __m128 d{ _mm_loadu_ps(data + 2) }; // data[2..5]
    show("loadu(data + 2)", d);
    _mm_storeu_ps(data, _mm_sqrt_ps(d)); // overwrite data[0..3]
    std::println("{:<22}: {}", "data after storeu", data);

    std::println("sizeof(__m128) = {} bytes, alignof = {}", sizeof(__m128), alignof(__m128));
    return 0;
}
