#include <array>
#include <immintrin.h>
#include <print>

void show(const char* name, __m256 v)
{
    std::array<float, 8> a;
    _mm256_storeu_ps(a.data(), v);
    std::println("{:<34}: {}", name, a);
}

void show(const char* name, __m128 v)
{
    std::array<float, 4> a;
    _mm_storeu_ps(a.data(), v);
    std::println("{:<34}: {}", name, a);
}

float hsum256(__m256 v)
{
    __m128 s{ _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)) }; // 8 -> 4
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));                                          // 4 -> 2
    s = _mm_add_ss(s, _mm_movehdup_ps(s));                                           // 2 -> 1
    return _mm_cvtss_f32(s);
}

int main()
{
    const __m256 a{ _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7) };
    const __m256 b{ _mm256_setr_ps(10, 11, 12, 13, 14, 15, 16, 17) };
    show("a", a);
    show("b", b);
    std::println("--- inside each 128-bit half ---");
    show("unpacklo(a, b)", _mm256_unpacklo_ps(a, b));
    show("unpackhi(a, b)", _mm256_unpackhi_ps(a, b));
    show("shuffle(a, b, _MM_SHUFFLE(2,0,3,1))", _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 3, 1)));
    show("permute(a, _MM_SHUFFLE(0,1,2,3))", _mm256_permute_ps(a, _MM_SHUFFLE(0, 1, 2, 3)));
    show("moveldup(a)", _mm256_moveldup_ps(a));
    show("blend(a, b, 0b11110000)", _mm256_blend_ps(a, b, 0b11110000));
    std::println("--- across the halves ---");
    show("permute2f128(a, b, 0x21)", _mm256_permute2f128_ps(a, b, 0x21));
    show("permute2f128(a, a, 0x01): swap", _mm256_permute2f128_ps(a, a, 0x01));
    show("permutevar8x32(a, 7..0): reverse", _mm256_permutevar8x32_ps(a, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)));
    show("permutevar8x32(a, 5,5,...)", _mm256_permutevar8x32_ps(a, _mm256_set1_epi32(5)));
    show("extractf128(a, 1)", _mm256_extractf128_ps(a, 1));
    show("castps256_ps128(a)", _mm256_castps256_ps128(a));
    show("insertf128(a, set1(-1), 0)", _mm256_insertf128_ps(a, _mm_set1_ps(-1.0f), 0));

    std::println("--- applications ---");
    std::println("hsum256(a) = {}", hsum256(a));
    __m128 r0{ _mm_setr_ps(1, 2, 3, 4) }, r1{ _mm_setr_ps(5, 6, 7, 8) };
    __m128 r2{ _mm_setr_ps(9, 10, 11, 12) }, r3{ _mm_setr_ps(13, 14, 15, 16) };
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3); // 8 shuffles, no memory traffic
    show("transposed row 0", r0);
    show("transposed row 1", r1);
    show("transposed row 2", r2);
    show("transposed row 3", r3);
    return 0;
}
