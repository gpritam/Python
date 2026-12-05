#include <array>
#include <cmath>
#include <immintrin.h>
#include <print>
#include <vector>

__attribute__((target("avx512f"))) void show(const char* name, const __m512& v)
{
    std::array<float, 16> a;
    _mm512_storeu_ps(a.data(), v);
    std::println("{:<28}: {}", name, a);
}

__attribute__((target("avx512f"))) void demo_avx512()
{
    const __m512 a{ _mm512_setr_ps(-3, 1, 4, -1, 5, -9, 2, 6, -5, 3, 5, -8, 9, 7, -9, 3) };
    const __m512 b{ _mm512_set1_ps(100.0f) };
    const __m512 zero{ _mm512_setzero_ps() };
    __mmask16 k{ _mm512_cmp_ps_mask(a, zero, _CMP_GT_OQ) }; // bit i = (a[i] > 0)
    show("a", a);
    std::println("{:<28}: {:#018b} ({} lanes)", "k = a > 0 (bit i = lane i)", unsigned(k), std::popcount(unsigned(k)));
    show("mask_add(a, k, a, b)", _mm512_mask_add_ps(a, k, a, b));  // merge: unselected lanes keep a
    show("maskz_add(k, a, b)", _mm512_maskz_add_ps(k, a, b));      // zero: unselected lanes are 0
    show("mask_blend(k, b, a)", _mm512_mask_blend_ps(k, b, a));    // k ? a : b
    __m512i rev{ _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0) };
    show("permutexvar(reverse, a)", _mm512_permutexvar_ps(rev, a));
    // ternarylogic: the constant is the truth table of f(A, B, C); 0x96 = A xor B xor C
    __m512i x{ _mm512_set1_epi32(0b1100) }, y{ _mm512_set1_epi32(0b1010) }, z{ _mm512_set1_epi32(0b0001) };
    std::println("{:<28}: {:#06b}", "ternarylogic(x, y, z, 0x96)", _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_ternarylogic_epi32(x, y, z, 0x96))));
    std::println("{:<28}: {}", "reduce_add(a)", _mm512_reduce_add_ps(a));
}

__attribute__((target("avx512f"))) void saxpy_avx512(int n, float a, const float* x, float* y)
{
    const __m512 va{ _mm512_set1_ps(a) };
    int i{ 0 };
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    if (i < n) // remainder: one masked step, no scalar loop
    {
        const __mmask16 m{ static_cast<__mmask16>((1u << (n - i)) - 1) };
        __m512 vx{ _mm512_maskz_loadu_ps(m, x + i) };
        __m512 vy{ _mm512_maskz_loadu_ps(m, y + i) };
        _mm512_mask_storeu_ps(y + i, m, _mm512_fmadd_ps(va, vx, vy));
    }
}

__attribute__((target("avx2,fma"))) void saxpy_avx2(int n, float a, const float* x, float* y)
{
    const __m256 va{ _mm256_set1_ps(a) };
    int i{ 0 };
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    if (i < n) // remainder: maskload/maskstore, mask lanes are int32 with the top bit set
    {
        const __m256i m{ _mm256_cmpgt_epi32(_mm256_set1_epi32(n - i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)) };
        __m256 vx{ _mm256_maskload_ps(x + i, m) };
        __m256 vy{ _mm256_maskload_ps(y + i, m) };
        _mm256_maskstore_ps(y + i, m, _mm256_fmadd_ps(va, vx, vy));
    }
}

int main()
{
    __builtin_cpu_init();
    const bool has512{ __builtin_cpu_supports("avx512f") != 0 };
    std::println("AVX-512F available: {}", has512);
    if (has512)
        demo_avx512();
    else
        std::println("demo_avx512 skipped (it would print the masked operations)");

    const int n{ 1000 };
    std::vector<float> x(n), y(n), ref(n);
    for (int i{ 0 }; i < n; ++i)
        x[i] = std::sin(0.1f * i), y[i] = ref[i] = std::cos(0.1f * i);
    for (int i{ 0 }; i < n; ++i)
        ref[i] = std::fma(3.0f, x[i], ref[i]);
    if (has512)
        saxpy_avx512(n, 3.0f, x.data(), y.data());
    else
        saxpy_avx2(n, 3.0f, x.data(), y.data());
    float diff{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
        diff = std::max(diff, std::abs(y[i] - ref[i]));
    std::println("saxpy with masked remainder ({} version), n = {}: max difference {}", has512 ? "AVX-512" : "AVX2", n, diff);
    return 0;
}
