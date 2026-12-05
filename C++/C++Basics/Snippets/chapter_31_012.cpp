#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <print>
#include <random>
#include <vector>

void show(const char* name, __m256 v)
{
    std::array<float, 8> a;
    _mm256_storeu_ps(a.data(), v);
    std::println("{:<26}: {::.3g}", name, a);
}

[[gnu::noipa]] void f_scalar(int n, const float* x, float* y)
{
    for (int i{ 0 }; i < n; ++i)
        if (x[i] > 0.0f)
            y[i] = std::sqrt(x[i]);
        else
            y[i] = -x[i];
}

[[gnu::noipa]] void f_avx(int n, const float* x, float* y)
{
    const __m256 zero{ _mm256_setzero_ps() }, sign{ _mm256_set1_ps(-0.0f) };
    for (int i{ 0 }; i < n; i += 8)
    {
        __m256 v{ _mm256_loadu_ps(x + i) };
        __m256 m{ _mm256_cmp_ps(v, zero, _CMP_GT_OQ) };
        __m256 r_then{ _mm256_sqrt_ps(_mm256_max_ps(v, zero)) }; // max: no sqrt of negatives
        __m256 r_else{ _mm256_xor_ps(v, sign) };
        _mm256_storeu_ps(y + i, _mm256_blendv_ps(r_else, r_then, m));
    }
}

int main()
{
    __m256 x{ _mm256_setr_ps(-2.0f, 4.0f, 0.0f, 9.0f, -1.5f, NAN, 16.0f, -7.0f) };
    __m256 zero{ _mm256_setzero_ps() };
    __m256 m{ _mm256_cmp_ps(x, zero, _CMP_GT_OQ) };
    show("x", x);
    show("m = x > 0 (bits as float)", m); // all bits set reads as NaN
    show("and(m, x)", _mm256_and_ps(m, x));
    show("andnot(m, x)", _mm256_andnot_ps(m, x));
    show("blendv(-x, sqrt(x), m)", _mm256_blendv_ps(_mm256_xor_ps(x, _mm256_set1_ps(-0.0f)), _mm256_sqrt_ps(x), m));
    show("blend(x, 0, 0b10101010)", _mm256_blend_ps(x, zero, 0b10101010));
    show("ReLU = max(x, 0)", _mm256_max_ps(x, zero));
    int bits{ _mm256_movemask_ps(m) };
    std::println("movemask(m) = {:#010b} -> {} lanes are > 0 (bit i = lane i)", bits, std::popcount(unsigned(bits)));
    int nan_bits{ _mm256_movemask_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q)) };
    std::println("NaN lanes   = {:#010b}", nan_bits);

    // timing with unpredictable signs
    const int n{ 4096 }, reps{ 20'000 };
    std::vector<float> in(n), out(n);
    std::mt19937 gen{ 1 };
    std::uniform_real_distribution<float> dist{ -1.0f, 1.0f };
    for (auto& v : in) v = dist(gen);
    auto time = [&](auto f) {
        double best{ 1e9 };
        for (int t{ 0 }; t < 5; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            for (int r{ 0 }; r < reps; ++r) f(n, in.data(), out.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    double ts{ time(f_scalar) }, tv{ time(f_avx) };
    std::println("branchy scalar : {:.3f} s", ts);
    std::println("branchless AVX : {:.3f} s  ({:.1f}x faster)", tv, ts / tv);
    return 0;
}
