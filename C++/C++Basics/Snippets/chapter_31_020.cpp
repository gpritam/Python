#include <chrono>
#include <immintrin.h>
#include <print>
#include <vector>

[[gnu::noipa]] float dot_scalar(int n, const float* x, const float* y)
{
    float s{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
        s += x[i] * y[i];
    return s;
}

float hsum256(__m256 v)
{
    __m128 s{ _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)) };
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

[[gnu::noipa]] float dot_avx_1(int n, const float* x, const float* y)
{
    __m256 acc{ _mm256_setzero_ps() };
    for (int i{ 0 }; i < n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), acc);
    return hsum256(acc);
}

[[gnu::noipa]] float dot_avx_4(int n, const float* x, const float* y)
{
    __m256 a0{ _mm256_setzero_ps() }, a1{ a0 }, a2{ a0 }, a3{ a0 };
    for (int i{ 0 }; i < n; i += 32) // n must be a multiple of 32 here
    {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), a3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

int main()
{
    std::println("{:>9}  {:>22}  {:>22}  {:>22}", "n", "scalar", "AVX2, 1 accumulator", "AVX2, 4 accumulators");
    for (int n : { 2048, 32768, 8388608 })
    {
        std::vector<float> x(n, 1.0f), y(n, 0.5f);
        const long reps{ 2'000'000'000L / n };
        std::print("{:>9}", n);
        for (auto f : { dot_scalar, dot_avx_1, dot_avx_4 })
        {
            double best{ 1e9 };
            float s{};
            for (int t{ 0 }; t < 3; ++t)
            {
                auto t0{ std::chrono::steady_clock::now() };
                for (long r{ 0 }; r < reps; ++r) s += f(n, x.data(), y.data());
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            const double flop{ 2.0 * n * reps }, bytes{ 8.0 * n * reps };
            std::print("  {:5.1f} GFLOP/s {:5.1f} GB/s", flop / best / 1e9, bytes / best / 1e9);
            if (s < 0) std::print("!"); // use s, so the calls cannot be removed
        }
        std::println("");
    }
    return 0;
}
