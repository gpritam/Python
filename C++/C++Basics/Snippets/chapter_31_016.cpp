#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <print>
#include <random>
#include <vector>

[[gnu::noipa]] void interp_scalar(int n, const float* table, const float* x, float* y)
{
    for (int i{ 0 }; i < n; ++i)
    {
        int k{ int(x[i]) };
        float f{ x[i] - float(k) };
        y[i] = table[k] + f * (table[k + 1] - table[k]);
    }
}

[[gnu::noipa]] void interp_avx2(int n, const float* table, const float* x, float* y)
{
    for (int i{ 0 }; i < n; i += 8)
    {
        __m256 vx{ _mm256_loadu_ps(x + i) };
        __m256i k{ _mm256_cvttps_epi32(vx) };              // k = floor(x) for x >= 0
        __m256 f{ _mm256_sub_ps(vx, _mm256_cvtepi32_ps(k)) };
        __m256 t0{ _mm256_i32gather_ps(table, k, 4) };     // table[k]
        __m256 t1{ _mm256_i32gather_ps(table + 1, k, 4) }; // table[k + 1]
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(f, _mm256_sub_ps(t1, t0), t0));
    }
}

int main()
{
    // a table of sin on [0, 2 pi] with 1024 intervals
    const int m{ 1024 };
    std::vector<float> table(m + 1);
    for (int k{ 0 }; k <= m; ++k)
        table[k] = std::sin(2.0 * M_PI * k / m);

    const int n{ 4096 }, reps{ 50'000 };
    std::vector<float> x(n), y1(n), y2(n);
    std::mt19937 gen{ 3 };
    std::uniform_real_distribution<float> dist{ 0.0f, float(m) - 0.001f };
    for (auto& v : x) v = dist(gen);

    auto time = [&](auto f, std::vector<float>& y) {
        double best{ 1e9 };
        for (int t{ 0 }; t < 5; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            for (int r{ 0 }; r < reps; ++r) f(n, table.data(), x.data(), y.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    double ts{ time(interp_scalar, y1) }, tv{ time(interp_avx2, y2) };
    float err{ 0.0f }, diff{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
    {
        err = std::max(err, std::abs(y2[i] - float(std::sin(2.0 * M_PI * x[i] / m))));
        diff = std::max(diff, std::abs(y2[i] - y1[i]));
    }
    std::println("scalar         : {:.3f} s", ts);
    std::println("AVX2 + gathers : {:.3f} s  ({:.1f}x faster)", tv, ts / tv);
    std::println("max error vs sin: {:.1e}, max difference scalar/AVX2: {:.1e}", err, diff);

    // masked gather: only lanes with idx >= 0 are loaded, the others keep 99
    __m256i idx{ _mm256_setr_epi32(0, 256, -1, 512, -1, 768, 1024, -1) };
    __m256i mask{ _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(-1)) };
    __m256 g{ _mm256_mask_i32gather_ps(_mm256_set1_ps(99.0f), table.data(), idx, _mm256_castsi256_ps(mask), 4) };
    float out[8];
    _mm256_storeu_ps(out, g);
    std::println("mask_i32gather (sin at 0, pi/2, -, pi, -, 3pi/2, 2pi, -): {::.3f}", out);
    return 0;
}
