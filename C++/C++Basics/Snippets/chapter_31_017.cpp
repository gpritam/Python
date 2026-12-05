#include <chrono>
#include <immintrin.h>
#include <print>
#include <vector>

constexpr int W{ 1024 }, H{ 768 }, max_iter{ 256 };
constexpr float x0{ -2.0f }, x1{ 1.0f }, y0{ -1.2f }, y1{ 1.2f };

[[gnu::noipa]] void mandel_scalar(int* count)
{
    for (int j{ 0 }; j < H; ++j)
        for (int i{ 0 }; i < W; ++i)
        {
            const float cr{ x0 + (x1 - x0) * i / W }, ci{ y0 + (y1 - y0) * j / H };
            float zr{ 0.0f }, zi{ 0.0f };
            int k{ 0 };
            for (; k < max_iter; ++k)
            {
                float zr2{ zr * zr }, zi2{ zi * zi };
                if (zr2 + zi2 >= 4.0f) break;
                zi = 2.0f * zr * zi + ci;
                zr = zr2 - zi2 + cr;
            }
            count[j * W + i] = k;
        }
}

[[gnu::noipa]] void mandel_avx2(int* count)
{
    const __m256 four{ _mm256_set1_ps(4.0f) }, two{ _mm256_set1_ps(2.0f) };
    const __m256 lane{ _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7) };
    for (int j{ 0 }; j < H; ++j)
    {
        const __m256 ci{ _mm256_set1_ps(y0 + (y1 - y0) * j / H) };
        for (int i{ 0 }; i < W; i += 8)
        {
            // cr = x0 + (x1 - x0) * (i + lane) / W, in the same order as the scalar code
            __m256 cr{ _mm256_add_ps(_mm256_set1_ps(x0),
                         _mm256_div_ps(_mm256_mul_ps(_mm256_set1_ps(x1 - x0), _mm256_add_ps(_mm256_set1_ps(float(i)), lane)),
                                       _mm256_set1_ps(float(W)))) };
            __m256 zr{ _mm256_setzero_ps() }, zi{ _mm256_setzero_ps() };
            __m256i k{ _mm256_setzero_si256() };
            for (int it{ 0 }; it < max_iter; ++it)
            {
                __m256 zr2{ _mm256_mul_ps(zr, zr) }, zi2{ _mm256_mul_ps(zi, zi) };
                __m256 inside{ _mm256_cmp_ps(_mm256_add_ps(zr2, zi2), four, _CMP_LT_OQ) };
                if (_mm256_movemask_ps(inside) == 0)
                    break;                                               // all 8 pixels escaped
                k = _mm256_sub_epi32(k, _mm256_castps_si256(inside));    // +1 where inside
                zi = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, zr), zi), ci);
                zr = _mm256_add_ps(_mm256_sub_ps(zr2, zi2), cr);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(count + j * W + i), k);
        }
    }
}

int main()
{
    std::vector<int> a(W * H), b(W * H);
    auto time = [](auto f, int* p) {
        double best{ 1e9 };
        for (int t{ 0 }; t < 3; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            f(p);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    double ts{ time(mandel_scalar, a.data()) }, tv{ time(mandel_avx2, b.data()) };
    long total{ 0 }, mismatches{ 0 };
    for (int p{ 0 }; p < W * H; ++p)
        total += a[p], mismatches += a[p] != b[p];
    std::println("{} x {} pixels, {} iterations in total", W, H, total);
    std::println("scalar : {:.3f} s", ts);
    std::println("AVX2   : {:.3f} s  ({:.1f}x faster), pixels that differ: {}", tv, ts / tv, mismatches);
    return 0;
}
