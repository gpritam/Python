#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <print>
#include <random>
#include <vector>

[[gnu::noipa]] int filter_scalar(int n, const float* x, float* out)
{
    int k{ 0 };
    for (int i{ 0 }; i < n; ++i)
        if (x[i] > 0.0f)
            out[k++] = x[i];
    return k;
}

// table[m] = indices of the set bits of m, moved to the front
std::array<std::array<std::int32_t, 8>, 256> make_table()
{
    std::array<std::array<std::int32_t, 8>, 256> t{};
    for (int m{ 0 }; m < 256; ++m)
    {
        int k{ 0 };
        for (int lane{ 0 }; lane < 8; ++lane)
            if (m & (1 << lane))
                t[m][k++] = lane;
    }
    return t;
}
const auto table{ make_table() };

__attribute__((target("avx2"))) int filter_avx2(int n, const float* x, float* out)
{
    const __m256 zero{ _mm256_setzero_ps() };
    int k{ 0 };
    for (int i{ 0 }; i < n; i += 8) // n is a multiple of 8 here
    {
        __m256 v{ _mm256_loadu_ps(x + i) };
        int m{ _mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_GT_OQ)) };
        __m256i idx{ _mm256_loadu_si256(reinterpret_cast<const __m256i*>(table[m].data())) };
        _mm256_storeu_ps(out + k, _mm256_permutevar8x32_ps(v, idx)); // writes 8, keeps popcount(m)
        k += std::popcount(unsigned(m));
    }
    return k;
}

__attribute__((target("avx512f"))) int filter_avx512(int n, const float* x, float* out)
{
    const __m512 zero{ _mm512_setzero_ps() };
    int k{ 0 };
    for (int i{ 0 }; i < n; i += 16) // n is a multiple of 16 here
    {
        __m512 v{ _mm512_loadu_ps(x + i) };
        __mmask16 m{ _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ) };
        _mm512_mask_compressstoreu_ps(out + k, m, v); // writes exactly popcount(m) floats
        k += std::popcount(unsigned(m));
    }
    return k;
}

int main()
{
    __builtin_cpu_init();
    const int n{ 1 << 20 };
    std::vector<float> x(n), out1(n + 8), out2(n + 8);
    std::mt19937 gen{ 5 };
    std::uniform_real_distribution<float> dist{ -1.0f, 1.0f };
    for (auto& v : x) v = dist(gen);

    auto time = [&](auto f, std::vector<float>& out) {
        double best{ 1e9 };
        int k{};
        for (int t{ 0 }; t < 5; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            for (int r{ 0 }; r < 20; ++r) k = f(n, x.data(), out.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return std::pair{ best, k };
    };
    auto [ts, ks]{ time(filter_scalar, out1) };
    std::println("scalar        : kept {} of {}, {:.3f} s", ks, n, ts);
    auto [tv, kv]{ time(filter_avx2, out2) };
    bool same{ ks == kv && std::equal(out1.begin(), out1.begin() + ks, out2.begin()) };
    std::println("AVX2 + table  : kept {} of {}, {:.3f} s  ({:.1f}x faster), same result: {}", kv, n, tv, ts / tv, same);
    if (__builtin_cpu_supports("avx512f"))
    {
        auto [t5, k5]{ time(filter_avx512, out2) };
        std::println("AVX-512       : kept {} of {}, {:.3f} s  ({:.1f}x faster)", k5, n, t5, ts / t5);
    }
    else
        std::println("AVX-512       : not available on this CPU");
    return 0;
}
