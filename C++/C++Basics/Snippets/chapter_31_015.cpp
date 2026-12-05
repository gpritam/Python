#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <immintrin.h>
#include <print>
#include <random>
#include <vector>

template <class T, int N>
std::array<T, N> lanes(__m256i v)
{
    std::array<T, N> a;
    __builtin_memcpy(a.data(), &v, 32);
    return a;
}

[[gnu::noipa]] std::uint64_t popcount_scalar(const std::uint64_t* p, std::size_t words)
{
    std::uint64_t c{ 0 };
    for (std::size_t i{ 0 }; i < words; ++i)
        c += std::popcount(p[i]);
    return c;
}

[[gnu::noipa]] std::uint64_t popcount_avx2(const std::uint64_t* p, std::size_t words)
{
    const __m256i table{ _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                          0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4) };
    const __m256i low4{ _mm256_set1_epi8(0x0F) };
    __m256i total{ _mm256_setzero_si256() };
    for (std::size_t i{ 0 }; i < words; i += 4)
    {
        __m256i v{ _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)) };
        __m256i lo{ _mm256_and_si256(v, low4) };                       // low nibbles
        __m256i hi{ _mm256_and_si256(_mm256_srli_epi16(v, 4), low4) }; // high nibbles
        __m256i cnt{ _mm256_add_epi8(_mm256_shuffle_epi8(table, lo), _mm256_shuffle_epi8(table, hi)) };
        total = _mm256_add_epi64(total, _mm256_sad_epu8(cnt, _mm256_setzero_si256())); // bytes -> 4 sums
    }
    auto t{ lanes<std::uint64_t, 4>(total) };
    return t[0] + t[1] + t[2] + t[3];
}

int main()
{
    __m256i a{ _mm256_setr_epi32(1, -2, 3, -400, 5, 6, 7, 1 << 30) };
    __m256i b{ _mm256_setr_epi32(10, 20, 30, 40, 50, 60, 70, 80) };
    std::println("{:<22}: {}", "a", lanes<std::int32_t, 8>(a));
    std::println("{:<22}: {}", "mullo_epi32(a, b)", lanes<std::int32_t, 8>(_mm256_mullo_epi32(a, b)));
    std::println("{:<22}: {}", "slli_epi32(a, 2)", lanes<std::int32_t, 8>(_mm256_slli_epi32(a, 2)));
    std::println("{:<22}: {}", "srai_epi32(a, 1)", lanes<std::int32_t, 8>(_mm256_srai_epi32(a, 1)));
    std::println("{:<22}: {}", "srli_epi32(a, 1)", lanes<std::int32_t, 8>(_mm256_srli_epi32(a, 1)));
    std::println("{:<22}: {}", "sllv_epi32(1, 0..7)", lanes<std::int32_t, 8>(_mm256_sllv_epi32(_mm256_set1_epi32(1), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7))));
    std::println("{:<22}: {}", "cmpgt_epi32(a, 4)", lanes<std::int32_t, 8>(_mm256_cmpgt_epi32(a, _mm256_set1_epi32(4))));
    std::println("{:<22}: {}", "abs_epi32(a)", lanes<std::int32_t, 8>(_mm256_abs_epi32(a)));
    std::println("{:<22}: {}", "max_epi32(a, 0)", lanes<std::int32_t, 8>(_mm256_max_epi32(a, _mm256_setzero_si256())));

    __m256i x16{ _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16) };
    __m256i y16{ _mm256_set1_epi16(10) };
    std::println("{:<22}: {}", "madd_epi16(x, 10)", lanes<std::int32_t, 8>(_mm256_madd_epi16(x16, y16)));

    __m256i p{ _mm256_setr_epi8(10, 20, 30, 40, 50, 60, 70, 80, 0, 0, 0, 0, 0, 0, 0, 0,
                                1, 1, 1, 1, 1, 1, 1, 1, 9, 9, 9, 9, 9, 9, 9, 9) };
    __m256i q{ _mm256_set1_epi8(5) };
    std::println("{:<22}: {}", "sad_epu8(p, 5)", lanes<std::uint64_t, 4>(_mm256_sad_epu8(p, q)));

    __m256i table{ _mm256_setr_epi8('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
                                     'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P') };
    __m256i idx{ _mm256_setr_epi8(7, 4, 11, 11, 14, -1, 0, 1, 2, 3, 3, 2, 1, 0, 15, 15,
                                  7, 4, 11, 11, 14, -1, 0, 1, 2, 3, 3, 2, 1, 0, 15, 15) };
    auto looked{ lanes<char, 32>(_mm256_shuffle_epi8(table, idx)) };
    for (auto& ch : looked)
        if (ch == 0) ch = '.';
    std::println("{:<22}: {}", "shuffle_epi8 (lookup)", std::string_view(looked.data(), 32));

    // population count of 16 KB (stays in L1), repeated
    const std::size_t words{ 2048 };
    std::vector<std::uint64_t> data(words);
    std::mt19937_64 gen{ 7 };
    for (auto& w : data) w = gen();
    const int reps{ 100'000 };
    auto time = [&](auto f) {
        double best{ 1e9 };
        std::uint64_t c{};
        for (int t{ 0 }; t < 5; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            c = 0;
            for (int r{ 0 }; r < reps; ++r) c += f(data.data(), words);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return std::pair{ best, c / reps };
    };
    auto [ts, cs]{ time(popcount_scalar) };
    auto [tv, cv]{ time(popcount_avx2) };
    std::println("popcnt, 64 bits at a time : {} bits set, {:.3f} s, {:.1f} GB/s", cs, ts, 8.0 * words * reps / ts / 1e9);
    std::println("AVX2 shuffle_epi8 + sad   : {} bits set, {:.3f} s, {:.1f} GB/s ({:.1f}x faster)", cv, tv, 8.0 * words * reps / tv / 1e9, ts / tv);
    return 0;
}
