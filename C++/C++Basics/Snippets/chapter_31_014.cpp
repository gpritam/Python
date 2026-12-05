#include <array>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <print>

template <class T, int N, class V>
std::array<T, N> lanes(V v)
{
    std::array<T, N> a;
    static_assert(sizeof(a) == sizeof(V));
    __builtin_memcpy(a.data(), &v, sizeof(V));
    return a;
}

int main()
{
    __m256i i{ _mm256_setr_epi32(1, -2, 3, -4, 100, 2'000'000'000, -7, 0) };
    std::println("{:<26}: {}", "cvtepi32_ps", lanes<float, 8>(_mm256_cvtepi32_ps(i)));

    __m256 f{ _mm256_setr_ps(1.5f, 2.5f, -1.5f, -2.7f, 3.49f, 1e10f, NAN, 0.5f) };
    std::println("{:<26}: {}", "f", lanes<float, 8>(f));
    std::println("{:<26}: {}", "cvtps_epi32 (nearest)", lanes<std::int32_t, 8>(_mm256_cvtps_epi32(f)));
    std::println("{:<26}: {}", "cvttps_epi32 (truncate)", lanes<std::int32_t, 8>(_mm256_cvttps_epi32(f)));

    __m256d d{ _mm256_cvtps_pd(_mm_setr_ps(0.1f, 0.2f, 0.3f, 0.4f)) };
    std::println("{:<26}: {::.10f}", "cvtps_pd (exact widening)", lanes<double, 4>(d));
    std::println("{:<26}: {}", "cvtpd_ps (back)", lanes<float, 4>(_mm256_cvtpd_ps(d)));

    std::array<std::uint8_t, 16> bytes{ 0, 1, 127, 128, 200, 255, 7, 9 };
    __m128i b{ _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes.data())) };
    std::println("{:<26}: {}", "cvtepu8_epi32 (zero-ext.)", lanes<std::int32_t, 8>(_mm256_cvtepu8_epi32(b)));
    std::println("{:<26}: {}", "cvtepi8_epi32 (sign-ext.)", lanes<std::int32_t, 8>(_mm256_cvtepi8_epi32(b)));

    __m256i lo{ _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 70000) };
    __m256i hi{ _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, -70000) };
    __m256i packed{ _mm256_packs_epi32(lo, hi) };
    std::println("{:<26}: {}", "packs_epi32(lo, hi)", lanes<std::int16_t, 16>(packed));
    __m256i ordered{ _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0)) };
    std::println("{:<26}: {}", "after permute4x64", lanes<std::int16_t, 16>(ordered));

    std::println("{:<26}: {:#x}", "bits of 1.0f", lanes<std::uint32_t, 8>(_mm256_castps_si256(_mm256_set1_ps(1.0f)))[0]);

    // 32 floats in [0, 1] -> 32 bytes
    std::array<float, 32> pixel;
    for (int k{ 0 }; k < 32; ++k)
        pixel[k] = k / 31.0f;
    const __m256 scale{ _mm256_set1_ps(255.0f) };
    __m256i q[4];
    for (int k{ 0 }; k < 4; ++k)
        q[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(&pixel[8 * k]), scale));
    __m256i w16a{ _mm256_packs_epi32(q[0], q[1]) }, w16b{ _mm256_packs_epi32(q[2], q[3]) };
    __m256i w8{ _mm256_packus_epi16(w16a, w16b) };                                   // halves mixed up
    w8 = _mm256_permutevar8x32_epi32(w8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)); // back in order
    std::println("{:<26}: {}", "32 pixels as bytes", lanes<std::uint8_t, 32>(w8));
    return 0;
}
