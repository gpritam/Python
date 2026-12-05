#include <array>
#include <immintrin.h>
#include <print>

void show(const char* name, __m256 v)
{
    std::array<float, 8> a;
    _mm256_storeu_ps(a.data(), v);
    std::println("{:<28}: {}", name, a);
}

int main()
{
    alignas(32) float data[8]{ 1, 2, 3, 4, 5, 6, 7, 8 };
    float x{ 3.5f };

    show("setzero", _mm256_setzero_ps());
    show("set1(3.5)", _mm256_set1_ps(x));
    show("setr(0, 1, ..., 7)", _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7));
    show("set(0, 1, ..., 7)", _mm256_set_ps(0, 1, 2, 3, 4, 5, 6, 7));
    show("load(data), aligned", _mm256_load_ps(data));
    show("broadcast_ss(&x)", _mm256_broadcast_ss(&x));

    // the last 3 elements of an array of 11: lanes 0..2 on, lanes 3..7 off
    float arr[11]{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const int rest{ 11 - 8 };
    __m256i mask{ _mm256_cmpgt_epi32(_mm256_set1_epi32(rest), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)) };
    __m256 tail{ _mm256_maskload_ps(arr + 8, mask) }; // reads arr[8..10] only
    show("maskload(arr + 8, 3 lanes)", tail);
    _mm256_maskstore_ps(arr + 8, mask, _mm256_mul_ps(tail, tail)); // writes arr[8..10] only
    std::println("{:<28}: {}", "arr after maskstore", arr);

    alignas(32) float out[8];
    _mm256_stream_ps(out, _mm256_set1_ps(7.0f)); // bypasses the cache
    _mm_sfence();                                // make the streamed data visible in order
    std::println("{:<28}: {}", "after stream_ps", out);
    return 0;
}
