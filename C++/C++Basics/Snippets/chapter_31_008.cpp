#include <array>
#include <immintrin.h>
#include <numeric>
#include <print>
#include <vector>

void show(const char* name, __m128 v)
{
    std::array<float, 4> a;
    _mm_storeu_ps(a.data(), v);
    std::println("{:<34}: {}", name, a);
}

float hsum(__m128 v)
{
    __m128 hi{ _mm_movehl_ps(v, v) };                      // [v2, v3, v2, v3]
    __m128 s{ _mm_add_ps(v, hi) };                         // [v0+v2, v1+v3, ...]
    __m128 s1{ _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 1, 1, 1)) }; // lane 1 everywhere
    return _mm_cvtss_f32(_mm_add_ss(s, s1));               // (v0+v2) + (v1+v3)
}

float dot(int n, const float* x, const float* y)
{
    __m128 acc{ _mm_setzero_ps() };
    int i{ 0 };
    for (; i + 4 <= n; i += 4)
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(x + i), _mm_loadu_ps(y + i)));
    float s{ hsum(acc) };
    for (; i < n; ++i)
        s += x[i] * y[i];
    return s;
}

int main()
{
    __m128 v{ _mm_setr_ps(1.0f, 2.0f, 3.0f, 4.0f) };
    show("v", v);
    show("hi = movehl(v, v)", _mm_movehl_ps(v, v));
    __m128 s{ _mm_add_ps(v, _mm_movehl_ps(v, v)) };
    show("s = v + hi", s);
    show("shuffle(s, s, _MM_SHUFFLE(1,1,1,1))", _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 1, 1, 1)));
    std::println("hsum(v) = {}", hsum(v));
    show("hadd(v, v)", _mm_hadd_ps(v, v));
    show("dp_ps(v, v, 0xF1)", _mm_dp_ps(v, v, 0xF1)); // multiply all 4 lanes, result in lane 0

    const int n{ 1001 };
    std::vector<float> x(n), y(n, 2.0f);
    std::iota(x.begin(), x.end(), 0.0f);
    std::println("dot(x, y) = {} (exact {})", dot(n, x.data(), y.data()), 2.0 * (n - 1) * n / 2);
    return 0;
}
