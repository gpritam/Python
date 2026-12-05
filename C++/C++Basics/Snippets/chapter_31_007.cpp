#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <print>
#include <vector>

[[gnu::noipa]] void saxpy_scalar(int n, float a, const float* x, float* y)
{
    for (int i{ 0 }; i < n; ++i)
        y[i] = a * x[i] + y[i];
}

[[gnu::noipa]] void saxpy_sse(int n, float a, const float* x, float* y)
{
    const __m128 va{ _mm_set1_ps(a) };
    int i{ 0 };
    for (; i + 4 <= n; i += 4) // main loop: 4 floats per step
    {
        __m128 vx{ _mm_loadu_ps(x + i) };
        __m128 vy{ _mm_loadu_ps(y + i) };
        _mm_storeu_ps(y + i, _mm_add_ps(_mm_mul_ps(va, vx), vy));
    }
    for (; i < n; ++i) // remainder: n % 4 elements
        y[i] = a * x[i] + y[i];
}

template <class F>
double best_time(F f)
{
    double best{ 1e9 };
    for (int trial{ 0 }; trial < 5; ++trial)
    {
        auto t0{ std::chrono::steady_clock::now() };
        f();
        std::chrono::duration<double> dt{ std::chrono::steady_clock::now() - t0 };
        best = std::min(best, dt.count());
    }
    return best;
}

int main()
{
    const int n{ 1003 }, reps{ 400'000 };
    std::vector<float> x(n), y1(n), y2(n);
    for (int i{ 0 }; i < n; ++i)
        x[i] = std::sin(0.01f * i), y1[i] = y2[i] = std::cos(0.01f * i);

    saxpy_scalar(n, 2.0f, x.data(), y1.data());
    saxpy_sse(n, 2.0f, x.data(), y2.data());
    float diff{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
        diff = std::max(diff, std::abs(y1[i] - y2[i]));
    std::println("n = {}: {} steps of 4 plus {} remainder elements, max difference {}", n, n / 4, n % 4, diff);

    double ts{ best_time([&] { for (int r{ 0 }; r < reps; ++r) saxpy_scalar(n, 1e-7f, x.data(), y1.data()); }) };
    double tv{ best_time([&] { for (int r{ 0 }; r < reps; ++r) saxpy_sse(n, 1e-7f, x.data(), y2.data()); }) };
    std::println("scalar : {:.3f} s", ts);
    std::println("SSE    : {:.3f} s  ({:.1f}x faster)", tv, ts / tv);
    return 0;
}
