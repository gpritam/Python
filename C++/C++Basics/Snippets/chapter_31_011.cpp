#include <chrono>
#include <cmath>
#include <immintrin.h>
#include <print>
#include <vector>

constexpr int degree{ 12 };
float coef[degree + 1]; // c_k = 1/k!

[[gnu::noipa]] void poly_scalar(int n, const float* x, float* y)
{
    for (int i{ 0 }; i < n; ++i)
    {
        float p{ coef[degree] };
        for (int k{ degree - 1 }; k >= 0; --k)
            p = p * x[i] + coef[k];
        y[i] = p;
    }
}

[[gnu::noipa]] void poly_mul_add(int n, const float* x, float* y)
{
    for (int i{ 0 }; i < n; i += 8)
    {
        __m256 vx{ _mm256_loadu_ps(x + i) };
        __m256 p{ _mm256_set1_ps(coef[degree]) };
        for (int k{ degree - 1 }; k >= 0; --k)
            p = _mm256_add_ps(_mm256_mul_ps(p, vx), _mm256_set1_ps(coef[k]));
        _mm256_storeu_ps(y + i, p);
    }
}

[[gnu::noipa]] void poly_fma(int n, const float* x, float* y)
{
    for (int i{ 0 }; i < n; i += 8)
    {
        __m256 vx{ _mm256_loadu_ps(x + i) };
        __m256 p{ _mm256_set1_ps(coef[degree]) };
        for (int k{ degree - 1 }; k >= 0; --k)
            p = _mm256_fmadd_ps(p, vx, _mm256_set1_ps(coef[k]));
        _mm256_storeu_ps(y + i, p);
    }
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
    coef[0] = 1.0f;
    for (int k{ 1 }; k <= degree; ++k)
        coef[k] = coef[k - 1] / k;

    const int n{ 4096 }, reps{ 20'000 };
    std::vector<float> x(n), y(n);
    for (int i{ 0 }; i < n; ++i)
        x[i] = -1.0f + 2.0f * i / n;

    auto report = [&](const char* name, auto f, double t_ref) {
        double t{ best_time([&] { for (int r{ 0 }; r < reps; ++r) f(n, x.data(), y.data()); }) };
        double err{ 0.0 };
        for (int i{ 0 }; i < n; ++i)
            err = std::max(err, std::abs(y[i] - std::exp(double(x[i]))) / std::exp(double(x[i])));
        const double gflops{ 2.0 * degree * n * reps / t / 1e9 };
        std::println("{:<12}: {:.3f} s  {:5.1f} GFLOP/s  speedup {:4.1f}x  max rel. error {:.1e}",
                     name, t, gflops, t_ref > 0 ? t_ref / t : 1.0, err);
        return t;
    };
    double ts{ report("scalar", poly_scalar, 0.0) };
    report("AVX mul+add", poly_mul_add, ts);
    report("AVX fmadd", poly_fma, ts);
    return 0;
}
