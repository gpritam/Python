#include <chrono>
#include <cmath>
#include <print>
#include <vector>

#pragma omp declare simd notinbranch uniform(a)
[[gnu::noinline]] float bump(float x, float a)
{
    return a * x / (1.0f + x * x);
}

[[gnu::noinline]] float bump_plain(float x, float a)
{
    return a * x / (1.0f + x * x);
}

[[gnu::noipa]] void apply_simd(int n, const float* x, float* y)
{
    #pragma omp simd
    for (int i = 0; i < n; ++i)
        y[i] = bump(x[i], 2.0f); // calls the 8-lane vector version
}

[[gnu::noipa]] void apply_plain(int n, const float* x, float* y)
{
    for (int i = 0; i < n; ++i)
        y[i] = bump_plain(x[i], 2.0f); // one call per element
}

int main()
{
    const int n{ 4096 }, reps{ 50'000 };
    std::vector<float> x(n), y1(n), y2(n);
    for (int i{ 0 }; i < n; ++i)
        x[i] = 0.001f * i;
    auto time = [&](auto f, std::vector<float>& y) {
        double best{ 1e9 };
        for (int t{ 0 }; t < 3; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            for (int r{ 0 }; r < reps; ++r) f(n, x.data(), y.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    double tp{ time(apply_plain, y1) }, ts{ time(apply_simd, y2) };
    std::println("plain function       : {:.3f} s", tp);
    std::println("declare simd function: {:.3f} s  ({:.1f}x faster), same result: {}", ts, tp / ts, y1 == y2);
    return 0;
}
