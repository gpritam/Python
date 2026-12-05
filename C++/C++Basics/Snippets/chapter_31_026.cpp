#include <chrono>
#include <immintrin.h>
#include <print>
#include <vector>

[[gnu::noipa]] void decay(int n, float* x, float b)
{
    for (int i{ 0 }; i < n; ++i)
        x[i] = 0.5f * x[i] + b;
}

double run(float b)
{
    const int n{ 4096 }, reps{ 5'000 };
    std::vector<float> x(n, 1.0f);
    for (int r{ 0 }; r < 200; ++r) decay(n, x.data(), b); // reach the steady state
    auto t0{ std::chrono::steady_clock::now() };
    for (int r{ 0 }; r < reps; ++r) decay(n, x.data(), b);
    std::chrono::duration<double> dt{ std::chrono::steady_clock::now() - t0 };
    std::print("x = {:.2e}  ", x[0]);
    return dt.count();
}

int main()
{
    double t_normal{ run(1e-30f) };
    std::println("normal numbers     : {:.4f} s", t_normal);
    double t_denormal{ run(1e-39f) };
    std::println("denormal numbers   : {:.4f} s  ({:.0f}x slower)", t_denormal, t_denormal / t_normal);

    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    double t_ftz{ run(1e-39f) };
    std::println("denormals, FTZ+DAZ : {:.4f} s  (denormals are now treated as 0)", t_ftz);
    return 0;
}
