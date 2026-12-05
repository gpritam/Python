#include <chrono>
#include <print>
#include <vector>

[[gnu::noinline]] void saxpy(int n, float a, const float* __restrict x, float* __restrict y)
{
    for (int i{ 0 }; i < n; ++i)
        y[i] = a * x[i] + y[i];
}

int main(int argc, char* argv[])
{
    const int n{ 2048 }, reps{ 200'000 };
    std::vector<float> x(n, 1.0f), y(n, 0.0f);

    double best{ 1e9 };
    for (int trial{ 0 }; trial < 5; ++trial)
    {
        auto t0{ std::chrono::steady_clock::now() };
        for (int r{ 0 }; r < reps; ++r)
            saxpy(n, 1e-6f, x.data(), y.data());
        std::chrono::duration<double> dt{ std::chrono::steady_clock::now() - t0 };
        best = std::min(best, dt.count());
    }
    const double gflops{ 2.0 * n * reps / best / 1e9 };
    std::println("{:<10}: {:6.3f} s, {:5.1f} GFLOP/s   (y[0] = {:.3f})", argc > 1 ? argv[1] : "", best, gflops, y[0]);
    return 0;
}
