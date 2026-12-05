#include <chrono>
#include <print>
#include <vector>

__attribute__((target_clones("avx512f", "avx2", "default")))
void scale(int n, float* __restrict y, const float* __restrict x, float a)
{
    for (int i{ 0 }; i < n; ++i)
        y[i] = a * x[i] + 1.0f;
}

// hand-written versions: the best one that the CPU supports is called
__attribute__((target("default"))) const char* version() { return "default (SSE2)"; }
__attribute__((target("avx2"))) const char* version() { return "AVX2"; }
__attribute__((target("arch=skylake-avx512"))) const char* version() { return "AVX-512 (Skylake-SP)"; }

int main()
{
    std::println("version() chose: {}", version());
    const int n{ 4096 };
    std::vector<float> x(n, 2.0f), y(n);
    auto t0{ std::chrono::steady_clock::now() };
    for (int r{ 0 }; r < 200'000; ++r)
        scale(n, y.data(), x.data(), 1.5f);
    std::chrono::duration<double> dt{ std::chrono::steady_clock::now() - t0 };
    std::println("scale (dispatched clone): y[0] = {}, {:.3f} s", y[0], dt.count());
    return 0;
}
