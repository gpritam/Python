#include <chrono>
#include <print>
#include <vector>

// 1. no __restrict: GCC adds a run-time check for overlap ("versioned for aliasing")
[[gnu::noipa]] void add(int n, float* a, const float* b, const float* c)
{
    for (int i{ 0 }; i < n; ++i)
        a[i] = b[i] + c[i];
}

// 2. each iteration needs the previous one: not vectorized
[[gnu::noipa]] void prefix_sum(int n, float* a)
{
    for (int i{ 1 }; i < n; ++i)
        a[i] += a[i - 1];
}

// 3. floating-point sum: the order of the additions must be kept
[[gnu::noipa]] float sum(int n, const float* a)
{
    float s{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
        s += a[i];
    return s;
}

// 4. the same sum with permission to reorder: 8 partial sums in a ymm register
[[gnu::noipa]] float sum_simd(int n, const float* a)
{
    float s{ 0.0f };
    #pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; ++i) // OpenMP needs the form "i = 0" here
        s += a[i];
    return s;
}

// 5. integer sum: integer addition is associative, so it is always vectorized
[[gnu::noipa]] int isum(int n, const int* a)
{
    int s{ 0 };
    for (int i{ 0 }; i < n; ++i)
        s += a[i];
    return s;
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
    const int n{ 4096 }, reps{ 100'000 };
    std::vector<float> a(n), b(n, 1.0f), c(n, 2.0f);
    std::vector<int> k(n, 1);
    add(n, a.data(), b.data(), c.data());
    prefix_sum(n, a.data());
    std::println("a[n-1] = {}, isum = {}", a[n - 1], isum(n, k.data()));

    float s1{}, s2{};
    double t1{ best_time([&] { for (int r{ 0 }; r < reps; ++r) s1 += sum(n, b.data()); }) };
    double t2{ best_time([&] { for (int r{ 0 }; r < reps; ++r) s2 += sum_simd(n, b.data()); }) };
    std::println("sum      : {:.3f} s ({:4.1f} GFLOP/s)", t1, double(n) * reps / t1 / 1e9);
    std::println("sum_simd : {:.3f} s ({:4.1f} GFLOP/s)  {:.1f}x faster", t2, double(n) * reps / t2 / 1e9, t1 / t2);
    return 0;
}
