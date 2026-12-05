#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <span>
#include <omp.h>

using Vec = std::span<const double>;

double dot_serial(Vec x, Vec y)
{
    double s{ 0.0 };
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

double dot_simd(Vec x, Vec y)
{
    double s{ 0.0 };
    #pragma omp simd reduction(+:s)
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

double dot_parallel(Vec x, Vec y)
{
    double s{ 0.0 };
    #pragma omp parallel for reduction(+:s)
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

double dot_parallel_simd(Vec x, Vec y)
{
    double s{ 0.0 };
    #pragma omp parallel for simd reduction(+:s)
    for (std::size_t i = 0; i < x.size(); ++i) s += x[i] * y[i];
    return s;
}

int main()
{
    constexpr int n{ 100'000 }, reps{ 5'000 };
    std::vector<double> x(n), y(n);
    for (int i{ 0 }; i < n; ++i) { x[i] = 1.0 / (i + 1); y[i] = i % 3; }

    double t_serial{ 0.0 };
    auto run = [&](const char* name, double (*dot)(Vec, Vec)) {
        double start{ omp_get_wtime() };
        double r{ 0.0 };
        for (int k = 0; k < reps; ++k) { r += dot(x, y); x[k % n] += 1e-12; }
        double t{ omp_get_wtime() - start };
        if (t_serial == 0.0) t_serial = t;
        std::println("{:<18}: {:.3f} s  speedup {:5.2f}x  result {:.6f}", name, t, t_serial / t, r / reps);
    };

    run("serial", dot_serial);
    run("simd", dot_simd);
    run("parallel for", dot_parallel);
    run("parallel for simd", dot_parallel_simd);

    return 0;
}
