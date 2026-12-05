#include <print> // C++23 feature (available after gcc-14)
#include <numbers>
#include <omp.h>

int main()
{
    constexpr long n{ 100'000'000 };
    constexpr double h{ 1.0 / n };

    // 1. serial
    double start{ omp_get_wtime() };
    double sum{ 0.0 };
    for (long i = 0; i < n; ++i)
    {
        double x{ (i + 0.5) * h };
        sum += 4.0 / (1.0 + x * x);
    }
    double t_serial{ omp_get_wtime() - start };
    std::println("serial    : pi = {:.12f}  {:.3f} s", sum * h, t_serial);

    // 2. critical (only 1/10 of n, it is far too slow otherwise)
    constexpr long m{ n / 10 };
    start = omp_get_wtime();
    sum = 0.0;
    #pragma omp parallel for
    for (long i = 0; i < m; ++i)
    {
        double x{ (i + 0.5) / m };
        #pragma omp critical
        sum += 4.0 / (1.0 + x * x);
    }
    double t{ omp_get_wtime() - start };
    std::println("critical  : pi = {:.12f}  {:.3f} s (n/10 only! ~{:.1f} s for n)", sum / m, t, t * 10);

    // 3. atomic
    start = omp_get_wtime();
    sum = 0.0;
    #pragma omp parallel for
    for (long i = 0; i < n; ++i)
    {
        double x{ (i + 0.5) * h };
        #pragma omp atomic
        sum += 4.0 / (1.0 + x * x);
    }
    t = omp_get_wtime() - start;
    std::println("atomic    : pi = {:.12f}  {:.3f} s", sum * h, t);

    // 4. reduction
    start = omp_get_wtime();
    sum = 0.0;
    #pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < n; ++i)
    {
        double x{ (i + 0.5) * h };
        sum += 4.0 / (1.0 + x * x);
    }
    t = omp_get_wtime() - start;
    std::println("reduction : pi = {:.12f}  {:.3f} s  speedup {:.2f}x", sum * h, t, t_serial / t);

    std::println("exact     : pi = {:.12f}", std::numbers::pi);

    return 0;
}
