#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <omp.h>

int main()
{
    constexpr long n{ 20'000'000 };
    std::vector<double> y(n);

    double start{ omp_get_wtime() };
    for (long i = 0; i < n; ++i)
        y[i] = std::sin(i * 1e-6) * std::cos(i * 1e-6) + std::sqrt(i * 1e-6);
    double t_serial{ omp_get_wtime() - start };
    std::println("serial  : y[n-1] = {:.6f}  {:.3f} s", y[n - 1], t_serial);

    start = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    #pragma omp taskloop grainsize(100'000)
    for (long i = 0; i < n; ++i)
        y[i] = std::sin(i * 1e-6) * std::cos(i * 1e-6) + std::sqrt(i * 1e-6);
    double t{ omp_get_wtime() - start };
    std::println("taskloop: y[n-1] = {:.6f}  {:.3f} s  speedup {:.2f}x", y[n - 1], t, t_serial / t);

    double sum{ 0.0 };
    #pragma omp parallel
    #pragma omp single
    #pragma omp taskloop grainsize(100'000) reduction(+:sum)
    for (long i = 0; i < n; ++i)
        sum += y[i];
    std::println("taskloop reduction: sum = {:.6e}", sum);

    return 0;
}
