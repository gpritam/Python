#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

bool is_prime(long k)
{
    if (k < 2) return false;
    for (long d = 2; d * d <= k; ++d)
        if (k % d == 0) return false;
    return true;
}

int main()
{
    constexpr long n{ 5'000'000 };

    double start{ omp_get_wtime() };
    long count{ 0 };
    for (long k = 0; k < n; ++k)
        if (is_prime(k)) ++count;
    double t_serial{ omp_get_wtime() - start };
    std::println("{:<14}: {} primes  {:.3f} s", "serial", count, t_serial);

    auto report = [&](const char* name, long c, double t) {
        std::println("{:<14}: {} primes  {:.3f} s  speedup {:.2f}x", name, c, t, t_serial / t);
    };

    start = omp_get_wtime(); count = 0;
    #pragma omp parallel for schedule(static) reduction(+:count)
    for (long k = 0; k < n; ++k)
        if (is_prime(k)) ++count;
    report("static", count, omp_get_wtime() - start);

    start = omp_get_wtime(); count = 0;
    #pragma omp parallel for schedule(dynamic, 1000) reduction(+:count)
    for (long k = 0; k < n; ++k)
        if (is_prime(k)) ++count;
    report("dynamic, 1000", count, omp_get_wtime() - start);

    start = omp_get_wtime(); count = 0;
    #pragma omp parallel for schedule(guided) reduction(+:count)
    for (long k = 0; k < n; ++k)
        if (is_prime(k)) ++count;
    report("guided", count, omp_get_wtime() - start);

    return 0;
}
