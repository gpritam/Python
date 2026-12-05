#include <print> // C++23 feature (available after gcc-14)
#include <random>
#include <omp.h>

long draws{ 0 };                    // one global counter...
#pragma omp threadprivate(draws)    // ...but each thread gets its own copy

thread_local std::mt19937 rng;      // C++: one generator per thread

int main()
{
    constexpr long n{ 40'000'000 };

    #pragma omp parallel
    rng.seed(12345 + omp_get_thread_num());   // a different seed per thread

    long inside{ 0 };
    double start{ omp_get_wtime() };
    #pragma omp parallel reduction(+:inside)
    {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        #pragma omp for
        for (long i = 0; i < n; ++i)
        {
            double x{ u(rng) }, y{ u(rng) };
            if (x * x + y * y <= 1.0) ++inside;
            ++draws;
        }
    }
    std::println("pi ~ {:.6f} with {} threads in {:.3f} s",
                 4.0 * inside / n, omp_get_max_threads(), omp_get_wtime() - start);

    #pragma omp parallel              // a new region: draws kept its value
    {
        #pragma omp critical
        std::println("  thread {} drew {} points", omp_get_thread_num(), draws);
    }

    return 0;
}
