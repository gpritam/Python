#include <print> // C++23 feature (available after gcc-14)
#include <cmath>
#include <omp.h>

double job_a() { double s{ 0 }; for (long i = 1; i < 30'000'000; ++i) s += std::sin(1.0 / i) / i; return s; }
double job_b() { double s{ 0 }; for (long i = 1; i < 30'000'000; ++i) s += std::cos(1.0 / i) / i; return s; }

int main()
{
    double start{ omp_get_wtime() };
    double a{ job_a() }, b{ job_b() };
    double t_serial{ omp_get_wtime() - start };
    std::println("serial  : a = {:.9f}, b = {:.9f}  {:.3f} s", a, b, t_serial);

    start = omp_get_wtime();
    #pragma omp parallel sections
    {
        #pragma omp section
        a = job_a();

        #pragma omp section
        b = job_b();
    }
    double t{ omp_get_wtime() - start };
    std::println("sections: a = {:.9f}, b = {:.9f}  {:.3f} s  speedup {:.2f}x", a, b, t, t_serial / t);

    return 0;
}
