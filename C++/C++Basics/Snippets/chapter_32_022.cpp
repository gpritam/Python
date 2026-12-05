#include <print> // C++23 feature (available after gcc-14)
#include <cmath>
#include <omp.h>

double work(double seed)
{
    double s{ 0.0 };
    for (int k = 1; k < 50'000'000; ++k) s += std::sin(seed + k * 1e-7) / k;
    return s;
}

int main()
{
    double a{}, b{}, c{};
    double t0{ omp_get_wtime() };
    auto stamp = [&](const char* what) {
        std::println("{:6.3f} s  thread {}  {}", omp_get_wtime() - t0, omp_get_thread_num(), what);
    };

    #pragma omp parallel
    #pragma omp single
    #pragma omp taskgroup
    {
        #pragma omp task depend(out: a)
        { a = work(1.0); stamp("A done"); }

        #pragma omp task depend(out: b)
        { b = work(2.0); stamp("B done"); }

        #pragma omp task depend(in: a, b) depend(out: c)
        { c = a + b + work(3.0); stamp("C = A + B done"); }

        #pragma omp task depend(in: c)
        { stamp("report"); std::println("          c = {:.6f}", c); }
    }

    return 0;
}
