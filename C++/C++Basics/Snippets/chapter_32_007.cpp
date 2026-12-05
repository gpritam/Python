#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <omp.h>

int main()
{
    constexpr int n{ 20'000'000 };
    std::vector<double> x(n), y(n);
    for (int i{ 0 }; i < n; ++i) x[i] = i * 1e-6;

    double t1{};
    for (int threads : { 1, 2, 3, 4 })
    {
        double start{ omp_get_wtime() };

        #pragma omp parallel for num_threads(threads)
        for (int i = 0; i < n; ++i)
            y[i] = std::sin(x[i]) * std::cos(x[i]) + std::sqrt(x[i] + 1.0);

        double t{ omp_get_wtime() - start };
        if (threads == 1) t1 = t;
        std::println("{} thread(s): {:.3f} s   speedup {:.2f}x   efficiency {:3.0f}%",
                     threads, t, t1 / t, 100.0 * t1 / t / threads);
    }
    std::println("check: y[n-1] = {:.6f}", y[n - 1]);

    return 0;
}
