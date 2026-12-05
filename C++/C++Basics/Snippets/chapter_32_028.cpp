#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <omp.h>

int main()
{
    for (int n : { 100, 1'000, 10'000, 100'000, 1'000'000 })
    {
        std::vector<double> v(n, 1.0);
        int reps{ 100'000'000 / n };

        double start{ omp_get_wtime() };
        for (int r = 0; r < reps; ++r)
            for (int i = 0; i < n; ++i) v[i] = std::sqrt(v[i] + r);
        double ts{ (omp_get_wtime() - start) / reps * 1e6 };

        start = omp_get_wtime();
        for (int r = 0; r < reps; ++r)
        {
            #pragma omp parallel for
            for (int i = 0; i < n; ++i) v[i] = std::sqrt(v[i] + r);
        }
        double tp{ (omp_get_wtime() - start) / reps * 1e6 };

        start = omp_get_wtime();
        for (int r = 0; r < reps; ++r)
        {
            #pragma omp parallel for if(n > 10'000)
            for (int i = 0; i < n; ++i) v[i] = std::sqrt(v[i] + r);
        }
        double ti{ (omp_get_wtime() - start) / reps * 1e6 };

        std::println("n = {:>9}: serial {:9.2f} us, parallel {:9.2f} us, with if() {:9.2f} us  (parallel speedup {:.2f}x)",
                     n, ts, tp, ti, ts / tp);
    }

    return 0;
}
