#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <omp.h>

int main()
{
    constexpr int n{ 1'000'000 };
    std::vector<double> a(n), b(n), c(n);

    #pragma omp parallel
    {
        #pragma omp for nowait            // loop 2 doesn't need a[], so no wait
        for (int i = 0; i < n; ++i) a[i] = std::sqrt(static_cast<double>(i));

        #pragma omp for nowait
        for (int i = 0; i < n; ++i) b[i] = 2.0 * i;

        #pragma omp barrier               // loop 3 needs all of a[] and b[]

        #pragma omp for
        for (int i = 0; i < n; ++i) c[i] = a[n - 1 - i] + b[n - 1 - i];
    }

    std::println("c[0] = {:.3f} (expected {:.3f})", c[0], std::sqrt(n - 1.0) + 2.0 * (n - 1));

    return 0;
}
