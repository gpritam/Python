#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <limits>
#include <omp.h>

int main()
{
    constexpr int n{ 10'000'000 };
    std::vector<double> v(n);
    for (int i{ 0 }; i < n; ++i)
        v[i] = 2.0 + std::sin(0.001 * i);   // values in [1, 3]

    double sum{ 0.0 };
    double lo{ std::numeric_limits<double>::max() };
    double hi{ std::numeric_limits<double>::lowest() };
    bool all_positive{ true };

    #pragma omp parallel for reduction(+:sum) reduction(min:lo) reduction(max:hi) reduction(&&:all_positive)
    for (int i = 0; i < n; ++i)
    {
        sum += v[i];
        lo = std::min(lo, v[i]);
        hi = std::max(hi, v[i]);
        all_positive = all_positive && (v[i] > 0.0);
    }

    std::println("mean = {:.6f}, min = {:.6f}, max = {:.6f}, all positive = {}",
                 sum / n, lo, hi, all_positive);

    return 0;
}
