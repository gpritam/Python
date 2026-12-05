#include <print> // C++23 feature (available after gcc-14)
#include <array>
#include <span>
#include <algorithm>
#include <cmath>
#include <omp.h>

int main()
{
    constexpr int bins{ 10 };
    constexpr int n{ 20'000'000 };

    // Version 1: one lock per bin
    std::array<long, bins> hist{};
    std::array<omp_lock_t, bins> locks;
    for (auto& l : locks) omp_init_lock(&l);

    double start{ omp_get_wtime() };
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
    {
        double x{ 0.5 + 0.5 * std::sin(i * 0.001) };          // in [0, 1]
        int b{ std::min(static_cast<int>(x * bins), bins - 1) };
        omp_set_lock(&locks[b]);
        ++hist[b];
        omp_unset_lock(&locks[b]);
    }
    std::println("locks          : {:.3f} s  {}", omp_get_wtime() - start, hist);
    for (auto& l : locks) omp_destroy_lock(&l);

    // Version 2: array reduction, no locks
    long hist2[bins]{};
    start = omp_get_wtime();
    #pragma omp parallel for reduction(+:hist2[:bins])
    for (int i = 0; i < n; ++i)
    {
        double x{ 0.5 + 0.5 * std::sin(i * 0.001) };
        int b{ std::min(static_cast<int>(x * bins), bins - 1) };
        ++hist2[b];
    }
    std::println("array reduction: {:.3f} s  {}", omp_get_wtime() - start, std::span{ hist2 });

    return 0;
}
