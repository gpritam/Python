#include <print> // C++23 feature (available after gcc-14)
#include <array>
#include <omp.h>

int main()
{
    constexpr int n{ 16 };
    std::array<int, n> owner{};

    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < n; ++i)
        owner[i] = omp_get_thread_num();   // each i is written by exactly one thread

    for (int i{ 0 }; i < n; ++i)
        std::println("iteration {:2} -> thread {}", i, owner[i]);

    return 0;
}
