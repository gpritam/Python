#include <print> // C++23 feature (available after gcc-14)
#include <cmath>
#include <omp.h>

int main()
{
    #pragma omp parallel for ordered schedule(dynamic) num_threads(4)
    for (int i = 0; i < 8; ++i)
    {
        double r{ 0.0 };                  // parallel part
        for (int k = 1; k < 1'000'000 * (8 - i); ++k) r += 1.0 / k;

        #pragma omp ordered               // runs in order i = 0, 1, 2, ...
        std::println("i = {} (thread {}): r = {:.6f}", i, omp_get_thread_num(), r);
    }

    return 0;
}
