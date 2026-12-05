#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

int main()
{
    std::println("Before: {} thread(s)", omp_get_num_threads());

    #pragma omp parallel
    {
        int id{ omp_get_thread_num() };
        int team{ omp_get_num_threads() };
        std::println("Hello from thread {} of {}", id, team);
    } // implicit barrier: everyone waits here

    std::println("After: {} thread(s)", omp_get_num_threads());

    return 0;
}
