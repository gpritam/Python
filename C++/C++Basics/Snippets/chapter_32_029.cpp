#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <omp.h>

int main()
{
    // --- nested parallelism ---
    omp_set_max_active_levels(2);
    #pragma omp parallel num_threads(2)
    {
        int outer{ omp_get_thread_num() };
        #pragma omp parallel num_threads(2)
        {
            #pragma omp critical
            std::println("level {}: outer thread {}, inner thread {}",
                         omp_get_level(), outer, omp_get_thread_num());
        }
    }

    // --- cancellation: find the first index holding a value ---
    std::println("cancellation enabled: {}", omp_get_cancellation() != 0);
    constexpr int n{ 100'000'000 };
    std::vector<int> data(n, 0);
    data[n / 3] = 42;

    int found{ -1 };
    long visited{ 0 };
    double start{ omp_get_wtime() };
    #pragma omp parallel
    {
        long mine{ 0 };                   // elements this thread looked at
        #pragma omp for
        for (int i = 0; i < n; ++i)
        {
            ++mine;
            if (data[i] == 42)
            {
                #pragma omp atomic write
                found = i;
                #pragma omp cancel for    // ask all threads to leave the loop
            }
            #pragma omp cancellation point for   // check whether to leave
        }
        #pragma omp atomic
        visited += mine;
    }
    std::println("found 42 at index {} after visiting {} of {} elements in {:.3f} s",
                 found, visited, n, omp_get_wtime() - start);

    return 0;
}
