#include <print> // C++23 feature (available after gcc-14)
#include <sched.h>   // sched_getcpu (Linux)
#include <omp.h>

int main()
{
    #pragma omp parallel
    {
        #pragma omp critical
        std::println("thread {} runs on CPU {} (place {} of {})",
                     omp_get_thread_num(), sched_getcpu(), omp_get_place_num(), omp_get_num_places());
    }

    return 0;
}
