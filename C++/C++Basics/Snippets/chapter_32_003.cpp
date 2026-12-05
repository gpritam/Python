#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

int main()
{
    #pragma omp parallel
    {
        #pragma omp single
        std::println("Default / OMP_NUM_THREADS   : {} threads", omp_get_num_threads());
    }

    omp_set_num_threads(3);
    #pragma omp parallel
    {
        #pragma omp single
        std::println("After omp_set_num_threads(3): {} threads", omp_get_num_threads());
    }

    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        std::println("num_threads(2) clause       : {} threads", omp_get_num_threads());
    }

    return 0;
}
