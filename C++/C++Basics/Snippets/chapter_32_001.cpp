#include <print> // C++23 feature (available after gcc-14)

#ifdef _OPENMP
#include <omp.h>
#endif

int main()
{
#ifdef _OPENMP
    std::println("OpenMP is on, version macro _OPENMP = {}", _OPENMP);
    std::println("Logical processors : {}", omp_get_num_procs());
    std::println("Max threads        : {}", omp_get_max_threads());
    std::println("Timer resolution   : {} s", omp_get_wtick());
#else
    std::println("OpenMP is off: the program runs on one thread.");
#endif

    return 0;
}
