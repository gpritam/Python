#include <mpi.h>
#include <omp.h>
#include <print> // C++23 feature (available after gcc-14)

int main(int argc, char** argv)
{
    int provided{};
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr long n{ 1'000'000'000 };
    const double h{ 1.0 / n };
    long begin{ n * rank / size }, end{ n * (rank + 1) / size };   // this rank's block

    MPI_Barrier(MPI_COMM_WORLD);
    double start{ MPI_Wtime() };

    double local{ 0.0 };
    #pragma omp parallel for reduction(+:local)
    for (long i = begin; i < end; ++i)
    {
        double x{ (i + 0.5) * h };
        local += 4.0 / (1.0 + x * x);
    }

    double pi{};
    MPI_Reduce(&local, &pi, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
        std::print("{} process(es) x {} thread(s): pi = {:.12f}  {:.3f} s  (thread support level {} of {})\n",
                     size, omp_get_max_threads(), pi * h, MPI_Wtime() - start, provided, MPI_THREAD_MULTIPLE);

    MPI_Finalize();
    return 0;
}
