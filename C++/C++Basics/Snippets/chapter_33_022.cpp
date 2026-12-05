#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <numbers>
#include <cmath>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long n{};
    if (rank == 0) n = 1'000'000'000;
    MPI_Bcast(&n, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double start{ MPI_Wtime() };

    double h{ 1.0 / n }, local{ 0.0 };
    for (long i = rank; i < n; i += size)       // cyclic distribution of the intervals
    {
        double x{ (i + 0.5) * h };
        local += 4.0 / (1.0 + x * x);
    }

    double pi{};
    MPI_Reduce(&local, &pi, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    pi *= h;

    double elapsed{ MPI_Wtime() - start };
    if (rank == 0)
        std::print("{} {:.4f} pi={:.12f} error={:.1e}\n", size, elapsed, pi, std::abs(pi - std::numbers::pi));

    MPI_Finalize();
    return 0;
}
