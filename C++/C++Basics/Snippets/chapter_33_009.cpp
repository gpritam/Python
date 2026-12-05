#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int a{ -1 };
    std::vector<double> parameters(3, 0.0);

    if (rank == 0)
    {
        a = 50;
        parameters = { 0.1, 2.5, 1e-6 };     // e.g. read from an input file
    }

    MPI_Bcast(&a, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(parameters.data(), 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    std::print("rank {}: a = {}, parameters = {}\n", rank, a, parameters);

    MPI_Finalize();
    return 0;
}
