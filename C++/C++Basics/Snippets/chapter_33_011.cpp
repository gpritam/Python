#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <numeric>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n{ 5 };                       // elements per process
    std::vector<int> all;
    if (rank == 0)
    {
        all.resize(n * size);
        std::iota(all.begin(), all.end(), 0);   // 0, 1, 2, ..., 5p-1
    }

    std::vector<int> mine(n);
    MPI_Scatter(all.data(), n, MPI_INT, mine.data(), n, MPI_INT, 0, MPI_COMM_WORLD);

    double local_average{ std::accumulate(mine.begin(), mine.end(), 0.0) / n };
    std::print("rank {}: got {}, local average {}\n", rank, mine, local_average);

    std::vector<double> averages(rank == 0 ? size : 0);
    MPI_Gather(&local_average, 1, MPI_DOUBLE, averages.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0)
        std::print("root: gathered {} -> global average {}\n",
                     averages, std::accumulate(averages.begin(), averages.end(), 0.0) / size);

    MPI_Finalize();
    return 0;
}
