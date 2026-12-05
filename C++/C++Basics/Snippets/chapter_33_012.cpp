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

    constexpr int n{ 5 };
    std::vector<int> mine(n);
    std::iota(mine.begin(), mine.end(), rank * n);      // this rank's part of 0 .. 5p-1

    double local_average{ std::accumulate(mine.begin(), mine.end(), 0.0) / n };

    std::vector<double> averages(size);
    MPI_Allgather(&local_average, 1, MPI_DOUBLE, averages.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);

    double global_average{ std::accumulate(averages.begin(), averages.end(), 0.0) / size };
    std::print("rank {}: all averages {} -> global average {}\n", rank, averages, global_average);

    MPI_Finalize();
    return 0;
}
