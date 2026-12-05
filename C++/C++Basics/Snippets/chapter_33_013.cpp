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

    constexpr int N{ 10 };

    // Balanced split: the first N % size ranks get one extra element
    std::vector<int> counts(size), displs(size);
    for (int r{ 0 }; r < size; ++r)
        counts[r] = N / size + (r < N % size ? 1 : 0);
    std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);   // 0, c0, c0+c1, ...

    std::vector<int> all;
    if (rank == 0)
    {
        all.resize(N);
        std::iota(all.begin(), all.end(), 1);   // 1 .. 10
        std::print("counts = {}, displs = {}\n", counts, displs);
    }

    std::vector<int> mine(counts[rank]);
    MPI_Scatterv(all.data(), counts.data(), displs.data(), MPI_INT,
                 mine.data(), counts[rank], MPI_INT, 0, MPI_COMM_WORLD);

    for (int& x : mine) x *= x;

    MPI_Gatherv(mine.data(), counts[rank], MPI_INT,
                all.data(), counts.data(), displs.data(), MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0)
        std::print("squares gathered on root: {}\n", all);

    MPI_Finalize();
    return 0;
}
