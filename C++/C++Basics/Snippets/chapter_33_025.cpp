#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // every rank exposes 'size' ints; slot 0 initially holds 1000 + rank
    std::vector<int> window_data(size, 0);
    window_data[0] = 1000 + rank;
    MPI_Win win;
    MPI_Win_create(window_data.data(), size * sizeof(int), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    MPI_Win_fence(0, win);
    // 1. read slot 0 of the right neighbour (before anyone writes)
    int from_right{};
    MPI_Get(&from_right, 1, MPI_INT, (rank + 1) % size, 0, 1, MPI_INT, win);
    MPI_Win_fence(0, win);   // the Get is complete only after this fence

    // 2. write rank*rank into slot 'rank' of rank 0's window (slot 0 is overwritten by rank 0 itself)
    int value{ rank * rank };
    MPI_Put(&value, 1, MPI_INT, 0, rank, 1, MPI_INT, win);
    MPI_Win_fence(0, win);

    std::print("rank {}: read {} from rank {}\n", rank, from_right, (rank + 1) % size);
    if (rank == 0)
        std::print("rank 0: window after the puts: {}\n", window_data);

    MPI_Win_free(&win);
    MPI_Finalize();
    return 0;
}
