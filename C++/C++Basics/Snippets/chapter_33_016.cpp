#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int my_count{ 2 * rank + 1 };          // ranks own 1, 3, 5, 7, ... items
    int inclusive{}, offset{ 0 };

    MPI_Scan(&my_count, &inclusive, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Exscan(&my_count, &offset, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) offset = 0;             // Exscan leaves rank 0's result undefined

    std::print("rank {}: owns {} items, global IDs {} .. {} (inclusive scan = {})\n",
                 rank, my_count, offset, offset + my_count - 1, inclusive);

    MPI_Finalize();
    return 0;
}
