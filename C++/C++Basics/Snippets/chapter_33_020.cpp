#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int cols{ 3 };
    int my_row{ rank / cols }, my_col{ rank % cols };

    MPI_Comm row_comm, col_comm, even_comm;
    MPI_Comm_split(MPI_COMM_WORLD, my_row, rank, &row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, my_col, rank, &col_comm);
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2 == 0 ? 0 : MPI_UNDEFINED, rank, &even_comm);

    int row_rank{}, col_rank{}, row_sum{};
    MPI_Comm_rank(row_comm, &row_rank);
    MPI_Comm_rank(col_comm, &col_rank);
    MPI_Allreduce(&rank, &row_sum, 1, MPI_INT, MPI_SUM, row_comm);   // only within my row

    int even_rank{ -1 };
    if (even_comm != MPI_COMM_NULL) MPI_Comm_rank(even_comm, &even_rank);

    std::print("world rank {}: grid ({},{}), rank {} in row {}, rank {} in column {}, row sum {}, even-comm rank {}\n",
                 rank, my_row, my_col, row_rank, my_row, col_rank, my_col, row_sum, even_rank);

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    if (even_comm != MPI_COMM_NULL) MPI_Comm_free(&even_comm);

    MPI_Finalize();
    return 0;
}
