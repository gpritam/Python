#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int next{ (rank + 1) % size };
    int previous{ (rank - 1 + size) % size };
    int token{};

    if (rank == 0)
    {
        token = 10;
        MPI_Send(&token, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
        MPI_Recv(&token, 1, MPI_INT, previous, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::print("rank 0: the token came back as {} after visiting {} ranks\n", token, size);
    }
    else
    {
        MPI_Recv(&token, 1, MPI_INT, previous, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (rank % 2 == 1) ++token;
        std::print("rank {}: got the token from rank {}, passing {} to rank {}\n", rank, previous, token, next);
        MPI_Send(&token, 1, MPI_INT, next, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
