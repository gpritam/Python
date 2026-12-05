#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2)
    {
        std::print("This program needs at least 2 processes.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0)
    {
        int number{ -1 };
        std::vector<double> values{ 1.5, 2.5, 3.5, 4.5 };

        MPI_Send(&number, 1, MPI_INT, 1, 0, MPI_COMM_WORLD);                    // tag 0
        MPI_Send(values.data(), static_cast<int>(values.size()), MPI_DOUBLE, 1, 1, MPI_COMM_WORLD); // tag 1
        std::print("rank 0: sent {} and {}\n", number, values);
    }
    else if (rank == 1)
    {
        int number{};
        std::vector<double> values(4);       // the receiver must provide the space

        MPI_Recv(&number, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(values.data(), 4, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::print("rank 1: received {} and {}\n", number, values);
    }

    MPI_Finalize();
    return 0;
}
