#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <string>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int n{ std::stoi(argv[1]) };
    bool use_sendrecv{ std::string{ argv[2] } == "sendrecv" };
    int other{ 1 - rank };

    std::vector<double> mine(n, rank), theirs(n);

    if (use_sendrecv)
    {
        MPI_Sendrecv(mine.data(), n, MPI_DOUBLE, other, 0,
                     theirs.data(), n, MPI_DOUBLE, other, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    else
    {
        MPI_Send(mine.data(), n, MPI_DOUBLE, other, 0, MPI_COMM_WORLD);   // both ranks send first...
        MPI_Recv(theirs.data(), n, MPI_DOUBLE, other, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    if (rank == 0)
        std::print("{:>9} with {:>9} doubles: OK, rank 0 received {}\n", argv[2], n, theirs[0]);

    MPI_Finalize();
    return 0;
}
