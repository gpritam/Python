#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <string>
#include <format>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank != 0)
    {
        std::string text{ std::format("rank {} says hello{}", rank, std::string(rank, '!')) };
        MPI_Send(text.data(), static_cast<int>(text.size()), MPI_CHAR, 0, 7, MPI_COMM_WORLD);
    }
    else
    {
        for (int source{ 1 }; source < size; ++source)
        {
            MPI_Status status;
            MPI_Probe(source, MPI_ANY_TAG, MPI_COMM_WORLD, &status);   // wait, but don't receive

            int length{};
            MPI_Get_count(&status, MPI_CHAR, &length);
            std::string text(length, '\0');                             // exactly the right size

            MPI_Recv(text.data(), length, MPI_CHAR, source, status.MPI_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            std::print("{:2} chars from rank {}: \"{}\"\n", length, source, text);
        }
    }

    MPI_Finalize();
    return 0;
}
