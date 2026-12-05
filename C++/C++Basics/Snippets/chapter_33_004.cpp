#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <span>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int max_count{ 10 };

    if (rank != 0)
    {
        std::vector<int> data(rank * 2, rank);          // rank r sends 2r copies of r
        MPI_Send(data.data(), static_cast<int>(data.size()), MPI_INT, 0, rank, MPI_COMM_WORLD);
    }
    else
    {
        std::vector<int> buffer(max_count, -1);
        for (int i{ 1 }; i < size; ++i)
        {
            MPI_Status status;
            MPI_Recv(buffer.data(), max_count, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            int count{};
            MPI_Get_count(&status, MPI_INT, &count);
            std::print("got {} ints from rank {} with tag {}: {}\n",
                         count, status.MPI_SOURCE, status.MPI_TAG, std::span{ buffer.data(), static_cast<std::size_t>(count) });
        }
    }

    MPI_Finalize();
    return 0;
}
