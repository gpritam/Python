#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <string>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::string before(size, ' '), after(size, ' ');
    for (int j{ 0 }; j < size; ++j)
        before[j] = static_cast<char>('a' + rank * size + j);

    MPI_Alltoall(before.data(), 1, MPI_CHAR, after.data(), 1, MPI_CHAR, MPI_COMM_WORLD);

    std::print("rank {}: before {}  after {}\n", rank, before, after);

    MPI_Finalize();
    return 0;
}
