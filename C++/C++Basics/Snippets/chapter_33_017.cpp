#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <numeric>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    constexpr int R{ 4 }, C{ 5 };

    if (rank == 0)
    {
        std::vector<int> A(R * C);                   // row-major: A[i][j] = A[i * C + j]
        std::iota(A.begin(), A.end(), 0);
        for (int i{ 0 }; i < R; ++i)
            std::print("  {}\n", std::vector<int>(A.begin() + i * C, A.begin() + (i + 1) * C));

        MPI_Datatype column;
        MPI_Type_vector(R, 1, C, MPI_INT, &column);  // R blocks of 1 int, C ints apart
        MPI_Type_commit(&column);

        MPI_Send(&A[2], 1, column, 1, 0, MPI_COMM_WORLD);   // column 2 starts at A[0][2]

        MPI_Type_free(&column);
    }
    else if (rank == 1)
    {
        std::vector<int> col(R);
        MPI_Recv(col.data(), R, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::print("rank 1 received column 2: {}\n", col);
    }

    MPI_Finalize();
    return 0;
}
