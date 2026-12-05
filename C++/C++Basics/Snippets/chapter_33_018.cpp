#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <numeric>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    constexpr int n{ 4 };
    constexpr int triangle_size{ n * (n + 1) / 2 };

    if (rank == 0)
    {
        std::vector<int> A(n * n);
        std::iota(A.begin(), A.end(), 0);

        std::vector<int> lengths(n), displs(n);
        for (int i{ 0 }; i < n; ++i)
        {
            lengths[i] = n - i;        // row i: elements i .. n-1
            displs[i] = i * n + i;     // starting at A[i][i]
        }
        std::print("block lengths {}, displacements {}\n", lengths, displs);

        MPI_Datatype upper;
        MPI_Type_indexed(n, lengths.data(), displs.data(), MPI_INT, &upper);
        MPI_Type_commit(&upper);
        MPI_Send(A.data(), 1, upper, 1, 0, MPI_COMM_WORLD);
        MPI_Type_free(&upper);
    }
    else if (rank == 1)
    {
        std::vector<int> t(triangle_size);
        MPI_Recv(t.data(), triangle_size, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        std::print("rank 1 received the upper triangle: {}\n", t);
    }

    MPI_Finalize();
    return 0;
}
