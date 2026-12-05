#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (rank == 0)
        std::print("{:>10}  {:>12}  {:>14}\n", "bytes", "one-way (us)", "bandwidth (GB/s)");

    for (int bytes{ 1 }; bytes <= (1 << 24); bytes *= 4)
    {
        std::vector<char> buffer(bytes);
        int reps{ bytes < 65536 ? 10'000 : 200 };

        MPI_Barrier(MPI_COMM_WORLD);
        double start{ MPI_Wtime() };
        for (int r{ 0 }; r < reps; ++r)
        {
            if (rank == 0)
            {
                MPI_Send(buffer.data(), bytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buffer.data(), bytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            else if (rank == 1)
            {
                MPI_Recv(buffer.data(), bytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buffer.data(), bytes, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
            }
        }
        double one_way{ (MPI_Wtime() - start) / (2.0 * reps) };

        if (rank == 0)
            std::print("{:>10}  {:>12.3f}  {:>14.3f}\n", bytes, one_way * 1e6, bytes / one_way / 1e9);
    }

    MPI_Finalize();
    return 0;
}
