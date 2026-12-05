#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <algorithm>

void linear_bcast(std::vector<double>& data, int root, MPI_Comm comm)
{
    int rank{}, size{};
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int n{ static_cast<int>(data.size()) };

    if (rank == root)
    {
        for (int r{ 0 }; r < size; ++r)
            if (r != root) MPI_Send(data.data(), n, MPI_DOUBLE, r, 0, comm);
    }
    else
        MPI_Recv(data.data(), n, MPI_DOUBLE, root, 0, comm, MPI_STATUS_IGNORE);
}

// Binomial tree with root 0: in each step, every rank that has the data sends it 'step' ranks ahead
void tree_bcast(std::vector<double>& data, MPI_Comm comm)
{
    int rank{}, size{};
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int n{ static_cast<int>(data.size()) };

    for (int step{ 1 }; step < size; step *= 2)
    {
        if (rank < step && rank + step < size)
            MPI_Send(data.data(), n, MPI_DOUBLE, rank + step, 0, comm);
        else if (rank >= step && rank < 2 * step)
            MPI_Recv(data.data(), n, MPI_DOUBLE, rank - step, 0, comm, MPI_STATUS_IGNORE);
    }
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int n{ 1'000'000 };     // 8 MB
    constexpr int reps{ 20 };
    std::vector<double> data(n);

    auto time_it = [&](const char* name, auto&& bcast) {
        std::fill(data.begin(), data.end(), rank == 0 ? 3.14 : 0.0);
        MPI_Barrier(MPI_COMM_WORLD);
        double start{ MPI_Wtime() };
        for (int r{ 0 }; r < reps; ++r) bcast();
        MPI_Barrier(MPI_COMM_WORLD);
        double t{ (MPI_Wtime() - start) / reps };

        int ok{ data[n - 1] == 3.14 }, all_ok{};   // check: logical AND over all ranks (MPI_Reduce, see below)
        MPI_Reduce(&ok, &all_ok, 1, MPI_INT, MPI_LAND, 0, MPI_COMM_WORLD);
        if (rank == 0)
            std::print("{:<12}: {:7.3f} ms per broadcast, everyone has the data: {}\n", name, t * 1e3, all_ok == 1);
    };

    if (rank == 0) std::print("{} processes, {} MB\n", size, n * sizeof(double) / 1'000'000);
    time_it("linear", [&] { linear_bcast(data, 0, MPI_COMM_WORLD); });
    time_it("tree", [&] { tree_bcast(data, MPI_COMM_WORLD); });
    time_it("MPI_Bcast", [&] { MPI_Bcast(data.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD); });

    MPI_Finalize();
    return 0;
}
