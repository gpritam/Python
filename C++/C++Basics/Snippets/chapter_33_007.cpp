#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <array>
#include <cmath>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int left{ (rank - 1 + size) % size }, right{ (rank + 1) % size };
    constexpr int n{ 2'000'000 };
    std::vector<double> to_left(n, rank), to_right(n, rank), from_left(n), from_right(n);

    std::array<MPI_Request, 4> requests;
    MPI_Irecv(from_left.data(),  n, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &requests[0]);
    MPI_Irecv(from_right.data(), n, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &requests[1]);
    MPI_Isend(to_right.data(),   n, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &requests[2]);
    MPI_Isend(to_left.data(),    n, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &requests[3]);

    // Useful work that doesn't touch the four buffers, checking the requests now and then
    double work{ 0.0 };
    int checks{ 0 }, done{ 0 };
    while (!done)
    {
        for (int k{ 0 }; k < 10'000; ++k) work += std::sin(k * 1e-3);
        ++checks;
        MPI_Testall(4, requests.data(), &done, MPI_STATUSES_IGNORE);
    }

    std::print("rank {}: from left {} and right {}, {} work blocks done while waiting\n",
                 rank, from_left[0], from_right[0], checks);

    MPI_Finalize();
    return 0;
}
