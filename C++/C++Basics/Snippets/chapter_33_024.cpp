#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>
#include <algorithm>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int size{};
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int N{ 1024 };              // interior points per direction
    constexpr int iterations{ 1000 };

    // 1D process grid along the rows
    int dims[1]{ size }, periods[1]{ 0 };
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 1, dims, periods, 0, &cart);
    int rank{}, up{}, down{};
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_shift(cart, 0, 1, &up, &down);

    // my rows: balanced split; plus one ghost row above and below
    int my_rows{ N / size + (rank < N % size ? 1 : 0) };
    const int W{ N + 2 };                 // row width including the left/right boundary columns
    std::vector<double> T((my_rows + 2) * W, 0.0), T_new(T);
    auto at = [W](std::vector<double>& v, int i, int j) -> double& { return v[i * W + j]; };

    if (rank == 0)                        // the hot top edge lives in rank 0's upper ghost row
        for (int j{ 0 }; j < W; ++j) at(T, 0, j) = at(T_new, 0, j) = 100.0;

    MPI_Barrier(cart);
    double start{ MPI_Wtime() }, comm_time{ 0.0 }, change{ 0.0 };

    for (int it{ 0 }; it < iterations; ++it)
    {
        double c0{ MPI_Wtime() };
        // halo exchange: send my first row up, receive my bottom ghost row from below; and vice versa
        MPI_Sendrecv(&at(T, 1, 0), W, MPI_DOUBLE, up, 0,
                     &at(T, my_rows + 1, 0), W, MPI_DOUBLE, down, 0, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&at(T, my_rows, 0), W, MPI_DOUBLE, down, 1,
                     &at(T, 0, 0), W, MPI_DOUBLE, up, 1, cart, MPI_STATUS_IGNORE);
        comm_time += MPI_Wtime() - c0;

        double local_change{ 0.0 };
        for (int i = 1; i <= my_rows; ++i)
            for (int j = 1; j <= N; ++j)
            {
                double v{ 0.25 * (at(T, i - 1, j) + at(T, i + 1, j) + at(T, i, j - 1) + at(T, i, j + 1)) };
                local_change = std::max(local_change, std::abs(v - at(T, i, j)));
                at(T_new, i, j) = v;
            }
        std::swap(T, T_new);

        if (it % 100 == 99)               // convergence check: largest change on any rank
        {
            double c1{ MPI_Wtime() };
            MPI_Allreduce(&local_change, &change, 1, MPI_DOUBLE, MPI_MAX, cart);
            comm_time += MPI_Wtime() - c1;
        }
    }
    double elapsed{ MPI_Wtime() - start };

    // the probe point (row 8, middle column) belongs to rank 0, since every rank has at least 256 rows
    double probe{ rank == 0 ? at(T, 8, N / 2) : 0.0 };

    double max_comm{};
    MPI_Reduce(&comm_time, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    if (rank == 0)
        std::print("{} {:.4f} comm={:.1f}% T(8,N/2)={:.10f} last_change={:.2e}\n",
                     size, elapsed, 100.0 * max_comm / elapsed, probe, change);

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
