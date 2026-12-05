#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <numeric>
#include <algorithm>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    constexpr int N{ 1200 };

    // Balanced split of the rows; counts and displacements in elements (rows * N)
    std::vector<int> rows(size), counts(size), displs(size);
    for (int r{ 0 }; r < size; ++r)
    {
        rows[r] = N / size + (r < N % size ? 1 : 0);
        counts[r] = rows[r] * N;
    }
    std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);

    std::vector<double> A, C, B(N * N);
    if (rank == 0)
    {
        A.resize(N * N);
        C.resize(N * N);
        for (int i{ 0 }; i < N * N; ++i) { A[i] = (i % 7) * 0.5; B[i] = (i % 5) * 0.25; }
    }
    std::vector<double> my_A(counts[rank]), my_C(counts[rank], 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0{ MPI_Wtime() };

    MPI_Scatterv(A.data(), counts.data(), displs.data(), MPI_DOUBLE,
                 my_A.data(), counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(B.data(), N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t1{ MPI_Wtime() };

    constexpr int KB{ 128 }, JB{ 256 };      // a 128 x 256 block of B (256 KB) stays in the cache
    for (int kk = 0; kk < N; kk += KB)
        for (int jj = 0; jj < N; jj += JB)
            for (int i = 0; i < rows[rank]; ++i)
                for (int k = kk; k < std::min(kk + KB, N); ++k)
                {
                    double a{ my_A[i * N + k] };
                    for (int j = jj; j < std::min(jj + JB, N); ++j) my_C[i * N + j] += a * B[k * N + j];
                }
    double t2{ MPI_Wtime() };

    MPI_Gatherv(my_C.data(), counts[rank], MPI_DOUBLE,
                C.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t3{ MPI_Wtime() };

    // the slowest rank decides: take the maximum of each phase
    double phases[2]{ (t1 - t0) + (t3 - t2), t2 - t1 }, worst[2]{};
    MPI_Reduce(phases, worst, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
        std::print("{} {:.4f} comm={:.3f}s compute={:.3f}s checksum={:.0f}\n",
                     size, t3 - t0, worst[0], worst[1], std::accumulate(C.begin(), C.end(), 0.0));

    MPI_Finalize();
    return 0;
}
