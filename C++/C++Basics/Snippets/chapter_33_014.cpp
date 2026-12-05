#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <cmath>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Each rank holds part of a vector: here 3 values per rank
    std::vector<double> x{ std::sin(rank + 1.0), std::cos(rank + 1.0), 0.5 * rank };

    // 1. Reduce: global sum on rank 0
    double local_sum{ x[0] + x[1] + x[2] }, total{};
    MPI_Reduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0) std::print("Reduce   : sum of all elements = {:.6f}\n", total);

    // 2. Allreduce: every rank gets the 2-norm, e.g. to normalize its own part
    double local_sq{ x[0] * x[0] + x[1] * x[1] + x[2] * x[2] }, norm_sq{};
    MPI_Allreduce(&local_sq, &norm_sq, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    std::print("Allreduce: rank {} knows the norm = {:.6f}\n", rank, std::sqrt(norm_sq));

    // 3. Element-wise reduction of arrays, in place
    std::vector<int> histogram{ rank, 1, 10 * rank };
    MPI_Allreduce(MPI_IN_PLACE, histogram.data(), 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::print("In place : element-wise sums = {}\n", histogram);

    // 4. MAXLOC: the largest value and which rank holds it
    struct { double value; int rank; } local{ x[0], rank }, best{};
    MPI_Reduce(&local, &best, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    if (rank == 0) std::print("MAXLOC   : largest sin(rank+1) = {:.6f} on rank {}\n", best.value, best.rank);

    MPI_Finalize();
    return 0;
}
