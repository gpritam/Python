#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <string>

std::string show(int r) { return r == MPI_PROC_NULL ? "-" : std::to_string(r); }

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int size{};
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int dims[2]{ 0, 0 };                     // 0 = let MPI choose
    MPI_Dims_create(size, 2, dims);
    int periods[2]{ 0, 1 };                  // rows: fixed edges; columns: wrap around

    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);

    int rank{}, coords[2]{};
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);

    int up{}, down{}, left{}, right{};
    MPI_Cart_shift(cart, 0, 1, &up, &down);      // along dimension 0 (rows)
    MPI_Cart_shift(cart, 1, 1, &left, &right);   // along dimension 1 (columns, periodic)

    if (rank == 0) std::print("grid {} x {}, periodic in the second dimension\n", dims[0], dims[1]);
    std::print("rank {} at ({},{}): up {:>2}, down {:>2}, left {:>2}, right {:>2}\n",
                 rank, coords[0], coords[1], show(up), show(down), show(left), show(right));

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
