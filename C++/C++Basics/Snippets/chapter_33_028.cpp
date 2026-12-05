#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <span>
#include <cstdint>

// ---- compile-time mapping from C++ types to MPI datatypes ----
template <typename T> inline const MPI_Datatype mpi_type = MPI_DATATYPE_NULL;   // unsupported type
template <> inline const MPI_Datatype mpi_type<int>    = MPI_INT;
template <> inline const MPI_Datatype mpi_type<long>   = MPI_LONG;
template <> inline const MPI_Datatype mpi_type<float>  = MPI_FLOAT;
template <> inline const MPI_Datatype mpi_type<double> = MPI_DOUBLE;
template <> inline const MPI_Datatype mpi_type<char>   = MPI_CHAR;

// ---- RAII: MPI_Finalize is called automatically ----
struct MpiEnvironment
{
    MpiEnvironment(int& argc, char**& argv) { MPI_Init(&argc, &argv); }
    ~MpiEnvironment() { MPI_Finalize(); }
    MpiEnvironment(const MpiEnvironment&) = delete;
    MpiEnvironment& operator=(const MpiEnvironment&) = delete;

    static int rank() { int r{}; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }
    static int size() { int s{}; MPI_Comm_size(MPI_COMM_WORLD, &s); return s; }
};

// ---- typed wrappers ----
template <typename T>
T all_reduce(T value, MPI_Op op, MPI_Comm comm = MPI_COMM_WORLD)
{
    T result{};
    MPI_Allreduce(&value, &result, 1, mpi_type<T>, op, comm);
    return result;
}

template <typename T>
void broadcast(std::span<T> data, int root = 0, MPI_Comm comm = MPI_COMM_WORLD)
{
    MPI_Bcast(data.data(), static_cast<int>(data.size()), mpi_type<T>, root, comm);
}

int main(int argc, char** argv)
{
    MpiEnvironment env{ argc, argv };
    int rank{ env.rank() }, size{ env.size() };

    std::vector<long> v(5, 0);
    if (rank == 0) v = { 10, 20, 30, 40, 50 };
    broadcast(std::span{ v });                      // count and type deduced

    long my_part{ v[rank % v.size()] };
    long total{ all_reduce(my_part, MPI_SUM) };
    double biggest{ all_reduce(1.5 * rank, MPI_MAX) };

    if (rank == 0)
        std::print("{} ranks: sum of picked values = {}, max of 1.5*rank = {}\n", size, total, biggest);

    return 0;   // ~MpiEnvironment calls MPI_Finalize
}
