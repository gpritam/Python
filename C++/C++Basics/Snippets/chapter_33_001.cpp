#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <string_view>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char host[MPI_MAX_PROCESSOR_NAME];
    int length{};
    MPI_Get_processor_name(host, &length);

    if (rank == 0)
    {
        int version{}, subversion{};
        MPI_Get_version(&version, &subversion);
        char library[MPI_MAX_LIBRARY_VERSION_STRING];
        MPI_Get_library_version(library, &length);
        std::string_view lib{ library };
        std::print("MPI standard {}.{}, library: {}\n", version, subversion, lib.substr(0, lib.find('\n')));
    }

    std::print("Hello from rank {} of {} on host {}\n", rank, size, std::string_view{ host });

    MPI_Finalize();
    return 0;
}
