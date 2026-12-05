#include <mpi.h>
#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <numeric>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank{}, size{};
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int my_count{ rank + 2 };                     // ranks hold 2, 3, 4, 5 values
    std::vector<int> data(my_count);
    int offset{ 0 };
    MPI_Exscan(&my_count, &offset, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) offset = 0;
    std::iota(data.begin(), data.end(), offset);   // global indices: the file will read 0, 1, 2, ...

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "chapter_33_output.bin", MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
    MPI_File_write_at_all(fh, static_cast<MPI_Offset>(offset) * sizeof(int), data.data(), my_count, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);

    int total{};
    MPI_Allreduce(&my_count, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    std::vector<int> everything(total);
    MPI_File_open(MPI_COMM_WORLD, "chapter_33_output.bin", MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_read_at_all(fh, 0, everything.data(), total, MPI_INT, MPI_STATUS_IGNORE);
    MPI_File_close(&fh);

    std::print("rank {} wrote {} at element offset {}\n", rank, data, offset);
    if (rank == 0) std::print("file contents read back: {}\n", everything);

    MPI_Finalize();
    return 0;
}
