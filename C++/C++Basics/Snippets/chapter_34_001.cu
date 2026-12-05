#include <cstdio>

int main()
{
    int count{ 0 };
    cudaGetDeviceCount(&count);
    std::printf("CUDA devices found: %d\n", count);

    int driver{}, runtime{};
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    std::printf("driver API %d.%d, runtime %d.%d\n\n", driver / 1000, (driver % 100) / 10, runtime / 1000, (runtime % 100) / 10);

    for (int d{ 0 }; d < count; ++d)
    {
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, d);

        int clock_khz{}, mem_clock_khz{}, bus_bits{};
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, d);
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, d);
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, d);

        std::printf("device %d: %s\n", d, p.name);
        std::printf("  compute capability      : %d.%d\n", p.major, p.minor);
        std::printf("  streaming multiprocs    : %d\n", p.multiProcessorCount);
        std::printf("  GPU clock               : %.0f MHz\n", clock_khz / 1e3);
        std::printf("  global memory           : %.0f MiB\n", p.totalGlobalMem / 1048576.0);
        std::printf("  peak memory bandwidth   : %.1f GB/s (%d-bit bus)\n", 2.0 * mem_clock_khz * 1e3 * bus_bits / 8 / 1e9, bus_bits);
        std::printf("  L2 cache                : %d KiB\n", p.l2CacheSize / 1024);
        std::printf("  warp size               : %d\n", p.warpSize);
        std::printf("  max threads per block   : %d\n", p.maxThreadsPerBlock);
        std::printf("  max threads per SM      : %d\n", p.maxThreadsPerMultiProcessor);
        std::printf("  shared memory per block : %zu KiB\n", p.sharedMemPerBlock / 1024);
        std::printf("  registers per block     : %d\n", p.regsPerBlock);
        std::printf("  max block dimensions    : %d x %d x %d\n", p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
        std::printf("  max grid dimensions     : %d x %d x %d\n", p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
        std::printf("  concurrent copy engines : %d\n", p.asyncEngineCount);
    }

    return 0;
}
