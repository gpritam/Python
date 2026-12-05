#include <cstdio>
#include <vector>
#include <cstdint>

constexpr int BINS{ 64 };

__global__ void hist_global(const uint8_t* data, int n, unsigned* hist)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&hist[data[i] % BINS], 1u);
}

__global__ void hist_shared(const uint8_t* data, int n, unsigned* hist)
{
    __shared__ unsigned local[BINS];
    for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&local[data[i] % BINS], 1u);          // fast: shared memory, one block competes
    __syncthreads();

    for (int b = threadIdx.x; b < BINS; b += blockDim.x)
        atomicAdd(&hist[b], local[b]);                  // one global atomic per bin per block
}

int main()
{
    const int n{ 1 << 26 };
    std::vector<uint8_t> h(n);
    unsigned state{ 12345 };
    for (auto& v : h)                                    // skewed: small values are much more likely
    {
        state = state * 1664525u + 1013904223u;
        unsigned r = state >> 24;                        // 0..255
        v = static_cast<uint8_t>((r * r) >> 10);         // 0..63, piled up near 0
    }

    uint8_t* d_data{};
    unsigned* d_hist{};
    cudaMalloc(&d_data, n);
    cudaMalloc(&d_hist, BINS * sizeof(unsigned));
    cudaMemcpy(d_data, h.data(), n, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    std::vector<unsigned> result(BINS);

    auto run = [&](const char* name, auto kernel) {
        float ms{};
        for (int r{ 0 }; r < 2; ++r)
        {
            cudaMemset(d_hist, 0, BINS * sizeof(unsigned));
            cudaEventRecord(start);
            kernel<<<64, 256>>>(d_data, n, d_hist);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&ms, start, stop);
        }
        cudaMemcpy(result.data(), d_hist, BINS * sizeof(unsigned), cudaMemcpyDeviceToHost);
        unsigned long total{ 0 };
        for (unsigned c : result) total += c;
        std::printf("%-20s: %7.2f ms, total count %lu, bins 0..4: %u %u %u %u %u\n",
                    name, ms, total, result[0], result[1], result[2], result[3], result[4]);
    };

    run("global atomics", hist_global);
    run("shared-memory bins", hist_shared);

    cudaFree(d_data);
    cudaFree(d_hist);
    return 0;
}
