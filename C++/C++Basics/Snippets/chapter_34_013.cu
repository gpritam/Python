#include <cstdio>

__global__ void scale(const float* in, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 2.0f * in[i];
}

int main()
{
    const int n{ 1 << 24 };
    float *d_in{}, *d_out{};
    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_out, n * sizeof(float));
    cudaMemset(d_in, 0, n * sizeof(float));

    int min_grid{}, suggested{};
    cudaOccupancyMaxPotentialBlockSize(&min_grid, &suggested, scale, 0, 0);
    int max_threads_sm{};
    cudaDeviceGetAttribute(&max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0);
    std::printf("suggested block size: %d\n", suggested);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int threads : { 16, 32, 64, 128, 256, 512, 1024 })
    {
        int blocks_per_sm{};
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, scale, threads, 0);
        double occupancy{ 100.0 * blocks_per_sm * threads / max_threads_sm };

        int blocks{ (n + threads - 1) / threads };
        scale<<<blocks, threads>>>(d_in, d_out, n);
        cudaEventRecord(start);
        for (int r{ 0 }; r < 10; ++r) scale<<<blocks, threads>>>(d_in, d_out, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms{};
        cudaEventElapsedTime(&ms, start, stop);
        ms /= 10;
        std::printf("block size %4d: occupancy %5.1f%%, %6.2f ms, %5.2f GB/s\n",
                    threads, occupancy, ms, 2.0 * n * sizeof(float) / (ms * 1e-3) / 1e9);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
