#include <cstdio>

__global__ void strided_copy(const float* in, float* out, int n, int stride)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[(static_cast<long>(i) * stride) % n];
}

int main()
{
    const int n{ 1 << 24 };
    float *d_in{}, *d_out{};
    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_out, n * sizeof(float));
    cudaMemset(d_in, 0, n * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int stride : { 1, 2, 4, 8, 16, 32 })
    {
        strided_copy<<<n / 256, 256>>>(d_in, d_out, n, stride);   // warm-up
        cudaEventRecord(start);
        for (int r{ 0 }; r < 10; ++r)
            strided_copy<<<n / 256, 256>>>(d_in, d_out, n, stride);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms{};
        cudaEventElapsedTime(&ms, start, stop);
        ms /= 10;
        std::printf("stride %2d: %6.2f ms, useful bandwidth %5.2f GB/s\n", stride, ms, 2.0 * n * sizeof(float) / (ms * 1e-3) / 1e9);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
