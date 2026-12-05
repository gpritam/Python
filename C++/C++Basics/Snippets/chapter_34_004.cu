#include <cstdio>

__global__ void fill(float* x, int n, float value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = value;
}

__global__ void fill_unchecked(float* x, float value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = value;                 // no bounds check!
}

int main(int argc, char** argv)
{
    const int n{ 1000 };
    float* d_x{};
    cudaMalloc(&d_x, n * sizeof(float));

    if (argc > 1)                 // "./run bad": 4 x 256 = 1024 threads write into 1000 floats
    {
        fill_unchecked<<<4, 256>>>(d_x, 2.0f);
        std::printf("unchecked kernel, after synchronizing: %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
        cudaFree(d_x);
        return 0;
    }

    // 1. too many threads per block
    fill<<<1, 2048>>>(d_x, n, 1.0f);
    cudaError_t err{ cudaGetLastError() };
    std::printf("launch with 2048 threads/block : %s\n", cudaGetErrorString(err));

    // 2. a correct launch
    fill<<<(n + 255) / 256, 256>>>(d_x, n, 1.0f);
    std::printf("launch with  256 threads/block : %s\n", cudaGetErrorString(cudaGetLastError()));
    std::printf("after synchronizing            : %s\n", cudaGetErrorString(cudaDeviceSynchronize()));

    cudaFree(d_x);
    return 0;
}
