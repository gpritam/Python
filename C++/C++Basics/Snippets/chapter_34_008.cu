#include <cstdio>

__global__ void square(float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * x[i];
}

int main()
{
    const int n{ 10 };
    float* x{};
    cudaMallocManaged(&x, n * sizeof(float));   // one pointer for host and device

    for (int i{ 0 }; i < n; ++i) x[i] = i;      // written by the host...

    square<<<1, 32>>>(x, n);                    // ...used by the device...
    cudaDeviceSynchronize();                    // ...wait before the host reads it again

    for (int i{ 0 }; i < n; ++i) std::printf("%g ", x[i]);
    std::printf("\n");

    cudaFree(x);
    return 0;
}
