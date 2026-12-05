#include <cstdio>

__global__ void hello()
{
    printf("Hello from thread %d of block %d (blockDim = %d, gridDim = %d)\n",
           threadIdx.x, blockIdx.x, blockDim.x, gridDim.x);
}

int main()
{
    hello<<<2, 4>>>();              // 2 blocks x 4 threads = 8 threads
    std::printf("the host continues right after the launch\n");

    cudaDeviceSynchronize();        // wait for the GPU to finish
    std::printf("the kernel has finished\n");

    return 0;
}
