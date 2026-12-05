#include "general.h"
#include "generalGPU.cuh"
#include <cstdio>

constexpr int NX{ 6 }, NY{ 8 }, GHOST{ 1 };

__global__ void add(GPUArray2<int> A, GPUArray2<int> B, GPUArray2<int> C)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + C.lower2();   // last index -> threadIdx.x
    int i = blockIdx.y * blockDim.y + threadIdx.y + C.lower1();
    if (i < C.upper1() && j < C.upper2())
        C[i][j] = A[i][j] + B[i][j];                              // same syntax as on the host
}

int main()
{
    const int d1{ NX + 2 * GHOST }, d2{ NY + 2 * GHOST }, o{ GHOST };

    int **a, **b, **c;                       // host arrays, indices -GHOST .. N+GHOST-1
    allocate(a, d1, d2, o, o);
    allocate(b, d1, d2, o, o);
    allocate(c, d1, d2, o, o);
    for (int i = -o; i < d1 - o; ++i)
        for (int j = -o; j < d2 - o; ++j) { a[i][j] = 10 * i; b[i][j] = j; }

    GPUArray2<int> dA, dB, dC;               // device arrays with the same extents and offsets
    allocate_gpu(dA, d1, d2, o, o);
    allocate_gpu(dB, d1, d2, o, o);
    allocate_gpu(dC, d1, d2, o, o);
    copy_to_gpu(dA, a);
    copy_to_gpu(dB, b);

    dim3 threads(16, 16);
    dim3 blocks((d2 + 15) / 16, (d1 + 15) / 16);
    add<<<blocks, threads>>>(dA, dB, dC);
    CUDA_CHECK_KERNEL();                     // macro from generalGPU.cuh
    copy_to_cpu(c, dC);

    std::printf("c[i][j] = 10 i + j for i = %d..%d, j = %d..%d:\n", -o, d1 - o - 1, -o, d2 - o - 1);
    for (int i = -o; i < d1 - o; ++i)
    {
        for (int j = -o; j < d2 - o; ++j) std::printf("%4d", c[i][j]);
        std::printf("\n");
    }

    deallocate_gpu(dA); deallocate_gpu(dB); deallocate_gpu(dC);
    deallocate(a, d1, d2, o, o); deallocate(b, d1, d2, o, o); deallocate(c, d1, d2, o, o);
    return 0;
}
