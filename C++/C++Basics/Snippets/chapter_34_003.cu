#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

__global__ void add(const float* a, const float* b, float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // one element per thread
    if (i < n)                                        // the last block may stick out past n
        c[i] = a[i] + b[i];
}

int main()
{
    const int n{ 1'000'000 };
    const size_t bytes{ n * sizeof(float) };

    std::vector<float> a(n), b(n), c(n);
    for (int i{ 0 }; i < n; ++i) { a[i] = 1.0f * i; b[i] = 2.0f * i; }

    // 1. allocate device memory
    float *d_a{}, *d_b{}, *d_c{};
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // 2. host -> device
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // 3. launch: enough blocks of 256 threads to cover n elements
    const int threads{ 256 };
    const int blocks{ (n + threads - 1) / threads };
    add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());          // errors in the launch configuration

    // 4. device -> host (cudaMemcpy waits for the kernel to finish)
    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    // 5. free
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    int errors{ 0 };
    for (int i{ 0 }; i < n; ++i)
        if (c[i] != 3.0f * i) ++errors;

    std::printf("%d blocks x %d threads = %d threads for %d elements\n", blocks, threads, blocks * threads, n);
    std::printf("c[0] = %g, c[1] = %g, c[n-1] = %g, errors = %d\n", c[0], c[1], c[n - 1], errors);

    return 0;
}
