#include <cstdio>

__device__ float work(float x, int steps, float c)     // a __device__ function: callable from kernels
{
    for (int k = 0; k < steps; ++k) x = x * c + 0.5f;
    return x;
}

template <bool DIVERGENT>
__global__ void branchy(float* out, int steps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool first = DIVERGENT ? (threadIdx.x % 2 == 0) : ((threadIdx.x / 32) % 2 == 0);
    float x = i * 1e-6f;
    if (first) x = work(x, steps, 0.999f);
    else       x = work(x, steps, 0.998f);
    out[i] = x;
}

int main()
{
    const int n{ 1 << 20 }, steps{ 2000 };
    float* d{};
    cudaMalloc(&d, n * sizeof(float));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto time = [&](auto kernel) {
        kernel<<<n / 256, 256>>>(d, steps);
        cudaEventRecord(start);
        kernel<<<n / 256, 256>>>(d, steps);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms{};
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    };

    float t_uniform{ time(branchy<false>) }, t_divergent{ time(branchy<true>) };
    std::printf("branch chosen per warp   (no divergence): %7.2f ms\n", t_uniform);
    std::printf("branch chosen per thread (divergence)   : %7.2f ms  (%.2fx slower)\n", t_divergent, t_divergent / t_uniform);

    cudaFree(d);
    return 0;
}
