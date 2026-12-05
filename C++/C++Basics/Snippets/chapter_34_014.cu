#include <cstdio>
#include <vector>
#include <numeric>
#include <cmath>

constexpr int THREADS{ 256 };

__global__ void sum_atomic(const float* x, int n, float* total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(total, x[i]);
}

__global__ void sum_shared(const float* x, int n, float* total)
{
    __shared__ float s[THREADS];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (t < stride) s[t] += s[t + stride];
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);
}

__device__ float warp_sum(float v)
{
    for (int k = 16; k > 0; k /= 2)
        v += __shfl_down_sync(0xffffffff, v, k);   // add the value from lane (lane + k)
    return v;                                      // lane 0 holds the sum of the warp
}

__device__ float block_sum(float v)
{
    __shared__ float warp_sums[THREADS / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    v = (threadIdx.x < THREADS / 32) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    return v;                                      // thread 0 holds the sum of the block
}

__global__ void sum_shuffle(const float* x, int n, float* total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = block_sum(i < n ? x[i] : 0.0f);
    if (threadIdx.x == 0) atomicAdd(total, v);
}

__global__ void sum_gridstride(const float* x, int n, float* total)
{
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        v += x[i];                                  // many elements per thread, in a register
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAdd(total, v);
}

int main()
{
    const int n{ 1 << 24 };
    std::vector<float> h(n);
    for (int i{ 0 }; i < n; ++i) h[i] = (i % 100) * 0.01f;      // exact sum: n * 0.495
    double exact{ std::accumulate(h.begin(), h.end(), 0.0) };

    float *d_x{}, *d_total{};
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_total, sizeof(float));
    cudaMemcpy(d_x, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    int sms{};
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto run = [&](const char* name, auto kernel, int blocks) {
        float result{}, ms{};
        for (int r{ 0 }; r < 2; ++r)               // run twice: the first is a warm-up
        {
            cudaMemset(d_total, 0, sizeof(float));
            cudaEventRecord(start);
            kernel<<<blocks, THREADS>>>(d_x, n, d_total);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            cudaEventElapsedTime(&ms, start, stop);
        }
        cudaMemcpy(&result, d_total, sizeof(float), cudaMemcpyDeviceToHost);
        std::printf("%-26s: %8.3f ms  %6.2f GB/s  sum = %.6e (relative error %.1e)\n",
                    name, ms, n * sizeof(float) / (ms * 1e-3) / 1e9, result, std::abs(result - exact) / exact);
    };

    std::printf("exact sum                 :                         %.6e\n", exact);
    run("atomicAdd per element", sum_atomic, n / THREADS);
    run("shared-memory tree", sum_shared, n / THREADS);
    run("warp shuffles", sum_shuffle, n / THREADS);
    run("grid-stride + shuffles", sum_gridstride, 8 * sms);

    cudaFree(d_x);
    cudaFree(d_total);
    return 0;
}
