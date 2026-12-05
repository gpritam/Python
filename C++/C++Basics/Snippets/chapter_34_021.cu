#include <cstdio>
#include <vector>
#include <cmath>
#include <numeric>
#include <curand.h>
#include <curand_kernel.h>

__global__ void monte_carlo_pi(unsigned long long seed, int per_thread, unsigned long long* hits)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, id, 0, &state);           // independent subsequence per thread
    unsigned long long inside = 0;
    for (int k = 0; k < per_thread; ++k)
    {
        float x = curand_uniform(&state), y = curand_uniform(&state);
        if (x * x + y * y <= 1.0f) ++inside;
    }
    atomicAdd(hits, inside);
}

int main()
{
    // ---- host API: 10 million normal numbers with mean 5 and standard deviation 2 ----
    const int n{ 10'000'000 };
    float* d{};
    cudaMalloc(&d, n * sizeof(float));
    curandGenerator_t gen;
    curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_PHILOX4_32_10);
    curandSetPseudoRandomGeneratorSeed(gen, 2024);
    curandGenerateNormal(gen, d, n, 5.0f, 2.0f);

    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    double mean{ std::accumulate(h.begin(), h.end(), 0.0) / n }, var{ 0 };
    for (float v : h) var += (v - mean) * (v - mean);
    std::printf("normal(5, 2): mean %.4f, standard deviation %.4f, first values %.3f %.3f %.3f\n",
                mean, std::sqrt(var / n), h[0], h[1], h[2]);

    // ---- device API: Monte Carlo pi ----
    const int blocks{ 64 }, threads{ 256 }, per_thread{ 10'000 };
    unsigned long long* d_hits{};
    cudaMalloc(&d_hits, sizeof(unsigned long long));
    cudaMemset(d_hits, 0, sizeof(unsigned long long));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    monte_carlo_pi<<<blocks, threads>>>(1234ULL, per_thread, d_hits);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms{};
    cudaEventElapsedTime(&ms, start, stop);

    unsigned long long hits{};
    cudaMemcpy(&hits, d_hits, sizeof(hits), cudaMemcpyDeviceToHost);
    double samples{ double(blocks) * threads * per_thread };
    std::printf("pi ~ %.6f from %.0f million points in %.1f ms (%.0f million points/s)\n",
                4.0 * hits / samples, samples / 1e6, ms, samples / (ms * 1e-3) / 1e6);

    curandDestroyGenerator(gen);
    cudaFree(d); cudaFree(d_hits);
    return 0;
}
