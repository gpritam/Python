#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include <random>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <thrust/count.h>
#include <thrust/sequence.h>
#include <thrust/functional.h>

int main()
{
    const int n{ 1 << 24 };
    std::vector<unsigned> h(n);
    std::mt19937 rng{ 42 };
    for (auto& v : h) v = rng();

    // CPU sort
    std::vector<unsigned> cpu{ h };
    auto c0 = std::chrono::steady_clock::now();
    std::sort(cpu.begin(), cpu.end());
    double ms_cpu{ std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() };

    // GPU sort: copy to the device, sort, copy back
    thrust::device_vector<unsigned> d{ h.begin(), h.end() };
    thrust::sort(d.begin(), d.end());                      // warm-up run
    d.assign(h.begin(), h.end());
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    thrust::sort(d.begin(), d.end());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_gpu{};
    cudaEventElapsedTime(&ms_gpu, start, stop);

    std::vector<unsigned> back(n);
    thrust::copy(d.begin(), d.end(), back.begin());
    std::printf("sort %d keys: std::sort %.0f ms, thrust::sort %.0f ms (%.1fx), same result: %s\n",
                n, ms_cpu, ms_gpu, ms_cpu / ms_gpu, back == cpu ? "yes" : "no");

    // transform_reduce: sum of squares of 1..1000, with a __device__ lambda
    thrust::device_vector<double> x(1000);
    thrust::sequence(x.begin(), x.end(), 1.0);
    double sum_sq{ thrust::transform_reduce(x.begin(), x.end(),
                                            [] __device__ (double v) { return v * v; },
                                            0.0, thrust::plus<double>()) };
    std::printf("sum of squares 1..1000 = %.0f (exact 333833500)\n", sum_sq);

    // count_if: how many sorted keys are below 2^31?
    long below{ thrust::count_if(d.begin(), d.end(), [] __device__ (unsigned v) { return v < (1u << 31); }) };
    std::printf("keys below 2^31: %ld of %d (%.2f%%)\n", below, n, 100.0 * below / n);

    return 0;
}
