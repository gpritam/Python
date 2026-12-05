#include <cstdio>
#include <vector>
#include <chrono>
#include <omp.h>

__global__ void saxpy(int n, float a, const float* x, float* y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main()
{
    const int n{ 1 << 24 };
    const size_t bytes{ n * sizeof(float) };
    std::vector<float> x(n, 1.0f), y(n, 2.0f);

    float *d_x{}, *d_y{};
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_y, bytes);

    cudaEvent_t t0, t1, t2, t3;
    for (auto* e : { &t0, &t1, &t2, &t3 }) cudaEventCreate(e);

    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, d_x, d_y);       // warm-up
    cudaDeviceSynchronize();

    cudaEventRecord(t0);
    cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, y.data(), bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(t1);
    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, d_x, d_y);
    cudaEventRecord(t2);
    cudaMemcpy(y.data(), d_y, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);

    float ms_in{}, ms_kernel{}, ms_out{};
    cudaEventElapsedTime(&ms_in, t0, t1);
    cudaEventElapsedTime(&ms_kernel, t1, t2);
    cudaEventElapsedTime(&ms_out, t2, t3);

    // CPU versions
    std::vector<float> yc(n, 2.0f);
    auto c0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) yc[i] = 2.0f * x[i] + yc[i];
    auto c1 = std::chrono::steady_clock::now();
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) yc[i] = 2.0f * x[i] + yc[i];
    auto c2 = std::chrono::steady_clock::now();
    double ms_cpu1{ std::chrono::duration<double, std::milli>(c1 - c0).count() };
    double ms_cpu4{ std::chrono::duration<double, std::milli>(c2 - c1).count() };

    auto gbs = [&](double ms) { return 3.0 * bytes / (ms * 1e-3) / 1e9; };   // read x, read y, write y
    std::printf("n = %d floats (%.0f MB per array), y[0] = %g\n", n, bytes / 1e6, y[0]);
    std::printf("copy x, y to GPU : %7.2f ms  (%.1f GB/s over PCIe)\n", ms_in, 2.0 * bytes / (ms_in * 1e-3) / 1e9);
    std::printf("kernel           : %7.2f ms  (%.1f GB/s effective)\n", ms_kernel, gbs(ms_kernel));
    std::printf("copy y back      : %7.2f ms  (%.1f GB/s over PCIe)\n", ms_out, bytes / (ms_out * 1e-3) / 1e9);
    std::printf("GPU total        : %7.2f ms\n", ms_in + ms_kernel + ms_out);
    std::printf("CPU, 1 thread    : %7.2f ms  (%.1f GB/s)\n", ms_cpu1, gbs(ms_cpu1));
    std::printf("CPU, %d threads   : %7.2f ms  (%.1f GB/s)\n", omp_get_max_threads(), ms_cpu4, gbs(ms_cpu4));

    for (auto e : { t0, t1, t2, t3 }) cudaEventDestroy(e);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
