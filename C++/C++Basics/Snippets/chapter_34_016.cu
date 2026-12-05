#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cublas_v2.h>

constexpr int TILE{ 32 }, RTILE{ 4 };

__global__ void matmul_naive(const float* A, const float* B, float* C, int n)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n)
    {
        float acc = 0.0f;
        for (int k = 0; k < n; ++k) acc += A[row * n + k] * B[k * n + col];
        C[row * n + col] = acc;
    }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.0f;
    for (int t = 0; t < (n + TILE - 1) / TILE; ++t)
    {
        int a_col = t * TILE + tx, b_row = t * TILE + ty;
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();                       // tile complete
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                       // done with this tile
    }
    if (row < n && col < n) C[row * n + col] = acc;
}

__global__ void matmul_tiled_reg(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int STEP = TILE / RTILE;             // block of 32 x 8 threads, 4 outputs each
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx, row0 = blockIdx.y * TILE + ty;
    float acc[RTILE] = {};
    for (int t = 0; t < (n + TILE - 1) / TILE; ++t)
    {
        #pragma unroll
        for (int r = 0; r < RTILE; ++r)
        {
            int sr = ty + r * STEP, a_row = blockIdx.y * TILE + sr, a_col = t * TILE + tx, b_row = t * TILE + sr;
            As[sr][tx] = (a_row < n && a_col < n) ? A[a_row * n + a_col] : 0.0f;
            Bs[sr][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
        {
            float b = Bs[k][tx];               // one shared-memory read, used RTILE times
            #pragma unroll
            for (int r = 0; r < RTILE; ++r) acc[r] += As[ty + r * STEP][k] * b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < RTILE; ++r)
        if (row0 + r * STEP < n && col < n) C[(row0 + r * STEP) * n + col] = acc[r];
}

void matmul_cpu(const float* A, const float* B, float* C, int n)   // cache-blocked, OpenMP
{
    std::fill(C, C + size_t(n) * n, 0.0f);
    constexpr int KB{ 128 }, JB{ 256 };
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int kk = 0; kk < n; kk += KB)
            for (int jj = 0; jj < n; jj += JB)
                for (int k = kk; k < std::min(kk + KB, n); ++k)
                {
                    float a = A[size_t(i) * n + k];
                    for (int j = jj; j < std::min(jj + JB, n); ++j) C[size_t(i) * n + j] += a * B[size_t(k) * n + j];
                }
}

int main()
{
    const int n{ 1024 };
    const size_t bytes{ size_t(n) * n * sizeof(float) };
    const double gflop{ 2.0 * n * n * n / 1e9 };
    std::vector<float> A(size_t(n) * n), B(size_t(n) * n), C(size_t(n) * n), ref(size_t(n) * n);
    for (size_t i{ 0 }; i < A.size(); ++i) { A[i] = ((i * 7) % 11) * 0.1f; B[i] = ((i * 3) % 13) * 0.1f; }

    float *dA{}, *dB{}, *dC{};
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha{ 1.0f }, beta{ 0.0f };
    auto cublas = [&] {   // row-major C = A B  <=>  column-major C^T = B^T A^T
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dB, n, dA, n, &beta, dC, n);
    };

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    auto time_gpu = [&](const char* name, auto launch) {
        launch();                                              // warm-up
        cudaEventRecord(start);
        for (int r{ 0 }; r < 5; ++r) launch();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms{};
        cudaEventElapsedTime(&ms, start, stop);
        ms /= 5;
        cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);
        return ms;
    };

    // reference result from cuBLAS
    float ms_cublas{ time_gpu("cuBLAS", cublas) };
    ref = C;
    auto max_rel_diff = [&] {
        double worst{ 0 };
        for (size_t i{ 0 }; i < C.size(); ++i) worst = std::max(worst, double(std::abs(C[i] - ref[i]) / std::abs(ref[i])));
        return worst;
    };

    auto c0 = std::chrono::steady_clock::now();
    matmul_cpu(A.data(), B.data(), C.data(), n);
    double ms_cpu{ std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() };
    std::printf("%-26s: %8.1f ms  %6.1f GFLOP/s  max rel. diff %.1e\n", "CPU, blocked, OpenMP", ms_cpu, gflop / (ms_cpu * 1e-3), max_rel_diff());

    dim3 t16(16, 16), g16((n + 15) / 16, (n + 15) / 16);
    dim3 t32(TILE, TILE), g32((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    dim3 treg(TILE, TILE / RTILE);
    struct { const char* name; float ms; } results[] = {
        { "GPU naive", time_gpu("", [&] { matmul_naive<<<g16, t16>>>(dA, dB, dC, n); }) },
        { "GPU shared-memory tiles", time_gpu("", [&] { matmul_tiled<<<g32, t32>>>(dA, dB, dC, n); }) },
        { "GPU tiles + registers", time_gpu("", [&] { matmul_tiled_reg<<<g32, treg>>>(dA, dB, dC, n); }) },
    };
    for (auto& r : results)
    {
        std::printf("%-26s: %8.1f ms  %6.1f GFLOP/s  speedup vs CPU %5.1fx\n", r.name, r.ms, gflop / (r.ms * 1e-3), ms_cpu / r.ms);
    }
    std::printf("%-26s: %8.1f ms  %6.1f GFLOP/s  speedup vs CPU %5.1fx\n", "GPU cuBLAS (cublasSgemm)", ms_cublas, gflop / (ms_cublas * 1e-3), ms_cpu / ms_cublas);

    cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost);
    std::printf("last kernel vs cuBLAS: max rel. diff %.1e\n", max_rel_diff());

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
