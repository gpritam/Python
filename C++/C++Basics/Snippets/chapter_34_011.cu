#include <cstdio>
#include <vector>

constexpr int TILE{ 32 }, ROWS{ 8 };     // a block of 32 x 8 threads moves a 32 x 32 tile

__global__ void copy(const float* in, float* out, int n)
{
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int k = 0; k < TILE; k += ROWS)
        out[(y + k) * n + x] = in[(y + k) * n + x];
}

__global__ void transpose_naive(const float* in, float* out, int n)
{
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int k = 0; k < TILE; k += ROWS)
        out[x * n + (y + k)] = in[(y + k) * n + x];          // writes are strided
}

template <int PAD>
__global__ void transpose_shared(const float* in, float* out, int n)
{
    __shared__ float tile[TILE][TILE + PAD];
    int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
    for (int k = 0; k < TILE; k += ROWS)
        tile[threadIdx.y + k][threadIdx.x] = in[(y + k) * n + x];   // coalesced read

    __syncthreads();                                                 // the whole tile is loaded

    x = blockIdx.y * TILE + threadIdx.x;                             // swap the block indices
    y = blockIdx.x * TILE + threadIdx.y;
    for (int k = 0; k < TILE; k += ROWS)
        out[(y + k) * n + x] = tile[threadIdx.x][threadIdx.y + k];   // coalesced write
}

int main()
{
    const int n{ 4096 };
    const size_t bytes{ size_t(n) * n * sizeof(float) };
    std::vector<float> h(size_t(n) * n), t(size_t(n) * n);
    for (size_t i{ 0 }; i < h.size(); ++i) h[i] = static_cast<float>(i % 1000);

    float *d_in{}, *d_out{};
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);
    cudaMemcpy(d_in, h.data(), bytes, cudaMemcpyHostToDevice);

    dim3 blocks(n / TILE, n / TILE), threads(TILE, ROWS);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto run = [&](const char* name, auto kernel, bool check) {
        kernel<<<blocks, threads>>>(d_in, d_out, n);                 // warm-up
        cudaEventRecord(start);
        for (int r{ 0 }; r < 10; ++r) kernel<<<blocks, threads>>>(d_in, d_out, n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms{};
        cudaEventElapsedTime(&ms, start, stop);
        ms /= 10;

        const char* status{ "" };
        if (check)
        {
            cudaMemcpy(t.data(), d_out, bytes, cudaMemcpyDeviceToHost);
            bool ok{ true };
            for (int i{ 0 }; i < n && ok; i += 7)
                for (int j{ 0 }; j < n; j += 13)
                    if (t[size_t(j) * n + i] != h[size_t(i) * n + j]) { ok = false; break; }
            status = ok ? "correct" : "WRONG";
        }
        std::printf("%-24s: %6.2f ms, %5.2f GB/s  %s\n", name, ms, 2.0 * bytes / (ms * 1e-3) / 1e9, status);
    };

    run("copy (upper limit)", copy, false);
    run("naive transpose", transpose_naive, true);
    run("shared memory", transpose_shared<0>, true);
    run("shared memory, padded", transpose_shared<1>, true);

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
