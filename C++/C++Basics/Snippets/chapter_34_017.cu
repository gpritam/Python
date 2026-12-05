#include <cstdio>
#include <vector>
#include <cmath>

__global__ void heavy(float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float v = x[i];
        for (int k = 0; k < 40; ++k) v = sinf(v) + 0.5f;
        x[i] = v;
    }
}

int main()
{
    const int n{ 1 << 24 };
    const size_t bytes{ n * sizeof(float) };
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    auto elapsed = [&] { float ms{}; cudaEventSynchronize(stop); cudaEventElapsedTime(&ms, start, stop); return ms; };

    float* d{};
    cudaMalloc(&d, bytes);
    std::vector<float> pageable(n, 1.0f);
    float* pinned{};
    cudaMallocHost(&pinned, bytes);                  // page-locked host memory
    for (int i{ 0 }; i < n; ++i) pinned[i] = 1.0f;

    // 1. bandwidth: pageable vs pinned
    for (int rep{ 0 }; rep < 2; ++rep)               // first round is a warm-up
    {
        cudaEventRecord(start);
        cudaMemcpy(d, pageable.data(), bytes, cudaMemcpyHostToDevice);
        cudaEventRecord(stop);
        float ms_pageable{ elapsed() };
        cudaEventRecord(start);
        cudaMemcpy(d, pinned, bytes, cudaMemcpyHostToDevice);
        cudaEventRecord(stop);
        float ms_pinned{ elapsed() };
        if (rep == 1)
            std::printf("host -> device, 64 MB: pageable %.1f ms (%.2f GB/s), pinned %.1f ms (%.2f GB/s)\n",
                        ms_pageable, bytes / (ms_pageable * 1e-3) / 1e9, ms_pinned, bytes / (ms_pinned * 1e-3) / 1e9);
    }

    // 2. one stream: copy in, compute, copy out, one after another
    cudaEventRecord(start);
    cudaMemcpy(d, pinned, bytes, cudaMemcpyHostToDevice);
    heavy<<<(n + 255) / 256, 256>>>(d, n);
    cudaMemcpy(pinned, d, bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(stop);
    float ms_serial{ elapsed() };
    float check_serial{ pinned[n - 1] };

    // 3. 8 chunks in 4 streams: copies of one chunk overlap with kernels of others
    for (int i{ 0 }; i < n; ++i) pinned[i] = 1.0f;
    const int streams_n{ 4 }, chunks{ 8 }, chunk{ n / chunks };
    std::vector<cudaStream_t> streams(streams_n);
    for (auto& s : streams) cudaStreamCreate(&s);

    cudaEventRecord(start);
    for (int c{ 0 }; c < chunks; ++c)
    {
        cudaStream_t s{ streams[c % streams_n] };
        float* h_part{ pinned + size_t(c) * chunk };
        float* d_part{ d + size_t(c) * chunk };
        cudaMemcpyAsync(d_part, h_part, chunk * sizeof(float), cudaMemcpyHostToDevice, s);
        heavy<<<(chunk + 255) / 256, 256, 0, s>>>(d_part, chunk);
        cudaMemcpyAsync(h_part, d_part, chunk * sizeof(float), cudaMemcpyDeviceToHost, s);
    }
    cudaEventRecord(stop);                          // recorded in the default stream: waits for all streams
    float ms_streams{ elapsed() };

    std::printf("copy in + kernel + copy out, 1 stream  : %.1f ms\n", ms_serial);
    std::printf("same work, 8 chunks in %d streams       : %.1f ms  (%.2fx faster)\n", streams_n, ms_streams, ms_serial / ms_streams);
    std::printf("results agree: %s\n", pinned[n - 1] == check_serial ? "yes" : "no");

    for (auto s : streams) cudaStreamDestroy(s);
    cudaFreeHost(pinned);
    cudaFree(d);
    return 0;
}
