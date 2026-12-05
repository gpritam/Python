#include <cstdio>
#include <vector>

__global__ void saxpy(int n, float a, const float* x, float* y)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a * x[i] + y[i];
}

int main()
{
    const int n{ 1 << 20 };
    std::vector<float> x(n, 1.0f), y(n);
    float *d_x{}, *d_y{};
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_y, n * sizeof(float));
    cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    int sms{};
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);

    for (int blocks : { 1, sms, 32 * sms, (n + 255) / 256 })
    {
        for (int i{ 0 }; i < n; ++i) y[i] = 0.5f * i;
        cudaMemcpy(d_y, y.data(), n * sizeof(float), cudaMemcpyHostToDevice);

        saxpy<<<blocks, 256>>>(n, 2.0f, d_x, d_y);
        cudaMemcpy(y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost);

        int errors{ 0 };
        for (int i{ 0 }; i < n; ++i)
            if (y[i] != 2.0f + 0.5f * i) ++errors;
        std::printf("%5d blocks x 256 threads: each thread handles up to %4d elements, errors = %d\n",
                    blocks, (n + blocks * 256 - 1) / (blocks * 256), errors);
    }

    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
