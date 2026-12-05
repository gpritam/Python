#include <cstdio>
#include <vector>

__global__ void label(float* m, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols)
        m[row * cols + col] = row + 0.1f * col;      // row-major: element (row, col)
}

int main()
{
    const int rows{ 5 }, cols{ 7 };
    std::vector<float> h(rows * cols);
    float* d{};
    cudaMalloc(&d, h.size() * sizeof(float));

    dim3 threads(4, 4);
    dim3 blocks((cols + threads.x - 1) / threads.x, (rows + threads.y - 1) / threads.y);
    label<<<blocks, threads>>>(d, rows, cols);

    cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    std::printf("grid %u x %u blocks of %u x %u threads = %u threads for %d elements\n",
                blocks.x, blocks.y, threads.x, threads.y, blocks.x * blocks.y * threads.x * threads.y, rows * cols);
    for (int r{ 0 }; r < rows; ++r)
    {
        for (int c{ 0 }; c < cols; ++c) std::printf("%5.1f", h[r * cols + c]);
        std::printf("\n");
    }

    cudaFree(d);
    return 0;
}
