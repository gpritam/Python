#include <cstdio>
#include <vector>
#include <cublas_v2.h>

int main()
{
    cublasHandle_t h;
    cublasCreate(&h);

    // ---- level 1 ----
    const int n{ 5 };
    std::vector<float> x{ 1, 2, 3, 4, 5 }, y{ 10, 20, 30, 40, 50 };
    float *dx{}, *dy{};
    cudaMalloc(&dx, n * sizeof(float));
    cudaMalloc(&dy, n * sizeof(float));
    cublasSetVector(n, sizeof(float), x.data(), 1, dx, 1);     // like cudaMemcpy, with strides
    cublasSetVector(n, sizeof(float), y.data(), 1, dy, 1);

    float alpha{ 2.0f }, dot{}, norm{};
    int imax{};
    cublasSaxpy(h, n, &alpha, dx, 1, dy, 1);                   // y = 2 x + y
    cublasSdot(h, n, dx, 1, dy, 1, &dot);                      // x . y
    cublasSnrm2(h, n, dx, 1, &norm);                           // ||x||
    cublasIsamax(h, n, dy, 1, &imax);                          // 1-based index of max |y_i|
    cublasGetVector(n, sizeof(float), dy, 1, y.data(), 1);

    std::printf("y = 2x + y   : %g %g %g %g %g\n", y[0], y[1], y[2], y[3], y[4]);
    std::printf("x . y        : %g\n", dot);
    std::printf("||x||        : %.6f (sqrt(55) = 7.416198)\n", norm);
    std::printf("argmax |y|   : %d (1-based)\n", imax);

    // ---- level 2: y = A x with A = [[1 2 3], [4 5 6]] (2 x 3), stored column-major ----
    const int rows{ 2 }, cols{ 3 };
    std::vector<float> A{ 1, 4,   2, 5,   3, 6 };                // column 0, column 1, column 2
    std::vector<float> v{ 1, 1, 1 }, Av(rows);
    float *dA{}, *dv{}, *dAv{};
    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&dv, cols * sizeof(float));
    cudaMalloc(&dAv, rows * sizeof(float));
    cublasSetMatrix(rows, cols, sizeof(float), A.data(), rows, dA, rows);
    cublasSetVector(cols, sizeof(float), v.data(), 1, dv, 1);

    float one{ 1.0f }, zero{ 0.0f };
    cublasSgemv(h, CUBLAS_OP_N, rows, cols, &one, dA, rows, dv, 1, &zero, dAv, 1);
    cublasGetVector(rows, sizeof(float), dAv, 1, Av.data(), 1);
    std::printf("A (1,1,1)^T  : %g %g (row sums 6 and 15)\n", Av[0], Av[1]);

    cudaFree(dx); cudaFree(dy); cudaFree(dA); cudaFree(dv); cudaFree(dAv);
    cublasDestroy(h);
    return 0;
}
