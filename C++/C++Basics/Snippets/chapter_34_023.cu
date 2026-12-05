#include <cstdio>
#include <vector>
#include <cusolverDn.h>

int main()
{
    cusolverDnHandle_t h;
    cusolverDnCreate(&h);
    int* d_info{};
    cudaMalloc(&d_info, sizeof(int));

    // ---- 1. LU solve of A x = b; A = [[4 1 2], [1 5 3], [2 3 6]] stored column-major ----
    const int n{ 3 };
    std::vector<float> A{ 4, 1, 2,   1, 5, 3,   2, 3, 6 };      // (symmetric, so the same either way)
    std::vector<float> b{ 7, 9, 11 };                           // exact solution x = (1, 1, 1)
    float *dA{}, *db{}, *work{};
    int* d_pivot{};
    cudaMalloc(&dA, A.size() * sizeof(float));
    cudaMalloc(&db, n * sizeof(float));
    cudaMalloc(&d_pivot, n * sizeof(int));
    cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    int lwork{};
    cusolverDnSgetrf_bufferSize(h, n, n, dA, n, &lwork);
    cudaMalloc(&work, lwork * sizeof(float));
    cusolverDnSgetrf(h, n, n, dA, n, work, d_pivot, d_info);                 // A = P L U, in place
    cusolverDnSgetrs(h, CUBLAS_OP_N, n, 1, dA, n, d_pivot, db, n, d_info);   // b <- A^{-1} b

    int info{};
    cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<float> x(n);
    cudaMemcpy(x.data(), db, n * sizeof(float), cudaMemcpyDeviceToHost);
    std::printf("LU solve: info = %d, x = (%.6f, %.6f, %.6f)\n", info, x[0], x[1], x[2]);

    // ---- 2. eigenvalues and eigenvectors of tridiag(-1, 2, -1) ----
    std::vector<float> S{ 2, -1, 0,   -1, 2, -1,   0, -1, 2 };
    std::vector<float> eig(n);
    float *dS{}, *d_eig{}, *work2{};
    cudaMalloc(&dS, S.size() * sizeof(float));
    cudaMalloc(&d_eig, n * sizeof(float));
    cudaMemcpy(dS, S.data(), S.size() * sizeof(float), cudaMemcpyHostToDevice);

    cusolverDnSsyevd_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dS, n, d_eig, &lwork);
    cudaMalloc(&work2, lwork * sizeof(float));
    cusolverDnSsyevd(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dS, n, d_eig, work2, lwork, d_info);
    cudaMemcpy(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(eig.data(), d_eig, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(S.data(), dS, S.size() * sizeof(float), cudaMemcpyDeviceToHost);   // eigenvectors, by column

    std::printf("eigenvalues: info = %d, %.6f %.6f %.6f (exact 0.585786 2 3.414214)\n", info, eig[0], eig[1], eig[2]);
    std::printf("eigenvector of the smallest: (%.4f, %.4f, %.4f)\n", S[0], S[1], S[2]);

    cudaFree(dA); cudaFree(db); cudaFree(d_pivot); cudaFree(work);
    cudaFree(dS); cudaFree(d_eig); cudaFree(work2); cudaFree(d_info);
    cusolverDnDestroy(h);
    return 0;
}
