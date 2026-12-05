#include <cstdio>
#include <vector>
#include <cusparse.h>

int main()
{
    const int n{ 1'000'000 };

    // build the CSR arrays of tridiag(-1, 2, -1)
    std::vector<int> row_ptr(n + 1), col_index;
    std::vector<float> values;
    for (int i{ 0 }; i < n; ++i)
    {
        row_ptr[i] = static_cast<int>(values.size());
        if (i > 0)     { col_index.push_back(i - 1); values.push_back(-1.0f); }
                         col_index.push_back(i);     values.push_back( 2.0f);
        if (i < n - 1) { col_index.push_back(i + 1); values.push_back(-1.0f); }
    }
    row_ptr[n] = static_cast<int>(values.size());
    const int nnz{ row_ptr[n] };
    std::vector<float> x(n), y(n);
    for (int i{ 0 }; i < n; ++i) x[i] = float(i) * float(i) * 1e-6f;   // scaled to stay well within float range

    int *d_row{}, *d_col{};
    float *d_val{}, *d_x{}, *d_y{};
    cudaMalloc(&d_row, (n + 1) * sizeof(int));
    cudaMalloc(&d_col, nnz * sizeof(int));
    cudaMalloc(&d_val, nnz * sizeof(float));
    cudaMalloc(&d_x, n * sizeof(float));
    cudaMalloc(&d_y, n * sizeof(float));
    cudaMemcpy(d_row, row_ptr.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col, col_index.data(), nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, values.data(), nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    cusparseHandle_t handle;
    cusparseCreate(&handle);
    cusparseSpMatDescr_t A;
    cusparseDnVecDescr_t vx, vy;
    cusparseCreateCsr(&A, n, n, nnz, d_row, d_col, d_val,
                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    cusparseCreateDnVec(&vx, n, d_x, CUDA_R_32F);
    cusparseCreateDnVec(&vy, n, d_y, CUDA_R_32F);

    float alpha{ 1.0f }, beta{ 0.0f };
    size_t buffer_size{};
    cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, &beta, vy,
                            CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &buffer_size);
    void* buffer{};
    cudaMalloc(&buffer, buffer_size);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, &beta, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, buffer);
    cudaEventRecord(start);
    cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, &beta, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, buffer);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms{};
    cudaEventElapsedTime(&ms, start, stop);
    cudaMemcpy(y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("n = %d, non-zeros = %d (%.4f%% of a dense matrix)\n", n, nnz, 100.0 * nnz / (double(n) * n));
    std::printf("y[1..3] = %g %g %g (expected -2e-06 each)\n", y[1], y[2], y[3]);
    std::printf("SpMV: %.3f ms\n", ms);

    cusparseDestroySpMat(A);
    cusparseDestroyDnVec(vx);
    cusparseDestroyDnVec(vy);
    cusparseDestroy(handle);
    cudaFree(buffer); cudaFree(d_row); cudaFree(d_col); cudaFree(d_val); cudaFree(d_x); cudaFree(d_y);
    return 0;
}
