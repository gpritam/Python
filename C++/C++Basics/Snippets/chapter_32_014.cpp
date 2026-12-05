#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <algorithm>
#include <omp.h>

constexpr int N{ 1024 };

int main()
{
    std::vector<double> A(N * N), B(N * N), C(N * N);
    for (int i{ 0 }; i < N * N; ++i) { A[i] = (i % 7) * 0.5; B[i] = (i % 5) * 0.25; }

    auto checksum = [&] { double s{ 0 }; for (double x : C) s += x; return s; };

    // 1. serial, i-j-k order
    double start{ omp_get_wtime() };
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
        {
            double s{ 0.0 };
            for (int k = 0; k < N; ++k) s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
    double t_base{ omp_get_wtime() - start };
    std::println("{:<28}: {:6.3f} s  checksum {:.0f}", "serial i-j-k", t_base, checksum());

    // 2. parallel, i-j-k order, collapse(2)
    start = omp_get_wtime();
    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
        {
            double s{ 0.0 };
            for (int k = 0; k < N; ++k) s += A[i * N + k] * B[k * N + j];
            C[i * N + j] = s;
        }
    double t{ omp_get_wtime() - start };
    std::println("{:<28}: {:6.3f} s  speedup {:5.2f}x", "parallel i-j-k collapse(2)", t, t_base / t);

    // 3. serial, i-k-j order (cache friendly)
    start = omp_get_wtime();
    std::fill(C.begin(), C.end(), 0.0);
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
        {
            double a{ A[i * N + k] };
            for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
        }
    t = omp_get_wtime() - start;
    double t_ikj{ t };
    std::println("{:<28}: {:6.3f} s  speedup {:5.2f}x", "serial i-k-j", t, t_base / t);

    // 4. parallel, i-k-j order: each thread owns whole rows of C, so no race
    start = omp_get_wtime();
    std::fill(C.begin(), C.end(), 0.0);
    #pragma omp parallel for
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
        {
            double a{ A[i * N + k] };
            for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
        }
    t = omp_get_wtime() - start;
    std::println("{:<28}: {:6.3f} s  speedup {:5.2f}x (vs serial i-k-j: {:.2f}x)  checksum {:.0f}",
                 "parallel i-k-j", t, t_base / t, t_ikj / t, checksum());

    return 0;
}
