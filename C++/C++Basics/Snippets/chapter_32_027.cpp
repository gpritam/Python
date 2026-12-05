#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

constexpr long n{ 400'000'000 };
constexpr int T{ 4 };

struct alignas(64) Padded { long value{ 0 }; };   // one counter per cache line

int main()
{
    // 1. packed counters: false sharing
    volatile long packed[T]{};
    double start{ omp_get_wtime() };
    #pragma omp parallel num_threads(T)
    {
        int id{ omp_get_thread_num() };
        #pragma omp for
        for (long i = 0; i < n; ++i) packed[id] = packed[id] + 1;
    }
    double t1{ omp_get_wtime() - start };

    // 2. padded counters: one cache line each
    Padded padded[T];
    start = omp_get_wtime();
    #pragma omp parallel num_threads(T)
    {
        int id{ omp_get_thread_num() };
        volatile long& c{ padded[id].value };
        #pragma omp for
        for (long i = 0; i < n; ++i) c = c + 1;
    }
    double t2{ omp_get_wtime() - start };

    long s1{ 0 }, s2{ 0 };
    for (int i{ 0 }; i < T; ++i) { s1 += packed[i]; s2 += padded[i].value; }
    std::println("sizeof(Padded) = {} bytes", sizeof(Padded));
    std::println("packed (false sharing): {:.3f} s  total {}", t1, s1);
    std::println("padded                : {:.3f} s  total {}  -> {:.1f}x faster", t2, s2, t1 / t2);

    return 0;
}
