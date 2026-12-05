#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <new>
#include <print>
#include <string_view>
#include <vector>

[[gnu::noipa]] float* next(float* p) { return p + 1; } // hides the misalignment from GCC

[[gnu::noipa]] void add(int n, const float* x, float* y)
{
    for (int i{ 0 }; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
}

int main(int argc, char* argv[])
{
    auto mod32 = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 32; };
    alignas(32) static float a[1024];
    float* h{ static_cast<float*>(std::aligned_alloc(32, 1024 * sizeof(float))) };
    float* m{ static_cast<float*>(_mm_malloc(1024 * sizeof(float), 32)) };
    float* q{ new (std::align_val_t{ 32 }) float[1024] };
    std::vector<float> v(1024);
    std::println("address % 32: alignas {}, aligned_alloc {}, _mm_malloc {}, aligned new {}, vector {}",
                 mod32(a), mod32(h), mod32(m), mod32(q), mod32(v.data()));

    if (argc > 1 && std::string_view(argv[1]) == "crash")
    {
        std::println("_mm256_store_ps(h + 1, ...) ...");
        std::fflush(stdout);
        _mm256_store_ps(next(h), _mm256_set1_ps(1.0f)); // h + 1 is 4 bytes past an aligned address
        std::println("never printed {}", h[1]);
    }

    // y += x, 2 x 16 KB in L1, aligned and shifted by 4 bytes
    const int n{ 4096 }, reps{ 400'000 };
    float* x{ static_cast<float*>(std::aligned_alloc(64, (n + 16) * sizeof(float))) };
    float* y{ static_cast<float*>(std::aligned_alloc(64, (n + 16) * sizeof(float))) };
    for (int i{ 0 }; i < n + 16; ++i) x[i] = 1e-7f, y[i] = 0.0f;
    auto time = [&](int shift) {
        double best{ 1e9 };
        for (int t{ 0 }; t < 5; ++t)
        {
            auto t0{ std::chrono::steady_clock::now() };
            for (int r{ 0 }; r < reps; ++r) add(n, x + shift, y + shift);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    double t0{ time(0) }, t1{ time(1) };
    std::println("aligned           : {:.3f} s", t0);
    std::println("shifted by 1 float: {:.3f} s  ({:.2f}x slower: half of the vectors cross a cache line)", t1, t1 / t0);

    std::free(x), std::free(y), std::free(h), _mm_free(m);
    operator delete[](q, std::align_val_t{ 32 });
    return 0;
}
