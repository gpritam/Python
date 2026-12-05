#include <print>

int main()
{
    __builtin_cpu_init();
    std::println("This CPU supports (checked at run time with cpuid):");
    std::println("  SSE2 {}  SSE4.2 {}  AVX {}  AVX2 {}  FMA {}  AVX-512F {}",
                 __builtin_cpu_supports("sse2") != 0, __builtin_cpu_supports("sse4.2") != 0,
                 __builtin_cpu_supports("avx") != 0, __builtin_cpu_supports("avx2") != 0,
                 __builtin_cpu_supports("fma") != 0, __builtin_cpu_supports("avx512f") != 0);

    std::print("The compiler targeted (macros set by the -m flags):");
#ifdef __SSE2__
    std::print(" SSE2");
#endif
#ifdef __SSE4_2__
    std::print(" SSE4.2");
#endif
#ifdef __AVX__
    std::print(" AVX");
#endif
#ifdef __AVX2__
    std::print(" AVX2");
#endif
#ifdef __FMA__
    std::print(" FMA");
#endif
#ifdef __AVX512F__
    std::print(" AVX-512F");
#endif
    std::println("");
    return 0;
}
