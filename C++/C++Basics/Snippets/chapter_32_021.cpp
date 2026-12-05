#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

long fib_serial(int n) { return n < 2 ? n : fib_serial(n - 1) + fib_serial(n - 2); }

long fib_tasks(int n, int cutoff)
{
    if (n < 2) return n;
    if (n < cutoff) return fib_serial(n);   // small problem: no more tasks

    long x, y;
    #pragma omp task shared(x)
    x = fib_tasks(n - 1, cutoff);
    #pragma omp task shared(y)
    y = fib_tasks(n - 2, cutoff);
    #pragma omp taskwait                    // wait for the two children
    return x + y;
}

int main()
{
    constexpr int n{ 40 };

    double start{ omp_get_wtime() };
    long r{ fib_serial(n) };
    double t_serial{ omp_get_wtime() - start };
    std::println("serial            : fib({}) = {}  {:.3f} s", n, r, t_serial);

    for (int cutoff : { 0, 20, 30 })
    {
        // cutoff 0 on a smaller n: a task for every call is far too slow for n = 40
        int m{ cutoff == 0 ? 30 : n };
        double ts{ omp_get_wtime() };
        long s{ fib_serial(m) };
        ts = omp_get_wtime() - ts;

        start = omp_get_wtime();
        #pragma omp parallel
        #pragma omp single
        r = fib_tasks(m, cutoff);
        double t{ omp_get_wtime() - start };
        std::println("tasks, cutoff {:2}  : fib({}) = {}  {:.3f} s  speedup {:.3f}x",
                     cutoff, m, r, t, ts / t);
        if (r != s) std::println("wrong result!");
    }

    return 0;
}
