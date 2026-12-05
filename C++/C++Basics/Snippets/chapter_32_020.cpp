#include <print> // C++23 feature (available after gcc-14)
#include <list>
#include <cmath>
#include <omp.h>

double heavy(int x)
{
    double s{ 0.0 };
    for (int k = 1; k < 2'000'000; ++k) s += std::sin(x + k * 1e-6);
    return s;
}

int main()
{
    struct Item { int value; double result; };
    std::list<Item> items;
    for (int i{ 0 }; i < 64; ++i) items.push_back({ i, 0.0 });

    double start{ omp_get_wtime() };
    for (auto& it : items) it.result = heavy(it.value);
    double t_serial{ omp_get_wtime() - start };

    start = omp_get_wtime();
    #pragma omp parallel
    #pragma omp single
    {
        for (auto& it : items)
        {
            Item* node{ &it };
            #pragma omp task               // node is firstprivate: each task has its own pointer
            node->result = heavy(node->value);
        }
    }   // all tasks are finished at the barrier at the end of the region
    double t{ omp_get_wtime() - start };

    double total{ 0.0 };
    for (auto& it : items) total += it.result;
    std::println("serial {:.3f} s, tasks {:.3f} s, speedup {:.2f}x, total = {:.6f}",
                 t_serial, t, t_serial / t, total);

    return 0;
}
