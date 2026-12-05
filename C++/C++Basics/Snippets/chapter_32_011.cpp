#include <print> // C++23 feature (available after gcc-14)
#include <string>
#include <omp.h>

constexpr int n{ 24 };

void show(const char* name, std::string owner)
{
    std::println("{:<12}: {}", name, owner);
}

int main()
{
    omp_set_num_threads(4);
    std::string owner(n, '.');

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) owner[i] = '0' + omp_get_thread_num();
    show("static", owner);

    #pragma omp parallel for schedule(static, 2)
    for (int i = 0; i < n; ++i) owner[i] = '0' + omp_get_thread_num();
    show("static, 2", owner);

    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < n; ++i) owner[i] = '0' + omp_get_thread_num();
    show("dynamic, 2", owner);

    #pragma omp parallel for schedule(guided)
    for (int i = 0; i < n; ++i) owner[i] = '0' + omp_get_thread_num();
    show("guided", owner);

    return 0;
}
