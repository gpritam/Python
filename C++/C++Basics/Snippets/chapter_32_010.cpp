#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

int main()
{
    constexpr int n{ 100 };
    int last_square{ -1 };

    #pragma omp parallel for lastprivate(last_square)
    for (int i = 0; i < n; ++i)
        last_square = i * i;

    std::println("last_square = {} (expected {})", last_square, (n - 1) * (n - 1));

    return 0;
}
