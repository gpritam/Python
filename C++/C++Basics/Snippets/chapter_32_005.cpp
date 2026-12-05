#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

int main()
{
    volatile long counter{ 0 };

    #pragma omp parallel num_threads(4)
    {
        for (int i{ 0 }; i < 1'000'000; ++i)
            counter = counter + 1;   // data race!
    }

    std::println("expected 4000000, got {}", static_cast<long>(counter));

    return 0;
}
