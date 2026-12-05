#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <string>
#include <stdexcept>
#include <exception>
#include <cmath>
#include <omp.h>

int main()
{
    // 1. range-based for over a std::vector
    std::vector<double> v(1'000'000);
    for (std::size_t i{ 0 }; i < v.size(); ++i) v[i] = static_cast<double>(i);

    #pragma omp parallel for
    for (double& x : v)
        x = std::sqrt(x);

    std::println("v[99] = {}, v[10000] = {}", v[99], v[10000]);

    // 2. iterator loop
    std::vector<std::string> words(8, "omp");
    #pragma omp parallel for
    for (auto it = words.begin(); it != words.end(); ++it)
        *it += std::to_string(it - words.begin());
    std::println("{}", words);

    // 3. exceptions: catch inside, rethrow outside
    std::exception_ptr error{ nullptr };
    #pragma omp parallel for
    for (int i = 0; i < 100; ++i)
    {
        try
        {
            if (i == 57) throw std::runtime_error("bad input at i = 57");
        }
        catch (...)
        {
            #pragma omp critical
            if (!error) error = std::current_exception();
        }
    }
    try
    {
        if (error) std::rethrow_exception(error);
    }
    catch (const std::exception& e)
    {
        std::println("caught after the region: {}", e.what());
    }

    return 0;
}
