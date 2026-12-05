#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <algorithm>
#include <cmath>
#include <omp.h>

struct Stats
{
    long count{ 0 };
    double sum{ 0.0 };
    double sum_sq{ 0.0 };

    void add(double x) { ++count; sum += x; sum_sq += x * x; }
    void merge(const Stats& o) { count += o.count; sum += o.sum; sum_sq += o.sum_sq; }
};

#pragma omp declare reduction(merge_stats : Stats : omp_out.merge(omp_in)) initializer(omp_priv = Stats{})

#pragma omp declare reduction(concat : std::vector<int> : \
        omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end())) initializer(omp_priv = {})

int main()
{
    Stats st;
    #pragma omp parallel for reduction(merge_stats : st)
    for (int i = 0; i < 1'000'000; ++i)
        st.add(std::sin(i * 0.01));

    double mean{ st.sum / st.count };
    std::println("count = {}, mean = {:.6f}, std. dev. = {:.6f}",
                 st.count, mean, std::sqrt(st.sum_sq / st.count - mean * mean));

    std::vector<int> evens;
    #pragma omp parallel for reduction(concat : evens)
    for (int i = 0; i < 20; ++i)
        if (i % 2 == 0) evens.push_back(i);

    std::ranges::sort(evens);
    std::println("evens = {}", evens);

    return 0;
}
