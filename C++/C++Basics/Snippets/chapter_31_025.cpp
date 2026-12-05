#include <chrono>
#include <print>
#include <simd>
#include <span>
#include <vector>

namespace simd = std::simd;
using V = simd::vec<float>;

[[gnu::noipa]] int width() { return V::size(); }

float dot(std::span<const float> x, std::span<const float> y)
{
    V acc{ 0.0f };
    std::size_t i{ 0 };
    for (; i + V::size() <= x.size(); i += V::size())
        acc += simd::unchecked_load<V>(x.data() + i, V::size()) * simd::unchecked_load<V>(y.data() + i, V::size());
    const std::size_t rest{ x.size() - i }; // 0 .. size()-1 elements left
    acc += simd::partial_load<V>(x.data() + i, rest) * simd::partial_load<V>(y.data() + i, rest);
    return simd::reduce(acc);
}

void relu(std::span<float> x)
{
    std::size_t i{ 0 };
    for (; i + V::size() <= x.size(); i += V::size())
    {
        V v{ simd::unchecked_load<V>(x.data() + i, V::size()) };
        simd::unchecked_store(simd::select(v > 0.0f, v, V(0.0f)), x.data() + i, V::size());
    }
    for (; i < x.size(); ++i)
        x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

[[gnu::noipa]] float dot_scalar(std::span<const float> x, std::span<const float> y)
{
    float s{ 0.0f };
    for (std::size_t k{ 0 }; k < x.size(); ++k)
        s += x[k] * y[k];
    return s;
}

int main()
{
    std::println("std::simd::vec<float>::size() = {}", width());

    std::vector<float> x{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }, y(11, 1.0f);
    std::println("dot(1..11, ones) = {} (exact 66)", dot(x, y));
    std::vector<float> z{ -3, 1, -4, 1, -5, 9, -2, 6, -5, 3, -5 };
    relu(z);
    std::println("relu = {}", z);

    const int n{ 4096 }, reps{ 100'000 };
    std::vector<float> a(n, 0.5f), b(n, 2.0f);
    float s1{}, s2{};
    auto t0{ std::chrono::steady_clock::now() };
    for (int r{ 0 }; r < reps; ++r) s1 += dot_scalar(a, b);
    auto t1{ std::chrono::steady_clock::now() };
    for (int r{ 0 }; r < reps; ++r) s2 += dot(a, b);
    auto t2{ std::chrono::steady_clock::now() };
    double ts{ std::chrono::duration<double>(t1 - t0).count() }, tv{ std::chrono::duration<double>(t2 - t1).count() };
    std::println("dot, n = {}: scalar {:.3f} s, std::simd {:.3f} s ({:.1f}x faster), sums {} {}", n, ts, tv, ts / tv, s1 / reps, s2 / reps);
    return 0;
}
