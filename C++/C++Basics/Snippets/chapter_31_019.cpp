#include <chrono>
#include <cmath>
#include <print>
#include <vector>

struct Particle
{
    float x, y, z, vx, vy, vz, m, q;
};

struct Particles
{
    std::vector<float> x, y, z, vx, vy, vz, m, q;
    explicit Particles(int n) : x(n), y(n), z(n), vx(n), vy(n), vz(n), m(n), q(n) {}
};

[[gnu::noipa]] void step_aos(std::vector<Particle>& p, float dt)
{
    for (auto& a : p)
    {
        a.x += a.vx * dt;
        a.y += a.vy * dt;
        a.z += a.vz * dt;
    }
}

[[gnu::noipa]] void step_soa(Particles& p, float dt)
{
    const int n{ int(p.x.size()) };
    float* __restrict x{ p.x.data() };
    float* __restrict y{ p.y.data() };
    float* __restrict z{ p.z.data() };
    const float* __restrict vx{ p.vx.data() };
    const float* __restrict vy{ p.vy.data() };
    const float* __restrict vz{ p.vz.data() };
    for (int i{ 0 }; i < n; ++i)
    {
        x[i] += vx[i] * dt;
        y[i] += vy[i] * dt;
        z[i] += vz[i] * dt;
    }
}

[[gnu::noipa]] void r2_aos(const std::vector<Particle>& p, float* __restrict r2)
{
    for (std::size_t i{ 0 }; i < p.size(); ++i)
        r2[i] = p[i].x * p[i].x + p[i].y * p[i].y + p[i].z * p[i].z;
}

[[gnu::noipa]] void r2_soa(const Particles& p, float* __restrict r2)
{
    const int n{ int(p.x.size()) };
    const float* __restrict x{ p.x.data() };
    const float* __restrict y{ p.y.data() };
    const float* __restrict z{ p.z.data() };
    for (int i{ 0 }; i < n; ++i)
        r2[i] = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
}

template <class F>
double best_time(F f)
{
    double best{ 1e9 };
    for (int trial{ 0 }; trial < 5; ++trial)
    {
        auto t0{ std::chrono::steady_clock::now() };
        f();
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
}

int main()
{
    const int n{ 1 << 20 }, reps{ 20 };
    std::vector<Particle> aos(n);
    Particles soa(n);
    for (int i{ 0 }; i < n; ++i)
    {
        aos[i] = { 1.0f * i, 2.0f, 3.0f, 0.1f, 0.2f, 0.3f, 1.0f, 0.0f };
        soa.x[i] = 1.0f * i, soa.y[i] = 2.0f, soa.z[i] = 3.0f;
        soa.vx[i] = 0.1f, soa.vy[i] = 0.2f, soa.vz[i] = 0.3f, soa.m[i] = 1.0f;
    }
    std::vector<float> r2a(n), r2b(n);

    double t1{ best_time([&] { for (int r{ 0 }; r < reps; ++r) step_aos(aos, 0.01f); }) };
    double t2{ best_time([&] { for (int r{ 0 }; r < reps; ++r) step_soa(soa, 0.01f); }) };
    double t3{ best_time([&] { for (int r{ 0 }; r < reps; ++r) r2_aos(aos, r2a.data()); }) };
    double t4{ best_time([&] { for (int r{ 0 }; r < reps; ++r) r2_soa(soa, r2b.data()); }) };
    std::println("sizeof(Particle) = {} bytes, {} particles", sizeof(Particle), n);
    std::println("time step : AoS {:.3f} s, SoA {:.3f} s  ({:.1f}x faster)", t1, t2, t1 / t2);
    std::println("r^2       : AoS {:.3f} s, SoA {:.3f} s  ({:.1f}x faster)", t3, t4, t3 / t4);
    float diff{ 0.0f };
    for (int i{ 0 }; i < n; ++i)
        diff = std::max(diff, std::abs(r2a[i] - r2b[i]) / r2b[i]);
    std::println("max relative difference AoS/SoA: {:.1e}", diff);
    return 0;
}
