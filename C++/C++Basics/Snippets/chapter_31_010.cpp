#include <array>
#include <complex>
#include <immintrin.h>
#include <print>

void show(const char* name, __m256 v)
{
    std::array<float, 8> a;
    _mm256_storeu_ps(a.data(), v);
    std::println("{:<26}: {::.5g}", name, a);
}

int main()
{
    const __m256 a{ _mm256_setr_ps(1.0f, -2.0f, 3.0f, -4.0f, 5.0f, 2.5f, -0.5f, 9.0f) };
    const __m256 b{ _mm256_set1_ps(2.0f) };
    const __m256 c{ _mm256_set1_ps(1.0f) };
    const __m256 sign{ _mm256_set1_ps(-0.0f) }; // only the sign bit set

    show("a", a);
    show("a + b", _mm256_add_ps(a, b));
    show("a / b", _mm256_div_ps(a, b));
    show("abs(a) = andnot(-0, a)", _mm256_andnot_ps(sign, a));
    show("-a = xor(-0, a)", _mm256_xor_ps(sign, a));
    show("sqrt(abs(a))", _mm256_sqrt_ps(_mm256_andnot_ps(sign, a)));
    show("rcp(b) ~ 1/2", _mm256_rcp_ps(b));
    show("rsqrt(b) ~ 1/sqrt(2)", _mm256_rsqrt_ps(b));
    show("min(a, b)", _mm256_min_ps(a, b));
    show("round(a), nearest", _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    show("floor(a)", _mm256_floor_ps(a));
    show("ceil(a)", _mm256_ceil_ps(a));
    show("addsub(a, b)", _mm256_addsub_ps(a, b));
    show("fmadd(a, b, c) = ab + c", _mm256_fmadd_ps(a, b, c));
    show("fmsub(a, b, c) = ab - c", _mm256_fmsub_ps(a, b, c));
    show("fnmadd(a, b, c) = -ab + c", _mm256_fnmadd_ps(a, b, c));
    show("fmaddsub(a, b, c)", _mm256_fmaddsub_ps(a, b, c));

    // accuracy: one rounding (fma) vs two (mul, then sub)
    const __m256 x{ _mm256_set1_ps(1.0f + 0x1p-12f) };
    const __m256 y{ _mm256_set1_ps(1.0f + 0x1p-11f) };
    std::println("x*x - y, exact            : {:.6g}", 0x1p-24);
    std::println("x*x - y, mul then sub     : {:.6g}", _mm256_cvtss_f32(_mm256_sub_ps(_mm256_mul_ps(x, x), y)));
    std::println("x*x - y, fmsub            : {:.6g}", _mm256_cvtss_f32(_mm256_fmsub_ps(x, x, y)));

    // 4 complex products at once: z = [re0, im0, re1, im1, ...]
    std::array<std::complex<float>, 4> z{ { { 1, 2 }, { 3, -1 }, { 0, 1 }, { 2, 2 } } };
    std::array<std::complex<float>, 4> w{ { { 2, 1 }, { 1, 1 }, { 0, 1 }, { 0.5, -0.5 } } }, zw;
    __m256 vz{ _mm256_loadu_ps(reinterpret_cast<const float*>(z.data())) };
    __m256 vw{ _mm256_loadu_ps(reinterpret_cast<const float*>(w.data())) };
    __m256 re_w{ _mm256_moveldup_ps(vw) };                  // [c, c, ...]: real parts duplicated
    __m256 im_w{ _mm256_movehdup_ps(vw) };                  // [d, d, ...]: imaginary parts duplicated
    __m256 z_swap{ _mm256_permute_ps(vz, 0b10'11'00'01) };  // [b, a, ...]: re and im swapped
    __m256 prod{ _mm256_fmaddsub_ps(vz, re_w, _mm256_mul_ps(z_swap, im_w)) }; // [ac - bd, bc + ad, ...]
    _mm256_storeu_ps(reinterpret_cast<float*>(zw.data()), prod);
    for (int k{ 0 }; k < 4; ++k)
    {
        auto e{ z[k] * w[k] };
        std::println("z*w = ({:g}, {:g})   std::complex gives ({:g}, {:g})", zw[k].real(), zw[k].imag(), e.real(), e.imag());
    }
    return 0;
}
