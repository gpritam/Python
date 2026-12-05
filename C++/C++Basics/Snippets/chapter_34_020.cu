#include <cstdio>
#include <vector>
#include <cmath>
#include <numbers>
#include <algorithm>
#include <cufft.h>

int main()
{
    const int n{ 1024 };                      // 1024 samples over 1 second: frequencies 0..512 Hz
    std::vector<float> signal(n);
    for (int i{ 0 }; i < n; ++i)
    {
        float t{ float(i) / n };
        signal[i] = std::sin(2 * std::numbers::pi_v<float> * 50 * t) + 0.5f * std::sin(2 * std::numbers::pi_v<float> * 120 * t);
    }

    float* d_signal{};
    cufftComplex* d_spectrum{};
    cudaMalloc(&d_signal, n * sizeof(float));
    cudaMalloc(&d_spectrum, (n / 2 + 1) * sizeof(cufftComplex));
    cudaMemcpy(d_signal, signal.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    cufftHandle forward, inverse;
    cufftPlan1d(&forward, n, CUFFT_R2C, 1);
    cufftPlan1d(&inverse, n, CUFFT_C2R, 1);
    cufftExecR2C(forward, d_signal, d_spectrum);

    std::vector<cufftComplex> spectrum(n / 2 + 1);
    cudaMemcpy(spectrum.data(), d_spectrum, spectrum.size() * sizeof(cufftComplex), cudaMemcpyDeviceToHost);

    std::printf("frequencies with amplitude > 0.1:\n");
    for (int k{ 0 }; k <= n / 2; ++k)
    {
        float amplitude{ 2.0f * std::hypot(spectrum[k].x, spectrum[k].y) / n };   // scale to the sine amplitude
        if (amplitude > 0.1f) std::printf("  %3d Hz: amplitude %.3f\n", k, amplitude);
    }

    // inverse transform: back to the signal, times n
    cufftExecC2R(inverse, d_spectrum, d_signal);
    std::vector<float> back(n);
    cudaMemcpy(back.data(), d_signal, n * sizeof(float), cudaMemcpyDeviceToHost);
    float worst{ 0 };
    for (int i{ 0 }; i < n; ++i) worst = std::max(worst, std::abs(back[i] / n - signal[i]));
    std::printf("inverse(forward(x)) / n vs x: max error %.1e\n", worst);

    // a batch of transforms in one call
    const int len{ 4096 }, batch{ 1024 };
    cufftComplex* d_batch{};
    cudaMalloc(&d_batch, size_t(len) * batch * sizeof(cufftComplex));
    cudaMemset(d_batch, 0, size_t(len) * batch * sizeof(cufftComplex));
    cufftHandle many;
    cufftPlan1d(&many, len, CUFFT_C2C, batch);
    cufftExecC2C(many, d_batch, d_batch, CUFFT_FORWARD);      // warm-up (in place)

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    cufftExecC2C(many, d_batch, d_batch, CUFFT_FORWARD);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms{};
    cudaEventElapsedTime(&ms, start, stop);
    double flops{ 5.0 * len * std::log2(double(len)) * batch };   // usual FFT operation count
    std::printf("%d complex FFTs of length %d: %.2f ms, %.1f GFLOP/s\n", batch, len, ms, flops / (ms * 1e-3) / 1e9);

    cufftDestroy(forward); cufftDestroy(inverse); cufftDestroy(many);
    cudaFree(d_signal); cudaFree(d_spectrum); cudaFree(d_batch);
    return 0;
}
