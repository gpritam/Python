#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <string>
#include <complex>
#include <omp.h>

constexpr int width{ 2000 }, height{ 1600 }, max_iter{ 2000 };

int escape_steps(int row, int col)
{
    std::complex<double> c{ -2.2 + 3.0 * col / width, -1.2 + 2.4 * row / height };
    std::complex<double> z{ 0.0, 0.0 };
    int k{ 0 };
    while (k < max_iter && std::norm(z) <= 4.0) { z = z * z + c; ++k; }
    return k;
}

int main()
{
    std::vector<int> img(width * height);

    double start{ omp_get_wtime() };
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c) img[r * width + c] = escape_steps(r, c);
    double t_serial{ omp_get_wtime() - start };
    std::println("{:<12}: {:.3f} s", "serial", t_serial);

    start = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c) img[r * width + c] = escape_steps(r, c);
    double t{ omp_get_wtime() - start };
    std::println("{:<12}: {:.3f} s  speedup {:.2f}x", "static", t, t_serial / t);

    start = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c) img[r * width + c] = escape_steps(r, c);
    t = omp_get_wtime() - start;
    std::println("{:<12}: {:.3f} s  speedup {:.2f}x", "dynamic, 4", t, t_serial / t);

    // small ASCII preview: '#' = inside the set
    for (int r = 0; r < height; r += height / 16)
    {
        std::string line;
        for (int c = 0; c < width; c += width / 60)
            line += img[r * width + c] == max_iter ? '#' : (img[r * width + c] > 20 ? '+' : ' ');
        std::println("{}", line);
    }

    return 0;
}
