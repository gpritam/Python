#include <print> // C++23 feature (available after gcc-14)
#include <omp.h>

int main()
{
    int s{ 100 };
    int p{ 200 };
    int fp{ 300 };

    #pragma omp parallel num_threads(4) default(none) shared(s) private(p) firstprivate(fp)
    {
        int id{ omp_get_thread_num() };   // declared inside: private
        p = id;                           // private copy: must be set before use
        fp += id;                         // private copy that started at 300

        #pragma omp critical
        std::println("thread {}: s = {}, p = {}, fp = {}", id, s, p, fp);
    }

    std::println("after region: s = {}, p = {}, fp = {}", s, p, fp);

    return 0;
}
