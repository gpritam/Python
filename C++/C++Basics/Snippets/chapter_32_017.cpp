#include <print> // C++23 feature (available after gcc-14)
#include <vector>
#include <algorithm>
#include <omp.h>

int main()
{
    long hits{ 0 };
    std::vector<int> tickets;
    int next_ticket{ 0 };

    #pragma omp parallel num_threads(4)
    {
        #pragma omp single
        std::println("single: thread {} sets things up", omp_get_thread_num());
        // implicit barrier after single

        for (int i{ 0 }; i < 1000; ++i)
        {
            #pragma omp atomic
            hits += 1;
        }

        int my_ticket;
        #pragma omp atomic capture
        my_ticket = next_ticket++;

        #pragma omp critical(push_ticket)    // std::vector is not thread-safe
        tickets.push_back(my_ticket);

        #pragma omp barrier
        #pragma omp masked
        std::println("masked: thread {} reports hits = {}", omp_get_thread_num(), hits);
    }

    std::ranges::sort(tickets);
    std::println("unique tickets: {}", tickets);

    return 0;
}
