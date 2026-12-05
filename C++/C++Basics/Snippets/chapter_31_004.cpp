void add(int n, float* __restrict a, const float* __restrict b)
{
    for (int i{ 0 }; i < n; ++i)
        a[i] += b[i];
}
