// Metropolis-Hastings chains for a Normal(mu, sigma) target, one chain per thread.
//
// Each chain runs `warmup + steps` random-walk proposals with step size `step` and accumulates the
// sum and sum of squares of the states kept after warm-up. Random numbers come from splitmix64 seeded
// per chain, so a run is reproducible for a given seed and launch size.
//
// Regenerate mh_normal.ptx after editing this file:
//   nvcc -ptx -arch=sm_75 mh_normal.cu -o mh_normal.ptx

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long *state) {
    unsigned long long z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform in (0, 1]: never zero, so log() is finite.
__device__ __forceinline__ float uniform01(unsigned long long *state) {
    return ((splitmix64(state) >> 40) + 1.0f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float standard_normal(unsigned long long *state) {
    float u1 = uniform01(state);
    float u2 = uniform01(state);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

extern "C" __global__ void mh_normal(
    const float mu,
    const float sigma,
    const float step,
    const unsigned long long seed,
    const unsigned int warmup,
    const unsigned int steps,
    const unsigned int num_chains,
    float *sum,
    float *sum_sq,
    unsigned int *accepted)
{
    unsigned int chain = blockIdx.x * blockDim.x + threadIdx.x;
    if (chain >= num_chains) {
        return;
    }
    unsigned long long rng = seed ^ (0xD1B54A32D192ED03ULL * (unsigned long long)(chain + 1));
    float x = mu + sigma * standard_normal(&rng);
    float inv_var = 0.5f / (sigma * sigma);
    float s = 0.0f, s2 = 0.0f;
    unsigned int accepts = 0;

    for (unsigned int t = 0; t < warmup + steps; ++t) {
        float proposal = x + step * standard_normal(&rng);
        float dx = x - mu;
        float dp = proposal - mu;
        float log_ratio = (dx * dx - dp * dp) * inv_var;
        if (logf(uniform01(&rng)) < log_ratio) {
            x = proposal;
            if (t >= warmup) {
                accepts += 1;
            }
        }
        if (t >= warmup) {
            s += x;
            s2 += x * x;
        }
    }
    sum[chain] = s;
    sum_sq[chain] = s2;
    accepted[chain] = accepts;
}
