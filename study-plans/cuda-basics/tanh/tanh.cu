#include <cuda_runtime.h>
#include <math.h>

__global__ void tanh_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if (i<N){
        float x = input[i];
        float a = expf(-2.0f * fabsf(x));
        float y = (1.0f - a) / (1.0f + a);
        
        output[i] = copysignf(y, x);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    tanh_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}