#include <cuda_runtime.h>
#include <float.h>

__global__ void init_result(float* result) {
    result[0] = FLT_MAX;
}

__device__ __forceinline__ unsigned int floatToOrderedUInt(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ void atomicMinFloat(float* address, float val) {
    unsigned int* addr_as_uint = reinterpret_cast<unsigned int*>(address);
    unsigned int assumed = *addr_as_uint;
    unsigned int new_as_uint = __float_as_uint(val);
    unsigned int new_ordered = floatToOrderedUInt(val);

    do {
        float current_val = __uint_as_float(assumed);
        if (floatToOrderedUInt(current_val) <= new_ordered) {
            break;
        }
        unsigned int old = atomicCAS(addr_as_uint, assumed, new_as_uint);
        if (old == assumed) {
            break;
        }
        assumed = old;
    } while (true);
}

__global__ void min_kernel(const float* input, float* result, int N) {
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float local_min = FLT_MAX;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += stride) {
        local_min = fminf(local_min, input[i]);
    }

    sdata[tid] = local_min;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fminf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMinFloat(result, sdata[0]);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    if (N <= 0) return;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;

    init_result<<<1, 1>>>(result);
    min_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}