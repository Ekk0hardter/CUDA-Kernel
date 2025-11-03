#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <float.h>
#include <ctime>

#define THREADS_PER_BLOCK 256
#define BLOCK_CHUNK 1024  // 每线程每次处理 hidden_dim 的 chunk

// warp shuffle reduction for max
__inline__ __device__ float warp_max(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    return val;
}

// warp shuffle reduction for sum
__inline__ __device__ float warp_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

// ===================== GPU large-scale softmax kernel =====================
__global__ void softmax_large_kernel(float* x, float* y, int batch_size, int hidden_dim) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= batch_size) return;

    int offset = row * hidden_dim;

    float thread_max = -FLT_MAX;

    // -------- Step 1: compute row max in chunks --------
    for (int start = 0; start < hidden_dim; start += BLOCK_CHUNK) {
        int end = min(start + BLOCK_CHUNK, hidden_dim);
        for (int i = start + tid; i < end; i += blockDim.x) {
            thread_max = fmaxf(thread_max, x[offset + i]);
        }
    }

    float row_max = warp_max(thread_max);
    __shared__ float shared_max;
    if (tid % 32 == 0) atomicMax((int*)&shared_max, __float_as_int(row_max));
    __syncthreads();
    row_max = shared_max;

    // -------- Step 2: compute sum of exp in chunks --------
    float thread_sum = 0.0f;
    for (int start = 0; start < hidden_dim; start += BLOCK_CHUNK) {
        int end = min(start + BLOCK_CHUNK, hidden_dim);
        for (int i = start + tid; i < end; i += blockDim.x) {
            thread_sum += expf(x[offset + i] - row_max);
        }
    }

    float row_sum = warp_sum(thread_sum);
    __shared__ float shared_sum;
    if (tid % 32 == 0) atomicAdd(&shared_sum, row_sum);
    __syncthreads();
    row_sum = shared_sum;

    // -------- Step 3: write softmax output in chunks --------
    for (int start = 0; start < hidden_dim; start += BLOCK_CHUNK) {
        int end = min(start + BLOCK_CHUNK, hidden_dim);
        for (int i = start + tid; i < end; i += blockDim.x) {
            y[offset + i] = expf(x[offset + i] - row_max) / row_sum;
        }
    }
}

// ===================== CPU softmax =====================
void softmax_cpu(const std::vector<float>& x, std::vector<float>& y, int batch_size, int hidden_dim) {
    for (int b = 0; b < batch_size; b++) {
        float max_val = -FLT_MAX;
        for (int i = 0; i < hidden_dim; i++) {
            if (x[b * hidden_dim + i] > max_val) max_val = x[b * hidden_dim + i];
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < hidden_dim; i++) {
            sum_exp += std::exp(x[b * hidden_dim + i] - max_val);
        }
        for (int i = 0; i < hidden_dim; i++) {
            y[b * hidden_dim + i] = std::exp(x[b * hidden_dim + i] - max_val) / sum_exp;
        }
    }
}

// ===================== Main =====================
int main() {
    int batch_size = 4096;    // 超大 batch_size
    int hidden_dim = 8192;    // 超大 hidden_dim
    int n = batch_size * hidden_dim;

    std::vector<float> h_x(n), h_y_cpu(n), h_y_gpu(n);

    // initialize input
    for (int i = 0; i < n; i++) h_x[i] = static_cast<float>(rand()) / RAND_MAX;

    // -------- CPU softmax --------
    clock_t start_cpu = clock();
    softmax_cpu(h_x, h_y_cpu, batch_size, hidden_dim);
    clock_t end_cpu = clock();
    double cpu_time = (end_cpu - start_cpu) / (double)CLOCKS_PER_SEC;
    std::cout << "CPU softmax time: " << cpu_time << " s" << std::endl;

    // -------- GPU softmax --------
    float *d_x, *d_y;
    size_t bytes = n * sizeof(float);
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_y, bytes);
    cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    softmax_large_kernel<<<batch_size, THREADS_PER_BLOCK>>>(d_x, d_y, batch_size, hidden_dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaMemcpy(h_y_gpu.data(), d_y, bytes, cudaMemcpyDeviceToHost);

    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start, stop);
    std::cout << "GPU large-scale softmax time: " << gpu_time / 1000.0 << " s" << std::endl;

    // -------- Check correctness --------
    float max_err = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = std::abs(h_y_cpu[i] - h_y_gpu[i]);
        if (err > max_err) max_err = err;
    }
    std::cout << "Max error: " << max_err << std::endl;

    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
