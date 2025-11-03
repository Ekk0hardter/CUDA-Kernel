#include <iostream>
#include <vector>
#include <cmath>
#include <ctime>
#include <cuda_runtime.h>
#include <float.h> // For FLT_MAX









// ===================== CUDA kernel =====================
//输入一个二维矩阵，batch_size行，hidden_dim列
//每个线程处理一行数据（core）
__global__ void naive_softmax_kernel(float* x, float* y, int batch_size, int hidden_dim) {
    int row_idx = blockIdx.x * blockDim.x + threadIdx.x;  //线程的全局索引
    if (row_idx >= batch_size) return;

    // Find max
    float max_val = -FLT_MAX;
    for (int i = 0; i < hidden_dim; i++) {
        //二维矩阵在C++中是行优先存储
        float tmp_val = x[row_idx * hidden_dim + i];  //拿到第row_idx行的第i个元素
        max_val = max(max_val, tmp_val);
    }

    // Sum of exp  
    // 计算分母
    float sum_exp = 0.0f;
    for (int i = 0; i < hidden_dim; i++) {
        float tmp_val = x[row_idx * hidden_dim + i];
        sum_exp += expf(tmp_val - max_val);
    }

    // Write softmax
    // 计算分子/分母
    for (int i = 0; i < hidden_dim; i++) {
        float tmp_val = x[row_idx * hidden_dim + i];
        y[row_idx * hidden_dim + i] = expf(tmp_val - max_val) / sum_exp;
    }
}

// ===================== CPU softmax =====================
void softmax_cpu(const std::vector<float>& x, std::vector<float>& y, int batch_size, int hidden_dim) {
    for (int b = 0; b < batch_size; b++) {
        float max_val = -FLT_MAX;
        for (int i = 0; i < hidden_dim; i++) {
            float val = x[b * hidden_dim + i];
            if (val > max_val) max_val = val;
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
    int batch_size = 1024;     // Number of rows  定义了行数
    int hidden_dim = 1024;     // Number of columns 定义了列数（每行多少个元素）
    int n = batch_size * hidden_dim;  // 总元素个数

    std::vector<float> h_x(n);      //cpu上定义输入的vector数组
    std::vector<float> h_y_cpu(n);  //cpu上定义结果的vector数组
    std::vector<float> h_y_gpu(n);  //cpu上定义从gpu计算回来的结果的存放数组

    // Initialize input
    for (int i = 0; i < n; i++) {
        h_x[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    // -------- CPU Softmax --------
    clock_t start_cpu = clock();
    softmax_cpu(h_x, h_y_cpu, batch_size, hidden_dim);
    clock_t end_cpu = clock();
    double cpu_time = (end_cpu - start_cpu) / (double)CLOCKS_PER_SEC;
    std::cout << "CPU softmax time: " << cpu_time << " s" << std::endl;

    // -------- GPU Softmax --------
    float *d_x, *d_y;    //    定义2个 float指针
    size_t bytes = n * sizeof(float);   // 需要的总字节数
    cudaMalloc((void**)&d_x, bytes);    //在gpu上申请资源
    cudaMalloc((void**)&d_y, bytes);
    cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice);   

    int threads = 256;     // 定义每个block拥有的线程数
    int blocks = (batch_size + threads - 1) / threads;   // 需要多少个block（因为一个线程处理一行数据）

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    naive_softmax_kernel<<<blocks, threads>>>(d_x, d_y, batch_size, hidden_dim);
    cudaEventRecord(stop);

    cudaMemcpy(h_y_gpu.data(), d_y, bytes, cudaMemcpyDeviceToHost);
    cudaEventSynchronize(stop);

    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start, stop);
    std::cout << "GPU softmax time: " << gpu_time / 1000.0 << " s" << std::endl;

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