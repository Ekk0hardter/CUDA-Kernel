// optimize sgemm

#include <stdio.h>
#include <stdlib.h>
#include "assert.h" 

// CUDA runtime
#include <cuda_runtime.h>
#include <cublas_v2.h>
// 为了代码简洁，用float4读取的过程中使用了2个宏
// cal offset from row col and ld , in row-major matrix, ld is the width of the matrix
// 用于在行主序矩阵中计算某个元素的索引 row为元素所在行号，col为元素所在列号，ld为矩阵的“行宽”（即每行有多少个元素）
#define OFFSET(row, col, ld) ((row) * (ld) + (col))

// transfer float4
// 将一段float内存当作一个float4类型来访问（也就说一次性加载4个连续的float值）
// 简单理解：从传入指针的位置一次取4个连续的float的数据
#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])

#define checkCudaErrors(func)				\
{									\
    cudaError_t e = (func);			\
    if(e != cudaSuccess)						                \
        printf ("%s %d CUDA: %s\n", __FILE__,  __LINE__, cudaGetErrorString(e));		\
}

// K: ldA
// N: ldB
template <
    const int BLOCK_SIZE_M,   // bm   128
    const int BLOCK_SIZE_K,   // bk   8
    const int BLOCK_SIZE_N,   // bn   128
    const int THREAD_SIZE_Y,  // rm   16
    const int THREAD_SIZE_X,  // rn   16
    const bool ENABLE_DOUBLE_BUFFER // whether enable double buffering or not
    > 
__global__ void Sgemm(float * __restrict__ A, float * __restrict__ B, float * __restrict__ C, 
    const int M, const int N, const int K) {
    // 该kernel中的block排布为2维
    // Block index
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // 每个block中的线程排布为2维
    // Thread index
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // the threads number in Block of X,Y
    const int THREAD_X_PER_BLOCK = BLOCK_SIZE_N / THREAD_SIZE_X;  //在一个block中X维度有多少个线程   bn/rn 16
    const int THREAD_Y_PER_BLOCK = BLOCK_SIZE_M / THREAD_SIZE_Y;  //在一个block中Y维度有多少个线程   bm/rm 16
    //在一个block中一共有多少个线程  bn/rn * bm/rm 256
    const int THREAD_NUM_PER_BLOCK = THREAD_X_PER_BLOCK * THREAD_Y_PER_BLOCK;  
    // 当前线程在block的所有线程中的id号（block内唯一）
    // thread id in cur Block
    const int tid = ty * THREAD_X_PER_BLOCK + tx;

    // shared memory   [2]表示开启了两块shared memory做数据预取，一块用于读数据，一块用于写数据
    __shared__ float As[2][BLOCK_SIZE_K][BLOCK_SIZE_M];  // 存储A矩阵小块的数据所需要开启是shared memory   bk * bm   8*128(为了加快后续的访存，进行了1此矩次阵的转置)
    __shared__ float Bs[2][BLOCK_SIZE_K][BLOCK_SIZE_N];  // 存储B矩阵小块的数据所需要开启是shared memory   bk * bn   8*128
    
    // registers for C
    float accum[THREAD_SIZE_Y][THREAD_SIZE_X] = {0};  // 用来临时存储C的计算结果（放在register中）rm * rn  16*16=256

    // registers for A and B
    float frag_a[2][THREAD_SIZE_Y];   //用来加载As中rm个数据（行向量）  为了双缓冲也使用了双倍容量
    float frag_b[2][THREAD_SIZE_X];   //用来加载Bs中rn个数据（列向量）  为了双缓冲也使用了双倍容量

    // 为了将数据从global——>shared memory，需要先经过register，也就是说数据搬运过程其实是global memory->register->shared memory
    // 故为了临时存储AB中的数据，需要开启一定量的register
    // registers load global memory
    // 对于A矩阵来说，从global-->shared需要搬运 bm * bk（128*8=1024）个float数据，在1个block中共有THREAD_NUM_PER_BLOCK 256个线程
    // 故1个线程需要搬运1024/256=4个float数据，使用合并访问，每个线程搬运一个float4类型的数据
    // 得益于合并访存的优势，我们知道如果1个线程同时取4个float的话，一个block中的256个线程取A块（128*8）的所有元素只需1次搬运，
    // 同时取2个float的话每个线程都要取2次（损失效率），因此才选择了float4  这就是真正的选择逻辑
    const int ldg_num_a = BLOCK_SIZE_M * BLOCK_SIZE_K / (THREAD_NUM_PER_BLOCK * 4);  //ldg_num_a即为搬运次数 128*8/256*4=1
    const int ldg_num_b = BLOCK_SIZE_K * BLOCK_SIZE_N / (THREAD_NUM_PER_BLOCK * 4);  //1次
    float ldg_a_reg[4*ldg_num_a];  // 中转register，给每个线程都分配，每个线程需要一个容量为float4的寄存器容量
    float ldg_b_reg[4*ldg_num_b];  // 同上

    // threads number in one row
    const int A_TILE_THREAD_PER_ROW = BLOCK_SIZE_K / 4;  // 在block内 搬运A_Tile(128*8)的一行数据，需要使用多少线程  8/4 = 2
    const int B_TILE_THREAD_PER_ROW = BLOCK_SIZE_N / 4;  // 在block内 搬运B_Tile(8*128)的一行数据，需要使用多少线程  128/4 = 32

    // row number and col number that needs to be loaded by this thread
    const int A_TILE_ROW_START = tid / A_TILE_THREAD_PER_ROW;   // 当前线程需要搬运的A_tile数据(float4)的竖向坐标
    const int B_TILE_ROW_START = tid / B_TILE_THREAD_PER_ROW;   // 同上

    const int A_TILE_COL = tid % A_TILE_THREAD_PER_ROW * 4;   // 当前线程需要搬运的A_tile数据（float4）的横向坐标
    const int B_TILE_COL = tid % B_TILE_THREAD_PER_ROW * 4;   // 同上
    
    // 这个变量是为了处理搬运次数不等于1的情况，即一个线程需要搬运2次
    // 线程0的工作: 第1次搬运：行0的数据 - 第2次搬运：行0 + 128 = 行128的数据
    // 跨越了A_TILE_ROW_STRIDE行   同一个线程多次搬运时需要跨越的行数
    // row stride that thread uses to load multiple rows of a tile
    const int A_TILE_ROW_STRIDE = THREAD_NUM_PER_BLOCK / A_TILE_THREAD_PER_ROW;    // 256/2 = 128
    const int B_TILE_ROW_STRIDE = THREAD_NUM_PER_BLOCK / B_TILE_THREAD_PER_ROW;    // 256/32 = 8
    

    // ------------------------------------------------------------------------------------
    A = &A[(BLOCK_SIZE_M * by)* K]; // 定位当前block 应该处理A子块和B子块的起始地址（也就说左上角元素地址），准确来说是第一个大循环的AB子块的地址
    B = &B[BLOCK_SIZE_N * bx];

    // transfer first tile from global mem to shared mem
    // load A from global memory to shared memory
    #pragma unroll
    // 针对1个block中的线程进行循环，完成后可以将global的数据放到shared memory中（A_tile 128*8, B_tile 8*128）
    // 如果一个block中的所有线程只需一次搬运就能将 A块与B块都搬到shared mem中的，即256个线程并行做,那么这个for循环只会执行1次
    for ( int i = 0 ; i < BLOCK_SIZE_M ; i += A_TILE_ROW_STRIDE) {
        int ldg_index = i / A_TILE_ROW_STRIDE * 4;
        // 把取到的4个连续的float值临时存到register数组ldg_a_reg中（注意都是float4的起始地址，每个线程都要并行取）
        FETCH_FLOAT4(ldg_a_reg[ldg_index]) = FETCH_FLOAT4(A[OFFSET(
            A_TILE_ROW_START + i, // row
            A_TILE_COL, // col
            K )]);
        // 右边：OFFSET（）：计算要从A中的哪一行哪一列开始取数据；FETCH_FLOAT4:从那个位置一次取4个float数据
        // 相当于(A[row][col], A[row][col+1], A[row][col+2], A[row][col+3])
        // 把register中的4个float写入shared memory中，数据按行取，但是按列存
        As[0][A_TILE_COL][A_TILE_ROW_START + i]  =ldg_a_reg[ldg_index];
        As[0][A_TILE_COL+1][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+1];
        As[0][A_TILE_COL+2][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+2];
        As[0][A_TILE_COL+3][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+3];
    }


    // load B from global memory to shared memory
    #pragma unroll
    // 对于B_tile来说，数据不用转置，直接按行取，按行存
    for ( int i = 0 ; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
        FETCH_FLOAT4(Bs[0][B_TILE_ROW_START + i][B_TILE_COL]) = FETCH_FLOAT4(B[OFFSET(
                B_TILE_ROW_START + i, // row
                B_TILE_COL, // col
                N )]);
    }
    __syncthreads();

    // load A from shared memory to register
    #pragma unroll
    for (int thread_y = 0; thread_y < THREAD_SIZE_Y; thread_y += 4) {
        FETCH_FLOAT4(frag_a[0][thread_y]) = FETCH_FLOAT4(As[0][0][THREAD_SIZE_Y * ty + thread_y]);
    }
    // load B from shared memory to register
    #pragma unroll
    for (int thread_x = 0; thread_x < THREAD_SIZE_X; thread_x += 4) {
        FETCH_FLOAT4(frag_b[0][thread_x]) = FETCH_FLOAT4(Bs[0][0][THREAD_SIZE_X * tx + thread_x]);
    }

    //----------------------------------------------------------------------------
    int write_stage_idx = 1; //若为1，则对As[1]空间进行写操作，对As[0]空间进行读操作
    // 因为我们在预取阶段首先将数据预取到了As[0],所以在第一个大循环中，对As[0]读，对As[1]写(B也同理)
    int tile_idx = 0;
    // ---------------执行大循环---------------------
    do{
        tile_idx += BLOCK_SIZE_K;

        // 如果还有下一个大循环，则将下一个大循环的A_tile, B_tile 从global搬到临时register数组上（注意并非搬到register中）
        // 这部分代码是为了最后一个小循环而准备的，我们就直接从global中读数据了，因为不能执行双缓冲情况下的最后一个小循环
        if(tile_idx< K){
            #pragma unroll
            for ( int i = 0 ; i < BLOCK_SIZE_M ; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                FETCH_FLOAT4(ldg_a_reg[ldg_index]) = FETCH_FLOAT4(A[OFFSET(
                    A_TILE_ROW_START + i, // row
                    A_TILE_COL + tile_idx, // col
                    K )]);
            }
            #pragma unroll
            for ( int i = 0 ; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                FETCH_FLOAT4(ldg_b_reg[ldg_index]) = FETCH_FLOAT4(B[OFFSET(
                    tile_idx + B_TILE_ROW_START + i, // row
                    B_TILE_COL, // col
                    N )]);
            }
        }
        //------------------------------------------------------------------------

        int load_stage_idx = write_stage_idx ^ 1;  // 需要从As的哪个空间进行读数

        // ------------------------7次小循环------------------------------
        #pragma unroll
        for(int j=0; j<BLOCK_SIZE_K-1; ++j){
            // 根据变量j 进行toggle
            // ------------------数据预取阶段（双缓冲）shared-->register--------------------
            // load A from shared memory to register
            #pragma unroll
            for (int thread_y = 0; thread_y < THREAD_SIZE_Y; thread_y += 4) {
                FETCH_FLOAT4(frag_a[(j+1)%2][thread_y]) = FETCH_FLOAT4(As[load_stage_idx][j+1][THREAD_SIZE_Y * ty + thread_y]);
            }

            // load B from shared memory to register
            #pragma unroll
            for (int thread_x = 0; thread_x < THREAD_SIZE_X; thread_x += 4) {
                FETCH_FLOAT4(frag_b[(j+1)%2][thread_x]) = FETCH_FLOAT4(Bs[load_stage_idx][j+1][THREAD_SIZE_X * tx + thread_x]);
            }
            // ----------------------------计算阶段---------------------------------------
            // compute C THREAD_SIZE_X x THREAD_SIZE_Y
            #pragma unroll
            // 双重循环（小循环）计算8*8=64个元素结果（最终C矩阵）
            for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
                #pragma unroll
                for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                    accum[thread_y][thread_x] += frag_a[j%2][thread_y] * frag_b[j%2][thread_x];  // register里进行计算
                }
            }
        }
        // ------------------------7次小循环结束---------------------------


        // ===================================================================
        // -------------------下面是针对最后1个小循环的专属逻辑-----------------------
        // 已知每次在进入大循环后，都使用了ldg_a_reg,ldg_b_reg存储了A_tile(128*8)和B_tile(8*128)
        // 那么我们就能很轻松的拿到每次大循环中第8次循环所需要的数据
        // 开始数据搬运 register 数组 --> shared memory
        if(tile_idx < K){
            #pragma unroll
            // A 寄存器数组 --> shared
            for ( int i = 0 ; i < BLOCK_SIZE_M ; i += A_TILE_ROW_STRIDE) {
                int ldg_index = i / A_TILE_ROW_STRIDE * 4;
                As[write_stage_idx][A_TILE_COL][A_TILE_ROW_START + i]  =ldg_a_reg[ldg_index];
                As[write_stage_idx][A_TILE_COL+1][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+1];
                As[write_stage_idx][A_TILE_COL+2][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+2];
                As[write_stage_idx][A_TILE_COL+3][A_TILE_ROW_START + i]=ldg_a_reg[ldg_index+3];
            }
            // B 寄存器数组 --> shared
            #pragma unroll
            for ( int i = 0 ; i < BLOCK_SIZE_K; i += B_TILE_ROW_STRIDE) {
                int ldg_index = i / B_TILE_ROW_STRIDE * 4;
                FETCH_FLOAT4(Bs[write_stage_idx][B_TILE_ROW_START + i][B_TILE_COL]) = FETCH_FLOAT4(ldg_b_reg[ldg_index]);
            }
            // use double buffer, only need one sync
            __syncthreads();
            // switch
            write_stage_idx ^= 1; //状态位反转，下个循环A[0]写，As[1]读
        }

        // A shared --> register
        #pragma unroll
        for (int thread_y = 0; thread_y < THREAD_SIZE_Y; thread_y += 4) {
            FETCH_FLOAT4(frag_a[0][thread_y]) = FETCH_FLOAT4(As[load_stage_idx^1][0][THREAD_SIZE_Y * ty + thread_y]);
        }
        // B shared --> register
        #pragma unroll
        for (int thread_x = 0; thread_x < THREAD_SIZE_X; thread_x += 4) {
            FETCH_FLOAT4(frag_b[0][thread_x]) = FETCH_FLOAT4(Bs[load_stage_idx^1][0][THREAD_SIZE_X * tx + thread_x]);
        }
        // compute last tile mma THREAD_SIZE_X x THREAD_SIZE_Y
        #pragma unroll
        for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
            #pragma unroll
            for (int thread_x = 0; thread_x < THREAD_SIZE_X; ++thread_x) {
                accum[thread_y][thread_x] += frag_a[1][thread_y] * frag_b[1][thread_x];
            }
        }
    }while(tile_idx< K);  //一共要经历2048/8=256次大循环

    // store back to C
    // 将register中的运算结果写回global memory
    #pragma unroll
    for (int thread_y = 0; thread_y < THREAD_SIZE_Y; ++thread_y) {
        #pragma unroll
        for (int thread_x = 0; thread_x < THREAD_SIZE_X; thread_x+=4) {
            FETCH_FLOAT4(C[OFFSET(
                BLOCK_SIZE_M * by + ty * THREAD_SIZE_Y + thread_y,
                BLOCK_SIZE_N * bx + tx * THREAD_SIZE_X + thread_x,
                N)]) = FETCH_FLOAT4(accum[thread_y][thread_x]);
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        printf("usage: ./main [M] [K] [N]\n");
        exit(0);
    }
    size_t M = atoi(argv[1]);
    size_t K = atoi(argv[2]);
    size_t N = atoi(argv[3]);

    assert( M%8 == 0); 
    assert( N%8 == 0); 
    assert( K%8 == 0); 

    // 为ABC矩阵分配cpu内存
    size_t bytes_A = sizeof(float) * M * K;
    size_t bytes_B = sizeof(float) * K * N;
    size_t bytes_C = sizeof(float) * M * N;
    float* h_A = (float*)malloc(bytes_A);
    float* h_B = (float*)malloc(bytes_B);
    float* h_C = (float*)malloc(bytes_C);
    float* h_C1 = (float*)malloc(bytes_C);

    // 为ABC矩阵分配gpu内存
    float* d_A;
    float* d_B;
    float* d_C;

    checkCudaErrors(cudaMalloc(&d_A, bytes_A));
    checkCudaErrors(cudaMalloc(&d_B, bytes_B));
    checkCudaErrors(cudaMalloc(&d_C, bytes_C));


    double msecPerMatrixMul[2] = {0, 0};
    double gigaFlops[2] = {0, 0};
    double flopsPerMatrixMul = 2.0 * M * N * K;

    // 定义bm, bn, bk, rm, rn；是否使用双缓冲
    const int BLOCK_SIZE_M = 128;
    const int BLOCK_SIZE_K = 8;
    const int BLOCK_SIZE_N = 128;
    const int THREAD_SIZE_X = 8;
    const int THREAD_SIZE_Y = 8;
    const bool ENABLE_DOUBLE_BUFFER = false;

    // 生成A矩阵
    for( int i = 0; i < M * K; i++ ){
        h_A[i] = i / 13;
    }

    // 生成B矩阵
    for( int i = 0; i < K * N; i++ ) {
        h_B[i] = i % 13;
    }

    // 矩阵搬运  cpu-->gpu
    checkCudaErrors(cudaMemcpy( d_A, h_A, bytes_A, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy( d_B, h_B, bytes_B, cudaMemcpyHostToDevice));
    
    // 开始计算流程（手搓的kernel）
    cudaEvent_t start, stop;
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));
    float msecTotal = 0;
    int nIter = 1000;  // 进行nTter次计算，取平均值

    checkCudaErrors(cudaMemcpy(d_C, h_C, bytes_C, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaEventRecord(start));
    for (int run = 0 ; run < nIter; run ++ ) {
        dim3 dimBlock(BLOCK_SIZE_N / THREAD_SIZE_X, BLOCK_SIZE_M / THREAD_SIZE_Y); //设置block中的线程排布
        dim3 dimGrid(N / BLOCK_SIZE_N, M / BLOCK_SIZE_M); // 设置grid中的block排布
        Sgemm<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_Y, THREAD_SIZE_X, ENABLE_DOUBLE_BUFFER> 
        <<< dimGrid, dimBlock >>>(d_A, d_B, d_C, M, N, K);  //调用kernel
    }
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, stop));
    // 结束计算流程

    // 矩阵搬运  gpu-->cpu
    checkCudaErrors(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost));

    msecPerMatrixMul[0] = msecTotal / nIter;  // 单次计算平均时长
    gigaFlops[0] = (flopsPerMatrixMul * 1.0e-9f) / (msecPerMatrixMul[0] / 1000.0f); //算力
    printf( "My gemm Performance= %.2f GFlop/s, Time= %.3f msec, Size= %.0f Ops,\n",
        gigaFlops[0],
        msecPerMatrixMul[0],
        flopsPerMatrixMul);

    // 对比部分 cublas
    cublasHandle_t blas_handle;  
    cublasCreate(&blas_handle);
    float alpha = 1.0;
    float beta = 0;
    checkCudaErrors(cudaMemcpy( d_C, h_C, bytes_C, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaEventRecord(start));
    for (int run = 0 ; run < nIter; run ++ ) {
        cublasSgemm (blas_handle, CUBLAS_OP_T, CUBLAS_OP_T, 
            M, N, K, &alpha, 
            d_A, K, d_B, N, &beta, d_C, N
        );
    }
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));
    checkCudaErrors(cudaEventElapsedTime(&msecTotal, start, stop));

    checkCudaErrors(cudaMemcpy( h_C1, d_C, bytes_C, cudaMemcpyDeviceToHost));

    msecPerMatrixMul[1] = msecTotal / nIter;
    gigaFlops[1] = (flopsPerMatrixMul * 1.0e-9f) / (msecPerMatrixMul[1] / 1000.0f);
    printf( "CuBlas Performance= %.2f GFlop/s, Time= %.3f msec, Size= %.0f Ops,\n",
        gigaFlops[1],
        msecPerMatrixMul[1],
        flopsPerMatrixMul);

    cublasDestroy(blas_handle); 
    
    // 计算结果是否正确
    double eps = 1.e-6;  // machine zero
    bool correct = true;
    for (int i = 0; i < M * N; i++) {
        int row = i / N;
        int col = i % N;
        double abs_err = fabs(h_C[i] - h_C1[col * M + row]);
        double dot_length = M;
        double abs_val = fabs(h_C[i]);
        double rel_err = abs_err / abs_val / dot_length;
        if (rel_err > eps) {
            printf("Error! Matrix[%05d]=%.8f, ref=%.8f error term is > %E\n",
                    i, h_C[i], h_C1[col * M + row], eps);
            correct = false;
            break;
        }
    }

    printf("%s\n", correct ? "Result= PASS" : "Result= FAIL");
    printf("ratio= %f\n", gigaFlops[0] / gigaFlops[1]);
    
    // Free Memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C1);
}
