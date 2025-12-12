#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <limits.h>

#define CUDA_CHECK(err) { \
    cudaError_t err_ = (err); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(EXIT_FAILURE); \
    } \
}

void init_array(int *h_A, int n) {
    srand(42);
    for (int i = 0; i < n; i++) {
        h_A[i] = rand() % (n * 2);
    }
}

bool verify_sort(int *h_A, int n) {
    for (int i = 0; i < n - 1; i++) {
        if (h_A[i] > h_A[i + 1]) {
            fprintf(stderr, "[GLOBAL] Sort verification FAILED at index %d!\n", i);
            return false;
        }
    }
    return true;
}

__global__ void odd_even_pass_global_stride(int *d_A, int n, int phase, int p_total_threads) {
    
    int comparison_start_index = blockIdx.x * blockDim.x + threadIdx.x;
    
    int total_comparisons = (n + 1) / 2;

    for (int i = comparison_start_index; i < total_comparisons; i += p_total_threads) {
        
        int idx = 2 * i + phase;

        if (idx < n - 1) {
            if (d_A[idx] > d_A[idx + 1]) {
                int temp = d_A[idx];
                d_A[idx] = d_A[idx + 1];
                d_A[idx + 1] = temp;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <n> <p_total_threads>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int p_total_threads = atoi(argv[2]); 

    if (n <= 0 || p_total_threads <= 0) {
        fprintf(stderr, "Error: n and p must be positive integers.\n");
        return 1;
    }

    size_t size = n * sizeof(int);
    int *h_A = (int*)malloc(size);
    if (!h_A) {
        fprintf(stderr, "Failed to allocate host memory.\n");
        return 1;
    }

    init_array(h_A, n);

    int *d_A = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_A, size));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));

    int BLOCK_SIZE = 256;
    int num_blocks = (p_total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    for (int p_pass = 0; p_pass < n; p_pass++) {
        int phase = p_pass % 2;
        
        odd_even_pass_global_stride<<<num_blocks, BLOCK_SIZE>>>(d_A, n, phase, p_total_threads);
        
        CUDA_CHECK(cudaGetLastError());
    }
    
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    CUDA_CHECK(cudaMemcpy(h_A, d_A, size, cudaMemcpyDeviceToHost));

    printf("%.3f", milliseconds);

    free(h_A);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return 0;
}

