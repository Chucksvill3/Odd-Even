/*
 * shared_mem_sort.cu
 *
 * This is the FIXED version of the Part 2 sort.
 *
 * The correct algorithm is:
 * 1. Run the shared memory tile sort kernel ONCE to sort all tiles.
 * 2. THEN, run the n-pass global odd-even sort to mix the
 * pre-sorted tiles.
 *
 * This avoids the N*2 synchronizations that killed performance.
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <limits.h>

// Error checking macro
#define CUDA_CHECK(err) { \
    cudaError_t err_ = (err); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(EXIT_FAILURE); \
    } \
}

// (Kernels and helper functions are unchanged)

void init_array(int *h_A, int n) {
    srand(42);
    for (int i = 0; i < n; i++) {
        h_A[i] = rand() % (n * 2);
    }
}

bool verify_sort(int *h_A, int n) {
    for (int i = 0; i < n - 1; i++) {
        if (h_A[i] > h_A[i + 1]) {
            fprintf(stderr, "[SHARED] Sort verification FAILED at index %d!\n", i);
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

__global__ void odd_even_sort_tile(int *d_A, int n, int TILE_SIZE) {
    extern __shared__ int s_tile[];
    int tid = threadIdx.x; 
    int block_start = blockIdx.x * TILE_SIZE; 

    for (int i = tid; i < TILE_SIZE; i += blockDim.x) {
        if (block_start + i < n) {
            s_tile[i] = d_A[block_start + i];
        } else {
            s_tile[i] = INT_MAX;
        }
    }
    __syncthreads(); 

    for (int p = 0; p < TILE_SIZE; p++) {
        int phase = p % 2;
        for (int i = tid; i < TILE_SIZE / 2; i += blockDim.x) {
            int idx = 2 * i + phase;
            if (idx < TILE_SIZE - 1) {
                if (s_tile[idx] > s_tile[idx + 1]) {
                    int temp = s_tile[idx];
                    s_tile[idx] = s_tile[idx + 1];
                    s_tile[idx + 1] = temp;
                }
            }
        }
        __syncthreads(); 
    }

    for (int i = tid; i < TILE_SIZE; i += blockDim.x) {
        if (block_start + i < n) {
            d_A[block_start + i] = s_tile[i];
        }
    }
}


// --- MAIN FUNCTION (FIXED) ---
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

    int BLOCK_SIZE_GLOBAL = 256;
    int num_blocks_global = (p_total_threads + BLOCK_SIZE_GLOBAL - 1) / BLOCK_SIZE_GLOBAL;

    int TILE_SIZE = 1024; 
    int BLOCK_SIZE_TILE = 256; 
    size_t shared_mem_size = TILE_SIZE * sizeof(int);
    int num_blocks_tile = (n + TILE_SIZE - 1) / TILE_SIZE;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    // --- (FIX) STEP A: Sort all tiles locally in shared memory ONCE ---
    odd_even_sort_tile<<<num_blocks_tile, BLOCK_SIZE_TILE, shared_mem_size>>>(d_A, n, TILE_SIZE);
    CUDA_CHECK(cudaGetLastError());
    
    // We MUST sync here to ensure Step A finishes before Step B starts
    // This is fast because it only happens ONCE.
    CUDA_CHECK(cudaDeviceSynchronize()); 

    // --- (FIX) STEP B: Perform 'n' global passes to mix the sorted tiles ---
    for (int p_pass = 0; p_pass < n; p_pass++) {
        int phase = p_pass % 2;
        odd_even_pass_global_stride<<<num_blocks_global, BLOCK_SIZE_GLOBAL>>>(d_A, n, phase, p_total_threads);
        CUDA_CHECK(cudaGetLastError());
        
        // NO SYNCHRONIZE INSIDE THE LOOP!
    }
    
    // Sync ONCE at the very end of all 'n' global passes.
    CUDA_CHECK(cudaDeviceSynchronize());
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    CUDA_CHECK(cudaMemcpy(h_A, d_A, size, cudaMemcpyDeviceToHost));

    // (Optional) Verify
    // verify_sort(h_A, n);

    printf("%.3f", milliseconds);

    free(h_A);
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    
    return 0;
}

