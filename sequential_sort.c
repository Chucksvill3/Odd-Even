#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <limits.h>

double get_time_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

void init_array(int *h_A, int n) {
    srand(42);
    for (int i = 0; i < n; i++) {
        h_A[i] = rand() % (n * 2);
    }
}

void sequential_odd_even_sort(int *h_A, int n) {
    for (int p = 0; p < n; p++) {
        int phase = p % 2;
        for (int i = phase; i < n - 1; i += 2) {
            if (h_A[i] > h_A[i + 1]) {
                int temp = h_A[i];
                h_A[i] = h_A[i + 1];
                h_A[i + 1] = temp;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <n>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    if (n <= 0) {
        fprintf(stderr, "Error: n must be a positive integer.\n");
        return 1;
    }

    size_t size = n * sizeof(int);
    int *h_A = (int*)malloc(size);
    if (!h_A) {
        fprintf(stderr, "Failed to allocate host memory.\n");
        return 1;
    }

    init_array(h_A, n);

    double start_time = get_time_ms();
    sequential_odd_even_sort(h_A, n);
    double end_time = get_time_ms();

    printf("%.3f", end_time - start_time);

    free(h_A);
    return 0;
}

