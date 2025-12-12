#!/bin/bash

# This script compiles all three sort programs and runs a benchmark.
# It loops through different array sizes (n) and different thread counts (p).
# The results are saved to "results.csv".

echo "--- Starting Benchmark ---"

# --- 1. Compile all programs ---
echo "Compiling sequential_sort.c..."
gcc sequential_sort.c -o seq_sort -O3 -lrt

echo "Compiling global_mem_sort.cu..."
nvcc global_mem_sort.cu -o global_sort -O3

echo "Compiling shared_mem_sort.cu..."
nvcc shared_mem_sort.cu -o shared_sort -O3

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi
echo "All programs compiled successfully."


N_VALS=(1024 32768 262144 1048576)

# Thread divisors: for p = n/2, n/4, n/8
P_DIVISORS=(2 4 8)

# --- 3. Create Results File ---
RESULT_FILE="results.csv"
echo "n,p,p_divisor,cpu_ms,global_mem_ms,shared_mem_ms" > $RESULT_FILE
echo "Running benchmarks... results will be saved to $RESULT_FILE"
echo "This will take a significant amount of time, especially for n=2^20."

# --- 4. Run Nested Loops ---
for n in "${N_VALS[@]}"
do
    echo "--- Testing n = $n ---"
    
   
    echo "  Running sequential CPU..."
    CPU_TIME=$(./seq_sort $n)

    for p_div in "${P_DIVISORS[@]}"
    do
        # Calculate 'p' (total threads)
        p=$((n / p_div))
        
        echo "  Running p = n/$p_div ($p threads)..."
        
        # Run Global Memory version
        GLOBAL_TIME=$(./global_sort $n $p)
        
        # Run Shared Memory version
        SHARED_TIME=$(./shared_sort $n $p)
        
        # Write all results for this row to the CSV
        echo "$n,$p,$p_div,$CPU_TIME,$GLOBAL_TIME,$SHARED_TIME" >> $RESULT_FILE
    done
done

echo "--- Benchmark Complete ---"
echo "Results saved to $RESULT_FILE"
