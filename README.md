# cpu-matmul

a step-by-step c++ matrix multiplication engine demonstrating how ai inference runtimes (like llama.cpp) optimize performance on standard cpus.

## why it exists

ai models spend almost all their time multiplying massive grids of numbers. walking through memory naively starves the cpu cache. by applying mechanical sympathy—loop reordering, cache blocking, avx2 simd intrinsics, threading, and int8 quantization—we can achieve massive speedups on consumer hardware without gpus.

## build and run

compiled with full optimizations and avx2 support on windows:

```bash
# msvc
cl /O2 /arch:AVX2 /Fe:matmul.exe src\main.cpp
.\matmul.exe

# or via gcc/clang
clang++ -O3 -march=native -o matmul src/main.cpp
./matmul
```

## optimization steps

* **reordered loops:** switching from `i, j, k` to `i, k, j` forces straight-line contiguous memory reads.
* **cache tiling:** chunking the matrix into 64x64 blocks so the working set fits entirely in the l1/l2 cpu cache, preventing ram round-trips.
* **avx2 simd:** using `<immintrin.h>` `_mm256_fmadd_ps` to execute 8 fused multiply-adds in a single cpu instruction.
* **threading:** dividing the output rows equally across all logical cores via `std::thread`.
* **int8 quantization:** scaling 32-bit floats down to 8-bit integers (`scale = max / 127`), computing the dot product into a 32-bit accumulator, and scaling back. it drastically cuts memory bandwidth at the cost of slight precision loss.

## results

tested on amd ryzen 7 7730u multiplying two 1024x1024 matrices (median of 3 runs):

| mode | time | throughput | max error |
| :--- | :--- | :--- | :--- |
| naive loops | 15271.7 ms | 0.14 gflops | 0.00000 |
| reordered (`i,k,j`) | 698.7 ms | 3.07 gflops | 0.00000 |
| cache tiled (64) | 947.6 ms | 2.27 gflops | 0.00000 |
| avx2 simd | 308.5 ms | 6.96 gflops | 0.00000 |
| avx2 + threads | 69.4 ms | 30.94 gflops | 0.00000 |
| int8 quantized | 848.5 ms | 2.53 gflops | ~0.30 |

*note: cache tiling was slightly outpaced by simple reordering due to the ryzen 7's aggressive hardware prefetcher handling straight-line memory access efficiently. the int8 implementation is a scalar mathematical demonstration; a production implementation requires an `_mm256_maddubs_epi16` avx2 kernel to achieve theoretical peak throughput.*

## next steps

* writing a true avx2 kernel for the int8 quantized matrix.
* integrating memory-mapped weight loading directly from a `.gguf` file.
