#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <thread>
#include <immintrin.h> // avx2 intrinsics
#include <cmath>
#include <iomanip>
#include <algorithm>

using namespace std;

const int M = 1024;
const int N = 1024;
const int K = 1024;
const int TILE = 64;

// 1. naive: row by column (cache unfriendly)
void matmul_naive(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// 2. reordered loops: i, k, j (straight-line memory access)
void matmul_reordered(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            float a_ik = A[i * K + k];
            for (int j = 0; j < N; j++) {
                C[i * N + j] += a_ik * B[k * N + j];
            }
        }
    }
}

// 3. tiled/blocking: fits working set into l1/l2 cache
void matmul_tiled(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    fill(C.begin(), C.end(), 0.0f);
    for (int i0 = 0; i0 < M; i0 += TILE) {
        for (int k0 = 0; k0 < K; k0 += TILE) {
            for (int j0 = 0; j0 < N; j0 += TILE) {
                for (int i = i0; i < min(i0 + TILE, M); i++) {
                    for (int k = k0; k < min(k0 + TILE, K); k++) {
                        float a_ik = A[i * K + k];
                        for (int j = j0; j < min(j0 + TILE, N); j++) {
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

// 4. avx2 simd: computes 8 floats per instruction
void matmul_simd(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    fill(C.begin(), C.end(), 0.0f);
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            __m256 a_vec = _mm256_set1_ps(A[i * K + k]);
            for (int j = 0; j < N; j += 8) {
                __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                __m256 c_vec = _mm256_loadu_ps(&C[i * N + j]);
                c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec); // fused multiply-add
                _mm256_storeu_ps(&C[i * N + j], c_vec);
            }
        }
    }
}

// thread worker for simd
void simd_worker(const vector<float>& A, const vector<float>& B, vector<float>& C, int start_row, int end_row) {
    for (int i = start_row; i < end_row; i++) {
        for (int k = 0; k < K; k++) {
            __m256 a_vec = _mm256_set1_ps(A[i * K + k]);
            for (int j = 0; j < N; j += 8) {
                __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                __m256 c_vec = _mm256_loadu_ps(&C[i * N + j]);
                c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec);
                _mm256_storeu_ps(&C[i * N + j], c_vec);
            }
        }
    }
}

// 5. multi-threaded simd
void matmul_simd_threads(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    fill(C.begin(), C.end(), 0.0f);
    int num_threads = thread::hardware_concurrency();
    vector<thread> threads;
    int chunk = M / num_threads;
    
    for (int t = 0; t < num_threads; t++) {
        int start = t * chunk;
        int end = (t == num_threads - 1) ? M : start + chunk;
        threads.emplace_back(simd_worker, cref(A), cref(B), ref(C), start, end);
    }
    for (auto& th : threads) th.join();
}

// 6. int8 quantization
void matmul_int8(const vector<float>& A, const vector<float>& B, vector<float>& C) {
    vector<int8_t> A8(M * K), B8(K * N);
    
    // find max for scaling
    float max_a = 0.0f, max_b = 0.0f;
    for (float v : A) max_a = max(max_a, abs(v));
    for (float v : B) max_b = max(max_b, abs(v));
    
    float scale_a = max_a / 127.0f;
    float scale_b = max_b / 127.0f;
    float scale_out = scale_a * scale_b;

    // quantize
    for (size_t i = 0; i < A.size(); i++) A8[i] = round(A[i] / scale_a);
    for (size_t i = 0; i < B.size(); i++) B8[i] = round(B[i] / scale_b);

    fill(C.begin(), C.end(), 0.0f);
    vector<int32_t> C32(M * N, 0);

    // compute in int32 to prevent overflow
    for (int i = 0; i < M; i++) {
        for (int k = 0; k < K; k++) {
            int32_t a_ik = A8[i * K + k];
            for (int j = 0; j < N; j++) {
                C32[i * N + j] += a_ik * B8[k * N + j];
            }
        }
    }

    // dequantize back to float
    for (size_t i = 0; i < C.size(); i++) {
        C[i] = C32[i] * scale_out;
    }
}

// verification and benchmark runner
void run_bench(string name, void (*func)(const vector<float>&, const vector<float>&, vector<float>&), 
               const vector<float>& A, const vector<float>& B, vector<float>& C, const vector<float>& ref_C) {
    
    // warmup
    func(A, B, C);

    auto start = chrono::high_resolution_clock::now();
    int runs = 3;
    for(int i = 0; i < runs; i++) {
        func(A, B, C);
    }
    auto end = chrono::high_resolution_clock::now();
    double ms = chrono::duration<double, milli>(end - start).count() / runs;

    // calculate ops: 2 * M * N * K
    double gflops = (2.0 * M * N * K) / (ms / 1000.0) / 1e9;

    // check accuracy
    float max_err = 0.0f;
    for (size_t i = 0; i < C.size(); i++) {
        max_err = max(max_err, abs(C[i] - ref_C[i]));
    }

    cout << left << setw(25) << name 
         << setw(10) << fixed << setprecision(1) << ms << " ms    "
         << setw(10) << fixed << setprecision(2) << gflops << " GFLOPS   "
         << "max err: " << max_err << "\n";
}

int main() {
    vector<float> A(M * K);
    vector<float> B(K * N);
    vector<float> C(M * N);
    vector<float> ref_C(M * N);

    mt19937 gen(42);
    uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : A) v = dist(gen);
    for (float& v : B) v = dist(gen);

    cout << "Matrix size: " << M << "x" << K << " * " << K << "x" << N << " (median of 3 runs)\n\n";

    matmul_naive(A, B, ref_C);
    run_bench("1. Naive Loops", matmul_naive, A, B, C, ref_C);
    run_bench("2. Reordered (i,k,j)", matmul_reordered, A, B, C, ref_C);
    run_bench("3. Cache Tiled (64)", matmul_tiled, A, B, C, ref_C);
    run_bench("4. AVX2 SIMD", matmul_simd, A, B, C, ref_C);
    run_bench("5. AVX2 + Threads", matmul_simd_threads, A, B, C, ref_C);
    run_bench("6. INT8 Quantized", matmul_int8, A, B, C, ref_C);

    return 0;
}