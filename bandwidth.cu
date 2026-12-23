#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void copy_kernel(const double* in, double* out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

__global__ void triad_kernel(const double* a, const double* b, const double* c, double* out, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i] * c[i];
}

int main(int argc, char** argv) {
    size_t n = argc > 1 ? (size_t)atoll(argv[1]) : (size_t)1 << 26;
    int reps = argc > 2 ? atoi(argv[2]) : 20;

    double *d_in, *d_out;
    cudaMalloc(&d_in, n * sizeof(double));
    cudaMalloc(&d_out, n * sizeof(double));
    cudaMemset(d_in, 0, n * sizeof(double));

    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);

    // warmup
    copy_kernel<<<grid, block>>>(d_in, d_out, n);
    cudaDeviceSynchronize();

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    // sustained copy bandwidth (read+write = 2 arrays)
    double copy_time = 0;
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(start);
        copy_kernel<<<grid, block>>>(d_in, d_out, n);
        cudaEventRecord(end);
        cudaEventSynchronize(end);
        float ms;
        cudaEventElapsedTime(&ms, start, end);
        copy_time += ms;
    }
    copy_time /= reps;

    // sustained triad bandwidth (read 3 + write 1 = 4 arrays)
    double triad_time = 0;
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(start);
        triad_kernel<<<grid, block>>>(d_in, d_in, d_in, d_out, n);
        cudaEventRecord(end);
        cudaEventSynchronize(end);
        float ms;
        cudaEventElapsedTime(&ms, start, end);
        triad_time += ms;
    }
    triad_time /= reps;

    size_t copy_bytes = 2ull * n * sizeof(double);
    size_t triad_bytes = 4ull * n * sizeof(double);
    double copy_bw = (double)copy_bytes / 1e9 / (copy_time / 1000.0);
    double triad_bw = (double)triad_bytes / 1e9 / (triad_time / 1000.0);

    printf("n=%zu reps=%d block=256 grid=%zu\n", n, reps, (size_t)grid.x);
    printf("copy:  time=%.3f ms bytes=%zu bandwidth=%.2f GB/s\n", copy_time, copy_bytes, copy_bw);
    printf("triad: time=%.3f ms bytes=%zu bandwidth=%.2f GB/s\n", triad_time, triad_bytes, triad_bw);

    // D3Q19 MRT logical: 19 components x 8 bytes read + write = 304 B per cell-update
    double max_updates = copy_bw * 1e9 / 304.0;
    printf("D3Q19 logical: 304 B/cell-update -> max updates/sec=%.3f M (bandwidth-bound ceiling)\n", max_updates / 1e6);

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
