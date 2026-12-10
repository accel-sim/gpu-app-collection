#ifndef MAXFLOPS_FLOAT_DEF_H
#define MAXFLOPS_FLOAT_DEF_H

#include <algorithm>
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

#include "../../../hw_def/hw_def.h"

#define REPEAT_ITERS 1024

template <class T>
__global__ void max_flops(uint64_t *startClk, uint64_t *stopClk, T *data1,
                          T *data2, T *res) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  register T s1 = data1[gid];
  register T s2 = data2[gid];
  // Independent accumulators measure throughput rather than dependency latency.
  register T result0 = 0;
  register T result1 = 1;
  register T result2 = 2;
  register T result3 = 3;
  register T result4 = 4;
  register T result5 = 5;
  register T result6 = 6;
  register T result7 = 7;

  // synchronize all threads
  asm volatile("bar.sync 0;");

  // start timing
  uint64_t start = 0;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(start)::"memory");

  for (int j = 0; j < REPEAT_ITERS; ++j) {
    asm volatile("{\t\n"
                 "fma.rn.f32 %0, %8, %9, %0;\n\t"
                 "fma.rn.f32 %1, %8, %9, %1;\n\t"
                 "fma.rn.f32 %2, %8, %9, %2;\n\t"
                 "fma.rn.f32 %3, %8, %9, %3;\n\t"
                 "fma.rn.f32 %4, %8, %9, %4;\n\t"
                 "fma.rn.f32 %5, %8, %9, %5;\n\t"
                 "fma.rn.f32 %6, %8, %9, %6;\n\t"
                 "fma.rn.f32 %7, %8, %9, %7;\n\t"
                 "}"
                 : "+f"(result0), "+f"(result1), "+f"(result2), "+f"(result3),
                   "+f"(result4), "+f"(result5), "+f"(result6), "+f"(result7)
                 : "f"(s1), "f"(s2));
  }
  // synchronize all threads
  asm volatile("bar.sync 0;");

  // stop timing
  uint64_t stop = 0;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(stop)::"memory");

  // write time and data back to memory
  startClk[gid] = start;
  stopClk[gid] = stop;
  res[gid] = result0 + result1 + result2 + result3 +
             result4 + result5 + result6 + result7;
}

float fpu_max_flops() {
  // A single block executes on one SM, matching the reported per-SM throughput.
  config.BLOCKS_NUM = 1;
  config.TOTAL_THREADS = config.THREADS_PER_BLOCK;

  uint64_t *startClk = (uint64_t *)malloc(config.TOTAL_THREADS * sizeof(uint64_t));
  uint64_t *stopClk = (uint64_t *)malloc(config.TOTAL_THREADS * sizeof(uint64_t));
  float *data1 = (float *)malloc(config.TOTAL_THREADS * sizeof(float));
  float *data2 = (float *)malloc(config.TOTAL_THREADS * sizeof(float));
  float *res = (float *)malloc(config.TOTAL_THREADS * sizeof(float));

  uint64_t *startClk_g;
  uint64_t *stopClk_g;
  float *data1_g;
  float *data2_g;
  float *res_g;

  for (uint32_t i = 0; i < config.TOTAL_THREADS; i++) {
    data1[i] = (float)i;
    data2[i] = (float)i;
  }

  gpuErrchk(cudaMalloc(&startClk_g, config.TOTAL_THREADS * sizeof(uint64_t)));
  gpuErrchk(cudaMalloc(&stopClk_g, config.TOTAL_THREADS * sizeof(uint64_t)));
  gpuErrchk(cudaMalloc(&data1_g, config.TOTAL_THREADS * sizeof(float)));
  gpuErrchk(cudaMalloc(&data2_g, config.TOTAL_THREADS * sizeof(float)));
  gpuErrchk(cudaMalloc(&res_g, config.TOTAL_THREADS * sizeof(float)));

  gpuErrchk(cudaMemcpy(data1_g, data1, config.TOTAL_THREADS * sizeof(float),
                       cudaMemcpyHostToDevice));
  gpuErrchk(cudaMemcpy(data2_g, data2, config.TOTAL_THREADS * sizeof(float),
                       cudaMemcpyHostToDevice));

  // Warm up before collecting the clock interval used below.
  max_flops<float><<<config.BLOCKS_NUM, config.THREADS_PER_BLOCK>>>(startClk_g, stopClk_g,
                                                      data1_g, data2_g, res_g);
  gpuErrchk(cudaDeviceSynchronize());

  max_flops<float><<<config.BLOCKS_NUM, config.THREADS_PER_BLOCK>>>(startClk_g, stopClk_g,
                                                      data1_g, data2_g, res_g);
  gpuErrchk(cudaPeekAtLastError());

  gpuErrchk(cudaMemcpy(startClk, startClk_g, config.TOTAL_THREADS * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(stopClk, stopClk_g, config.TOTAL_THREADS * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(res, res_g, config.TOTAL_THREADS * sizeof(float),
                       cudaMemcpyDeviceToHost));

  float flops;
  uint64_t total_time =
      *std::max_element(stopClk, stopClk + config.TOTAL_THREADS) -
      *std::min_element(startClk, startClk + config.TOTAL_THREADS);
  flops = (float)(REPEAT_ITERS * config.TOTAL_THREADS * 8 * 2) /
          ((float)total_time);
  printf("FLOP per SM = %f (flop/clk/SM)\n", flops);
  printf("Total Clk number = %llu \n", (unsigned long long)total_time);

  return flops;
}

#endif
