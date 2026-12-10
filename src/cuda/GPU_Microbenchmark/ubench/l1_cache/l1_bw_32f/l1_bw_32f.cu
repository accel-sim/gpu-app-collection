/* This code is a modification of L1 cache benchmark from
"Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking":
 https://arxiv.org/pdf/1804.06826.pdf

 This benchmark measures the maximum read bandwidth of L1 cache for 64 bit
*/

#include <algorithm>
#include <assert.h>
#include <cuda.h>
#include <iostream>
#include <stdio.h>
#include <stdlib.h>

#define REPEAT_TIMES 4096
#include "../../../hw_def/hw_def.h"
// array size is half the L1 size (2) * float size (4)
#define ARRAY_SIZE 16384   // ARRAY_SIZE has to be less than L1_SIZE

__global__ void l1_bw(uint64_t *__restrict__ startClk,
                      uint64_t *__restrict__ stopClk, float *__restrict__ dsink,
                      const float *__restrict__ posArray)
{

  // thread index
  uint32_t tid = threadIdx.x;
  uint32_t uid = blockIdx.x * blockDim.x + tid;

  // a register to avoid compiler optimization
  float sink0 = 0;
  float sink1 = 0;
  float sink2 = 0;
  float sink3 = 0;

  // populate l1 cache to warm up
  for (uint32_t i = tid; i < ARRAY_SIZE; i += blockDim.x)
  {
    // float* ptr = &posArray[i];
    // use ca modifier to cache the load in L1
    asm volatile("{\t\n"
                 ".reg .f32 data;\n\t"
                 "ld.global.ca.f32 data, [%1];\n\t"
                 "add.f32 %0, data, %0;\n\t"
                 "}"
                 : "+f"(sink0)
                 : "l"(&posArray[i])
                 : "memory");
  }

  // synchronize all threads
  asm volatile("bar.sync 0;");

  // start timing
  uint64_t start = 0;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(start)::"memory");

  // load data from l1 cache and accumulate
  for (uint32_t j = 0; j < REPEAT_TIMES; j++)
  {
    uint32_t index = (tid + (j * warpSize * 4)) % ARRAY_SIZE;
    asm volatile("{\t\n"
                 ".reg .f32 data<4>;\n\t"
                 "ld.global.ca.f32 data0, [%4];\n\t"
                 "ld.global.ca.f32 data1, [%5];\n\t"
                 "ld.global.ca.f32 data2, [%6];\n\t"
                 "ld.global.ca.f32 data3, [%7];\n\t"
                 "add.f32 %0, data0, %0;\n\t"
                 "add.f32 %1, data1, %1;\n\t"
                 "add.f32 %2, data2, %2;\n\t"
                 "add.f32 %3, data3, %3;\n\t"
                 "}"
                 : "+f"(sink0), "+f"(sink1), "+f"(sink2), "+f"(sink3)
                 : "l"(&posArray[index]),
                   "l"(&posArray[(index + warpSize) % ARRAY_SIZE]),
                   "l"(&posArray[(index + 2 * warpSize) % ARRAY_SIZE]),
                   "l"(&posArray[(index + 3 * warpSize) % ARRAY_SIZE])
                 : "memory");
  }

  // synchronize all threads
  asm volatile("bar.sync 0;");

  // stop timing
  uint64_t stop = 0;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(stop)::"memory");

  // write time and data back to memory
  startClk[uid] = start;
  stopClk[uid] = stop;
  dsink[uid] = sink0 + sink1 + sink2 + sink3;
}

int main(int argc, char *argv[])
{

  initializeDeviceProp(0, argc, argv);

  assert(ARRAY_SIZE * sizeof(float) <
         L1_SIZE); // ARRAY_SIZE has to be less than L1_SIZE
  uint64_t *startClk = (uint64_t *)malloc(config.TOTAL_THREADS * sizeof(uint64_t));
  uint64_t *stopClk = (uint64_t *)malloc(config.TOTAL_THREADS * sizeof(uint64_t));
  float *posArray = (float *)malloc(ARRAY_SIZE * sizeof(float));
  float *dsink = (float *)malloc(config.TOTAL_THREADS * sizeof(float));

  uint64_t *startClk_g;
  uint64_t *stopClk_g;
  float *posArray_g;
  float *dsink_g;

  for (uint32_t i = 0; i < ARRAY_SIZE; i++)
    posArray[i] = (float)i;

  gpuErrchk(cudaMalloc(&startClk_g, config.TOTAL_THREADS * sizeof(uint64_t)));
  gpuErrchk(cudaMalloc(&stopClk_g, config.TOTAL_THREADS * sizeof(uint64_t)));
  gpuErrchk(cudaMalloc(&posArray_g, ARRAY_SIZE * sizeof(float)));
  gpuErrchk(cudaMalloc(&dsink_g, config.TOTAL_THREADS * sizeof(float)));

  gpuErrchk(cudaMemcpy(posArray_g, posArray, ARRAY_SIZE * sizeof(float),
                       cudaMemcpyHostToDevice));

  l1_bw<<<config.BLOCKS_NUM, config.THREADS_PER_BLOCK>>>(startClk_g, stopClk_g, dsink_g,
                                                         posArray_g);
  gpuErrchk(cudaPeekAtLastError());

  gpuErrchk(cudaMemcpy(startClk, startClk_g, config.TOTAL_THREADS * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(stopClk, stopClk_g, config.TOTAL_THREADS * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(dsink, dsink_g, config.TOTAL_THREADS * sizeof(float),
                       cudaMemcpyDeviceToHost));

  float bw, BW;
  uint64_t total_time;
  total_time = *std::max_element(&stopClk[0], &stopClk[config.TOTAL_THREADS]) -
               *std::min_element(&startClk[0], &startClk[config.TOTAL_THREADS]);
  // total_time = stopClk[0]-startClk[0];
  bw = (float)(REPEAT_TIMES * config.THREADS_PER_SM * 4 * 4) / ((float)total_time);
  BW = bw * config.CLK_FREQUENCY * 1000000 / 1024 / 1024 / 1024;
  std::cout << "L1 bandwidth = " << bw << "(byte/clk/SM), " << BW
            << "(GB/s/SM)\n";
  std::cout << "Total Clk number = " << total_time << "\n";

  return 0;
}
