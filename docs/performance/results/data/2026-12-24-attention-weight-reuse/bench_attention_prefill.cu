#include "attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s:%d %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)
using tiny_llm::kernels::attention_prefill;

float frand(unsigned *s){*s=*s*1664525u+1013904223u;return float((*s>>8)&0xffffff)/16777216.0f*2.0f-1.0f;}

int main(int argc,char**argv){
 const char*out=argc>1?argv[1]:"/tmp/prefill_bench.csv";
 FILE*fp=fopen(out,"w"); if(!fp)return 2;
 fprintf(fp,"seq_len,median_ms,min_ms\n");
 for(int seq:{32,64,128,256,448,512,1024}){
  constexpr int hq=14,hkv=2,hd=64;
  unsigned rng=1234+seq;
  std::vector<half> hqcpu(seq*hq*hd),hkcpu(seq*hkv*hd),hvcpu(seq*hkv*hd);
  for(auto&x:hqcpu)x=__float2half(frand(&rng));
  for(auto&x:hkcpu)x=__float2half(frand(&rng));
  for(auto&x:hvcpu)x=__float2half(frand(&rng));
  half *q,*k,*v,*o; CHECK(cudaMalloc(&q,hqcpu.size()*2));CHECK(cudaMalloc(&k,hkcpu.size()*2));CHECK(cudaMalloc(&v,hvcpu.size()*2));CHECK(cudaMalloc(&o,hqcpu.size()*2));
  CHECK(cudaMemcpy(q,hqcpu.data(),hqcpu.size()*2,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(k,hkcpu.data(),hkcpu.size()*2,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(v,hvcpu.data(),hvcpu.size()*2,cudaMemcpyHostToDevice));
  cudaEvent_t a,b;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
  for(int i=0;i<5;++i)attention_prefill(q,k,v,o,0.125f,hq,hkv,seq,hd,0);
  CHECK(cudaDeviceSynchronize());
  std::vector<float> samples;
  for(int round=0;round<7;++round){
   CHECK(cudaEventRecord(a));
   for(int i=0;i<10;++i)attention_prefill(q,k,v,o,0.125f,hq,hkv,seq,hd,0);
   CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
   float ms;CHECK(cudaEventElapsedTime(&ms,a,b));samples.push_back(ms/10);
  }
  std::sort(samples.begin(),samples.end());
  fprintf(fp,"%d,%.6f,%.6f\n",seq,samples[samples.size()/2],samples[0]);
  cudaEventDestroy(a);cudaEventDestroy(b);cudaFree(q);cudaFree(k);cudaFree(v);cudaFree(o);
 }
 fclose(fp);
}
