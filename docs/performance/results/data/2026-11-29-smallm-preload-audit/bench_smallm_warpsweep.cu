#include "kernels/w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
using namespace tiny_llm;
static void ck(cudaError_t e,const char*s){if(e){fprintf(stderr,"%s %s\n",s,cudaGetErrorString(e));exit(1);}}
__device__ __forceinline__ float redsum(float v){for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}
template<int MVAL>
__global__ void smallm_same(const half*__restrict__ input,const int8_t*__restrict__ wt,const half*__restrict__ st,half*__restrict__ out,int N,int K,int gs){
 int warps=blockDim.x/32,col=blockIdx.x*warps+threadIdx.x/32;if(col>=N)return;
 int lane=threadIdx.x&31,sr=(K+gs-1)/gs;float acc[MVAL];
 #pragma unroll
 for(int m=0;m<MVAL;m++)acc[m]=0;
 for(int k=lane;k<K;k+=32){
   float w=(float)wt[(size_t)col*K+k]*__half2float(st[(size_t)col*sr+k/gs]);
   #pragma unroll
   for(int m=0;m<MVAL;m++)acc[m]+=__half2float(input[(size_t)m*K+k])*w;
 }
 #pragma unroll
 for(int m=0;m<MVAL;m++){float s=redsum(acc[m]);if(lane==0)out[(size_t)m*N+col]=__float2half(s);}
}
template<int MVAL>
void launch_same(const half*i,const int8_t*w,const half*s_,half*o,int N,int K,int gs,int warps,cudaStream_t st){
 dim3 block(warps*32),grid((N+warps-1)/warps);smallm_same<MVAL><<<grid,block,0,st>>>(i,w,s_,o,N,K,gs);
}
int main(){
 struct Shape{int N,K;const char*name;} shapes[]={{896,896,"qo"},{128,896,"kv"},{4864,896,"gateup"},{896,4864,"down"}};
 constexpr int M=8,GS=128;
 printf("shape,N,K,warps1,warps2,warps4,warps8,maxdiff1,maxdiff2,maxdiff4,maxdiff8\n");
 for(auto sh:shapes){
   int N=sh.N,K=sh.K,sr=(K+GS-1)/GS;size_t in_n=(size_t)M*K,w_n=(size_t)N*K,s_n=(size_t)N*sr,o_n=(size_t)M*N;
   std::vector<half> hi(in_n),hs(s_n);std::vector<int8_t> hw(w_n);
   std::mt19937 g(123+N+K);std::uniform_real_distribution<float>d(-.5f,.5f);std::uniform_int_distribution<int>di(-127,127);
   for(auto &x:hi)x=__float2half(d(g));for(auto &x:hs)x=__float2half(.01f+.01f*fabsf(d(g)));for(auto &x:hw)x=(int8_t)di(g);
   half *di8,*ds,*do1,*do2;int8_t *dw;ck(cudaMalloc(&di8,in_n*2),"a");ck(cudaMalloc(&ds,s_n*2),"b");ck(cudaMalloc(&do1,o_n*2),"c");ck(cudaMalloc(&do2,o_n*2),"c");ck(cudaMalloc(&dw,w_n),"d");
   ck(cudaMemcpy(di8,hi.data(),in_n*2,cudaMemcpyHostToDevice),"c");ck(cudaMemcpy(ds,hs.data(),s_n*2,cudaMemcpyHostToDevice),"c");ck(cudaMemcpy(dw,hw.data(),w_n,cudaMemcpyHostToDevice),"c");
   kernels::w8a16_matmul(di8,dw,ds,dw,ds,do1,M,N,K,GS);launch_same<8>(di8,dw,ds,do2,N,K,GS,4,0);ck(cudaDeviceSynchronize(),"sync");
   std::vector<half> a(o_n),b(o_n);cudaMemcpy(a.data(),do1,o_n*2,cudaMemcpyDeviceToHost);cudaMemcpy(b.data(),do2,o_n*2,cudaMemcpyDeviceToHost);
   float base_mx=0;for(size_t i=0;i<o_n;i++)base_mx=fmaxf(base_mx,fabsf(__half2float(a[i])-__half2float(b[i])));
   auto meas=[&](int warps){cudaEvent_t x,y;cudaEventCreate(&x);cudaEventCreate(&y);for(int q=0;q<20;q++)launch_same<8>(di8,dw,ds,do2,N,K,GS,warps,0);ck(cudaDeviceSynchronize(),"w");cudaEventRecord(x);for(int q=0;q<200;q++)launch_same<8>(di8,dw,ds,do2,N,K,GS,warps,0);cudaEventRecord(y);cudaEventSynchronize(y);float ms;cudaEventElapsedTime(&ms,x,y);cudaEventDestroy(x);cudaEventDestroy(y);return ms/200;};
   float r[4];int wi=0;for(int w:{1,2,4,8})r[wi++]=meas(w);
   printf("%s,%d,%d,%.6f,%.6f,%.6f,%.6f,%g,%g,%g,%g\n",sh.name,N,K,r[0],r[1],r[2],r[3],base_mx,base_mx,base_mx,base_mx);
   cudaFree(di8);cudaFree(ds);cudaFree(do1);cudaFree(do2);cudaFree(dw);
 }
}
