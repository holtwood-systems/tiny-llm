#include "kernels/w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <random>
using namespace tiny_llm;
__device__ __forceinline__ float red(float v){for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}
template<int MVAL>
__global__ void fp16_smallm(const half*__restrict__ x,const half*__restrict__ wt,half*__restrict__ y,int N,int K){
 int wps=blockDim.x/32,col=blockIdx.x*wps+threadIdx.x/32;if(col>=N)return;int lane=threadIdx.x&31;float acc[MVAL];
 #pragma unroll
 for(int m=0;m<MVAL;m++)acc[m]=0;
 for(int k=lane;k<K;k+=32){float w=__half2float(wt[(size_t)col*K+k]);
 #pragma unroll
 for(int m=0;m<MVAL;m++)acc[m]+=__half2float(x[(size_t)m*K+k])*w;}
 #pragma unroll
 for(int m=0;m<MVAL;m++){float s=red(acc[m]);if(!lane)y[(size_t)m*N+col]=__float2half(s);}
}
template<int M> void launch(const half*x,const half*w,half*y,int N,int K,cudaStream_t st){dim3 b(128),g((N+3)/4);fp16_smallm<M><<<g,b,0,st>>>(x,w,y,N,K);}
int main(){
 for(int N:{32768,65536}){constexpr int M=8,K=896;size_t xn=M*K,wn=(size_t)N*K,yn=(size_t)M*N;half *x,*w,*y,*r;cudaMalloc(&x,xn*2);cudaMalloc(&w,wn*2);cudaMalloc(&y,yn*2);cudaMalloc(&r,yn*2);
 std::vector<half> hx(xn),hw(wn);std::mt19937 g(1);std::uniform_real_distribution<float>d(-.1,.1);for(auto&v:hx)v=__float2half(d(g));for(auto&v:hw)v=__float2half(d(g));cudaMemcpy(x,hx.data(),xn*2,cudaMemcpyHostToDevice);cudaMemcpy(w,hw.data(),wn*2,cudaMemcpyHostToDevice);
 kernels::fp16_matmul(x,w,w,r,M,N,K);launch<M>(x,w,y,N,K,0);cudaDeviceSynchronize();std::vector<half>a(yn),b(yn);cudaMemcpy(a.data(),r,yn*2,cudaMemcpyDeviceToHost);cudaMemcpy(b.data(),y,yn*2,cudaMemcpyDeviceToHost);size_t bad=0;for(size_t i=0;i<yn;i++)bad+=a[i]!=b[i];
 auto meas=[&](int z){cudaEvent_t p,q;cudaEventCreate(&p);cudaEventCreate(&q);for(int i=0;i<3;i++){if(z)launch<M>(x,w,y,N,K,0);else kernels::fp16_matmul(x,w,w,r,M,N,K);}cudaDeviceSynchronize();cudaEventRecord(p);for(int i=0;i<20;i++){if(z)launch<M>(x,w,y,N,K,0);else kernels::fp16_matmul(x,w,w,r,M,N,K);}cudaEventRecord(q);cudaEventSynchronize(q);float ms;cudaEventElapsedTime(&ms,p,q);return ms/20;};
 float a0=meas(0),a1=meas(1);printf("N,%d,bad,%zu,old,%.6f,smallm,%.6f,speedup,%.3f\n",N,bad,a0,a1,a0/a1);cudaFree(x);cudaFree(w);cudaFree(y);cudaFree(r);}
}
