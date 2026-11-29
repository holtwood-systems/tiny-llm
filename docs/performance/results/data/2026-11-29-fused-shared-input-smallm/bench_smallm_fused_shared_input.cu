#include "kernels/w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
using namespace tiny_llm;
static void ck(cudaError_t e,const char*s){if(e){fprintf(stderr,"%s: %s\n",s,cudaGetErrorString(e));exit(1);}}
__device__ __forceinline__ float redsum(float v){for(int o=16;o;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);return v;}

template<int MVAL>
__global__ void smallm_fused3_same_input(const half*__restrict__ input,
 const int8_t*__restrict__ w0,const half*__restrict__ s0,half*__restrict__ o0,int n0,
 const int8_t*__restrict__ w1,const half*__restrict__ s1,half*__restrict__ o1,int n1,
 const int8_t*__restrict__ w2,const half*__restrict__ s2,half*__restrict__ o2,int n2,
 int K,int gs){
 int warps=blockDim.x/32;
 int flat=blockIdx.x*warps+threadIdx.x/32;
 int total=n0+n1+n2;if(flat>=total)return;
 const int8_t*wt;const half*st;half*out;int col;
 if(flat<n0){wt=w0;st=s0;out=o0;col=flat;}
 else if(flat<n0+n1){wt=w1;st=s1;out=o1;col=flat-n0;}
 else{wt=w2;st=s2;out=o2;col=flat-n0-n1;}
 int lane=threadIdx.x&31,sr=(K+gs-1)/gs;float acc[MVAL];
 #pragma unroll
 for(int m=0;m<MVAL;m++)acc[m]=0;
 for(int k=lane;k<K;k+=32){
   float w=(float)wt[(size_t)col*K+k]*__half2float(st[(size_t)col*sr+k/gs]);
   #pragma unroll
   for(int m=0;m<MVAL;m++)acc[m]+=__half2float(input[(size_t)m*K+k])*w;
 }
 #pragma unroll
 for(int m=0;m<MVAL;m++){float x=redsum(acc[m]);if(lane==0)out[(size_t)m*(flat<n0?n0:(flat<n0+n1?n1:n2))+col]=__float2half(x);}
}

template<int MVAL>
__global__ void smallm_fused2_same_input(const half*__restrict__ input,
 const int8_t*__restrict__ w0,const half*__restrict__ s0,half*__restrict__ o0,int n0,
 const int8_t*__restrict__ w1,const half*__restrict__ s1,half*__restrict__ o1,int n1,
 int K,int gs){
 int warps=blockDim.x/32;
 int flat=blockIdx.x*warps+threadIdx.x/32;
 int total=n0+n1;if(flat>=total)return;
 const int8_t*wt;const half*st;half*out;int col,n;
 if(flat<n0){wt=w0;st=s0;out=o0;col=flat;n=n0;}else{wt=w1;st=s1;out=o1;col=flat-n0;n=n1;}
 int lane=threadIdx.x&31,sr=(K+gs-1)/gs;float acc[MVAL];
 #pragma unroll
 for(int m=0;m<MVAL;m++)acc[m]=0;
 for(int k=lane;k<K;k+=32){
   float w=(float)wt[(size_t)col*K+k]*__half2float(st[(size_t)col*sr+k/gs]);
   #pragma unroll
   for(int m=0;m<MVAL;m++)acc[m]+=__half2float(input[(size_t)m*K+k])*w;
 }
 #pragma unroll
 for(int m=0;m<MVAL;m++){float x=redsum(acc[m]);if(lane==0)out[(size_t)m*n+col]=__float2half(x);}
}

template<int MVAL> void launch3(const half*i,const int8_t*w0,const half*s0,half*o0,int n0,const int8_t*w1,const half*s1,half*o1,int n1,const int8_t*w2,const half*s2,half*o2,int n2,int K,int gs,cudaStream_t st){
 dim3 b(128),g((n0+n1+n2+3)/4);smallm_fused3_same_input<MVAL><<<g,b,0,st>>>(i,w0,s0,o0,n0,w1,s1,o1,n1,w2,s2,o2,n2,K,gs);
}
template<int MVAL> void launch2(const half*i,const int8_t*w0,const half*s0,half*o0,int n0,const int8_t*w1,const half*s1,half*o1,int n1,int K,int gs,cudaStream_t st){
 dim3 b(128),g((n0+n1+3)/4);smallm_fused2_same_input<MVAL><<<g,b,0,st>>>(i,w0,s0,o0,n0,w1,s1,o1,n1,K,gs);
}
struct W{int N,K;int8_t*w;half*s;};
int main(){
 constexpr int M=8,GS=128,LAYERS=24,REPLAYS=50,WARMUP=5;
 struct D{int N,K;} defs[]={{896,896},{128,896},{128,896},{896,896},{4864,896},{4864,896},{896,4864}};
 cudaStream_t st;ck(cudaStreamCreate(&st),"stream");
 std::vector<std::vector<W>> ws(LAYERS);std::mt19937 rng(20261129);std::uniform_int_distribution<int> wd(-3,3);
 for(int l=0;l<LAYERS;l++)for(auto d:defs){int sr=(d.K+GS-1)/GS;size_t wn=(size_t)d.N*d.K,sn=(size_t)d.N*sr;W x{d.N,d.K};ck(cudaMalloc(&x.w,wn),"w");ck(cudaMalloc(&x.s,sn*2),"s");std::vector<int8_t> hw(wn);for(auto &v:hw)v=(int8_t)wd(rng);ck(cudaMemcpy(x.w,hw.data(),wn,cudaMemcpyHostToDevice),"cw");std::vector<half> hs(sn,__float2half(.02f));ck(cudaMemcpy(x.s,hs.data(),sn*2,cudaMemcpyHostToDevice),"cs");ws[l].push_back(x);}
 half *i896,*i4864,*o896,*o128a,*o128b,*o4864a,*o4864b,*ref896,*ref128a,*ref128b,*ref4864a,*ref4864b;
 ck(cudaMalloc(&i896,(size_t)M*896*2),"i");ck(cudaMalloc(&i4864,(size_t)M*4864*2),"i2");
 ck(cudaMalloc(&o896,(size_t)M*896*2),"o");ck(cudaMalloc(&o128a,(size_t)M*128*2),"o");ck(cudaMalloc(&o128b,(size_t)M*128*2),"o");ck(cudaMalloc(&o4864a,(size_t)M*4864*2),"o");ck(cudaMalloc(&o4864b,(size_t)M*4864*2),"o");
 ck(cudaMalloc(&ref896,(size_t)M*896*2),"r");ck(cudaMalloc(&ref128a,(size_t)M*128*2),"r");ck(cudaMalloc(&ref128b,(size_t)M*128*2),"r");ck(cudaMalloc(&ref4864a,(size_t)M*4864*2),"r");ck(cudaMalloc(&ref4864b,(size_t)M*4864*2),"r");
 std::vector<half> hi((size_t)M*4864);std::uniform_real_distribution<float> hd(-.2,.2);for(auto &x:hi)x=__float2half(hd(rng));ck(cudaMemcpy(i896,hi.data(),(size_t)M*896*2,cudaMemcpyHostToDevice),"ci");ck(cudaMemcpy(i4864,hi.data(),(size_t)M*4864*2,cudaMemcpyHostToDevice),"ci2");
 auto separate=[&](int l){auto &w=ws[l];kernels::w8a16_matmul(i896,w[0].w,w[0].s,w[0].w,w[0].s,o896,M,896,896,GS,st);kernels::w8a16_matmul(i896,w[1].w,w[1].s,w[1].w,w[1].s,o128a,M,128,896,GS,st);kernels::w8a16_matmul(i896,w[2].w,w[2].s,w[2].w,w[2].s,o128b,M,128,896,GS,st);kernels::w8a16_matmul(i896,w[3].w,w[3].s,w[3].w,w[3].s,o896,M,896,896,GS,st);kernels::w8a16_matmul(i896,w[4].w,w[4].s,w[4].w,w[4].s,o4864a,M,4864,896,GS,st);kernels::w8a16_matmul(i896,w[5].w,w[5].s,w[5].w,w[5].s,o4864b,M,4864,896,GS,st);kernels::w8a16_matmul(i4864,w[6].w,w[6].s,w[6].w,w[6].s,o896,M,896,4864,GS,st);};
 auto fused=[&](int l){auto &w=ws[l];launch3<8>(i896,w[0].w,w[0].s,o896,896,w[1].w,w[1].s,o128a,128,w[2].w,w[2].s,o128b,128,896,GS,st);kernels::w8a16_matmul(i896,w[3].w,w[3].s,w[3].w,w[3].s,o896,M,896,896,GS,st);launch2<8>(i896,w[4].w,w[4].s,o4864a,4864,w[5].w,w[5].s,o4864b,4864,896,GS,st);kernels::w8a16_matmul(i4864,w[6].w,w[6].s,w[6].w,w[6].s,o896,M,896,4864,GS,st);};
 // bitwise check for layer0 q/k/v and gate/up against production separate kernels
 kernels::w8a16_matmul(i896,ws[0][0].w,ws[0][0].s,ws[0][0].w,ws[0][0].s,ref896,M,896,896,GS,st);
 kernels::w8a16_matmul(i896,ws[0][1].w,ws[0][1].s,ws[0][1].w,ws[0][1].s,ref128a,M,128,896,GS,st);
 kernels::w8a16_matmul(i896,ws[0][2].w,ws[0][2].s,ws[0][2].w,ws[0][2].s,ref128b,M,128,896,GS,st);
 kernels::w8a16_matmul(i896,ws[0][4].w,ws[0][4].s,ws[0][4].w,ws[0][4].s,ref4864a,M,4864,896,GS,st);
 kernels::w8a16_matmul(i896,ws[0][5].w,ws[0][5].s,ws[0][5].w,ws[0][5].s,ref4864b,M,4864,896,GS,st);
 fused(0);ck(cudaDeviceSynchronize(),"sync");
 auto cmp=[&](half*a,half*b,size_t n,const char*name){std::vector<half>x(n),y(n);cudaMemcpy(x.data(),a,n*2,cudaMemcpyDeviceToHost);cudaMemcpy(y.data(),b,n*2,cudaMemcpyDeviceToHost);size_t bad=0;for(size_t i=0;i<n;i++)if(x[i]!=y[i])bad++;printf("cmp,%s,bad,%zu\n",name,bad);};
 cmp(o896,ref896,(size_t)M*896,"q_or_o_shared");cmp(o128a,ref128a,(size_t)M*128,"k");cmp(o128b,ref128b,(size_t)M*128,"v");cmp(o4864a,ref4864a,(size_t)M*4864,"gate");cmp(o4864b,ref4864b,(size_t)M*4864,"up");
 auto graph_for=[&](bool use_fused){cudaGraph_t g;ck(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal),"begin");for(int l=0;l<LAYERS;l++){if(use_fused)fused(l);else separate(l);}ck(cudaStreamEndCapture(st,&g),"end");cudaGraphExec_t e;ck(cudaGraphInstantiate(&e,g,0),"inst");return e;};
 cudaGraphExec_t ge0=graph_for(false),ge1=graph_for(true);
 auto meas=[&](cudaGraphExec_t e){for(int q=0;q<WARMUP;q++)ck(cudaGraphLaunch(e,st),"w");ck(cudaStreamSynchronize(st),"ws");cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);cudaEventRecord(a,st);for(int q=0;q<REPLAYS;q++)ck(cudaGraphLaunch(e,st),"r");cudaEventRecord(b,st);cudaEventSynchronize(b);float ms;cudaEventElapsedTime(&ms,a,b);cudaEventDestroy(a);cudaEventDestroy(b);return ms/REPLAYS;};
 for(int r=0;r<5;r++){float a=meas(ge0),b=meas(ge1);printf("round,%d,separate,%.6f,fused,%.6f,speedup,%.3f\n",r,a,b,a/b);}
 return 0;
}
