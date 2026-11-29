#include "kernels/w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
using namespace tiny_llm;
static void ck(cudaError_t e,const char*s){if(e){fprintf(stderr,"%s: %s\n",s,cudaGetErrorString(e));exit(1);}}
struct GemmW{int N,K;int8_t*w;half*s;};
int main(){
 constexpr int M=8,GS=128,LAYERS=24,REPLAYS=50,WARMUP=5;
 cudaStream_t st;ck(cudaStreamCreate(&st),"stream");
 cudaStreamCaptureMode mode=cudaStreamCaptureModeGlobal;
 struct Shape{int N,K;const char*name;} defs[]={{896,896,"q"},{128,896,"k"},{128,896,"v"},{896,896,"o"},{4864,896,"gate"},{4864,896,"up"},{896,4864,"down"}};
 std::vector<std::vector<GemmW>> weights(LAYERS);
 std::mt19937 rng(20261129);std::uniform_int_distribution<int> wd(-3,3);
 for(int l=0;l<LAYERS;l++){
   for(auto d:defs){
     int sr=(d.K+GS-1)/GS;size_t wn=(size_t)d.N*d.K,sn=(size_t)d.N*sr;
     GemmW g{d.N,d.K,nullptr,nullptr};ck(cudaMalloc(&g.w,wn),"w");ck(cudaMalloc(&g.s,sn*2),"s");
     std::vector<int8_t> hw(wn);for(auto &x:hw)x=(int8_t)wd(rng);ck(cudaMemcpy(g.w,hw.data(),wn,cudaMemcpyHostToDevice),"hw");
     std::vector<half> hs(sn,__float2half(.02f));ck(cudaMemcpy(g.s,hs.data(),sn*2,cudaMemcpyHostToDevice),"hs");
     weights[l].push_back(g);
   }
 }
 half *in896,*in4864,*out896,*out128,*out4864;
 ck(cudaMalloc(&in896,(size_t)M*896*2),"i896");ck(cudaMalloc(&in4864,(size_t)M*4864*2),"i4864");
 ck(cudaMalloc(&out896,(size_t)M*896*2),"o896");ck(cudaMalloc(&out128,(size_t)M*128*2),"o128");ck(cudaMalloc(&out4864,(size_t)M*4864*2),"o4864");
 ck(cudaMemset(in896,0,(size_t)M*896*2),"mi");ck(cudaMemset(in4864,0,(size_t)M*4864*2),"mi2");
 auto launch_layer=[&](int l){
   auto &w=weights[l];
   kernels::w8a16_matmul(in896,w[0].w,w[0].s,w[0].w,w[0].s,out896,M,w[0].N,w[0].K,GS,st);
   kernels::w8a16_matmul(in896,w[1].w,w[1].s,w[1].w,w[1].s,out128,M,w[1].N,w[1].K,GS,st);
   kernels::w8a16_matmul(in896,w[2].w,w[2].s,w[2].w,w[2].s,out128,M,w[2].N,w[2].K,GS,st);
   kernels::w8a16_matmul(in896,w[3].w,w[3].s,w[3].w,w[3].s,out896,M,w[3].N,w[3].K,GS,st);
   kernels::w8a16_matmul(in896,w[4].w,w[4].s,w[4].w,w[4].s,out4864,M,w[4].N,w[4].K,GS,st);
   kernels::w8a16_matmul(in896,w[5].w,w[5].s,w[5].w,w[5].s,out4864,M,w[5].N,w[5].K,GS,st);
   kernels::w8a16_matmul(in4864,w[6].w,w[6].s,w[6].w,w[6].s,out896,M,w[6].N,w[6].K,GS,st);
 };
 ck(cudaStreamBeginCapture(st,mode),"begin");
 for(int l=0;l<LAYERS;l++)launch_layer(l);
 cudaGraph_t graph;ck(cudaStreamEndCapture(st,&graph),"end");
 cudaGraphExec_t exec;ck(cudaGraphInstantiate(&exec,graph,0),"inst");
 for(int i=0;i<WARMUP;i++)ck(cudaGraphLaunch(exec,st),"warm");
 ck(cudaStreamSynchronize(st),"wsync");
 cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);cudaEventRecord(a,st);
 for(int i=0;i<REPLAYS;i++)ck(cudaGraphLaunch(exec,st),"rep");
 cudaEventRecord(b,st);cudaEventSynchronize(b);
 float ms;cudaEventElapsedTime(&ms,a,b);
 printf("replays,%d,total_ms,%.6f,ms_per_replay,%.6f,us_per_layer,%.3f\n",REPLAYS,ms,ms/REPLAYS,ms*1000.0/(REPLAYS*LAYERS));
 return 0;
}
