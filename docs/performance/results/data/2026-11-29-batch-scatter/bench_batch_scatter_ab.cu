#include "kernels/paged_kv.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
using namespace tiny_llm;
static void ck(cudaError_t e,const char*s){if(e){fprintf(stderr,"%s %s\n",s,cudaGetErrorString(e));exit(1);}}
int main(){
 const int B=8,L=24,chunk=128,stride=8,bs=16,blocks=8,pooln=blocks*bs*chunk;
 half *sk,*sv,*pk,*pv; int *bt,*pos;
 ck(cudaMalloc(&sk,B*chunk*2),"sk");ck(cudaMalloc(&sv,B*chunk*2),"sv");ck(cudaMalloc(&pk,pooln*2),"pk");ck(cudaMalloc(&pv,pooln*2),"pv");ck(cudaMalloc(&bt,B*stride*4),"bt");ck(cudaMalloc(&pos,B*4),"pos");
 ck(cudaMemset(sk,0,B*chunk*2),"z");ck(cudaMemset(sv,0,B*chunk*2),"z");ck(cudaMemset(bt,0,B*stride*4),"z");ck(cudaMemset(pos,0,B*4),"z");
 cudaStream_t st;ck(cudaStreamCreate(&st),"st");
 auto measure=[&](bool batched){
   cudaGraph_t g;ck(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal),"cap");
   for(int l=0;l<L;l++){
     if(batched) kernels::paged_scatter_blocks_kv_batch_dev(sk,pk,sv,pv,bt,B,stride,pos,bs,chunk,blocks,st);
     else for(int r=0;r<B;r++) kernels::paged_scatter_blocks_kv_dev(sk+r*chunk,pk,sv+r*chunk,pv,bt+r*stride,1,pos+r,bs,chunk,blocks,st);
   }
   ck(cudaStreamEndCapture(st,&g),"end");cudaGraphExec_t ge;ck(cudaGraphInstantiate(&ge,g,0),"inst");
   for(int i=0;i<20;i++) ck(cudaGraphLaunch(ge,st),"warm");ck(cudaStreamSynchronize(st),"sw");
   cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);cudaEventRecord(a,st);
   for(int i=0;i<500;i++) ck(cudaGraphLaunch(ge,st),"launch");
   cudaEventRecord(b,st);cudaEventSynchronize(b);float ms=0;cudaEventElapsedTime(&ms,a,b);
   cudaGraphExecDestroy(ge);cudaGraphDestroy(g);cudaEventDestroy(a);cudaEventDestroy(b);return ms/500;
 };
 float row=measure(false),bat=measure(true);
 printf("rowwise_ms,batched_ms,speedup,per_layer_saved_us\n%.6f,%.6f,%.3f,%.3f\n",row,bat,row/bat,(row-bat)*1000/L);
}
