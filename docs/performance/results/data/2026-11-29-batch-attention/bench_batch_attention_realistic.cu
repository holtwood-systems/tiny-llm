#include "kernels/attention.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace tiny_llm;
static void ck(cudaError_t e,const char*s){if(e){fprintf(stderr,"%s %s\n",s,cudaGetErrorString(e));exit(1);}}
int main(){
 const int B=8,L=24,Hq=14,Hkv=2,D=64,BS=16,NB=512,TS=64,S=8,LEN=512;
 const int qn=B*Hq*D,kv=Hkv*D,pooln=NB*BS*kv,pn=B*Hq*S*(2+D);
 half *q,*kp,*vp,*o; int *bt,*lens; float *part;
 ck(cudaMalloc(&q,qn*2),"q");ck(cudaMalloc(&kp,(size_t)pooln*2),"kp");ck(cudaMalloc(&vp,(size_t)pooln*2),"vp");ck(cudaMalloc(&o,qn*2),"o");ck(cudaMalloc(&bt,B*TS*4),"bt");ck(cudaMalloc(&lens,B*4),"lens");ck(cudaMalloc(&part,(size_t)pn*4),"part");
 std::vector<half> hqbuf(qn),hkbuf(pooln),hvbuf(pooln);
 for(int i=0;i<qn;i++)hqbuf[i]=__float2half((i%97-48)*0.001f);
 for(size_t i=0;i<(size_t)pooln;i++){hkbuf[i]=__float2half((i%89-44)*0.001f);hvbuf[i]=__float2half((i%83-41)*0.001f);}
 ck(cudaMemcpy(q,hqbuf.data(),qn*2,cudaMemcpyHostToDevice),"cq");ck(cudaMemcpy(kp,hkbuf.data(),(size_t)pooln*2,cudaMemcpyHostToDevice),"ckp");ck(cudaMemcpy(vp,hvbuf.data(),(size_t)pooln*2,cudaMemcpyHostToDevice),"cvp");
 std::vector<int> tb(B*TS,0);for(int r=0;r<B;r++)for(int b=0;b<TS;b++)tb[r*TS+b]=(r*32+b)%NB;
 ck(cudaMemcpy(bt,tb.data(),B*TS*4,cudaMemcpyHostToDevice),"ct");
 int hv[B];for(int i=0;i<B;i++)hv[i]=LEN;ck(cudaMemcpy(lens,hv,B*4,cudaMemcpyHostToDevice),"cp");
 cudaStream_t st;ck(cudaStreamCreate(&st),"st");float scale=.125f;
 auto measure=[&](bool batched){
  cudaGraph_t g;ck(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal),"cap");
  for(int l=0;l<L;l++){
   if(batched) kernels::attention_decode_paged_splitkv_batch(q,kp,vp,bt,o,scale,B,Hq,Hkv,D,lens,BS,NB,TS,TS,part,S,st);
   else for(int r=0;r<B;r++) kernels::attention_decode_paged_splitkv(q+r*Hq*D,kp,vp,bt+r*TS,o+r*Hq*D,scale,Hq,Hkv,D,lens+r,BS,NB,TS,part,S,st);
  }
  ck(cudaStreamEndCapture(st,&g),"end");cudaGraphExec_t ge;ck(cudaGraphInstantiate(&ge,g,0),"inst");
  for(int i=0;i<10;i++)ck(cudaGraphLaunch(ge,st),"warm");ck(cudaStreamSynchronize(st),"sw");
  cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);cudaEventRecord(a,st);
  for(int i=0;i<200;i++)ck(cudaGraphLaunch(ge,st),"run");cudaEventRecord(b,st);cudaEventSynchronize(b);
  float ms=0;cudaEventElapsedTime(&ms,a,b);cudaGraphExecDestroy(ge);cudaGraphDestroy(g);cudaEventDestroy(a);cudaEventDestroy(b);return ms/200;
 };
 float row=measure(false),bat=measure(true);
 printf("rowwise_ms,batched_ms,speedup,per_layer_saved_us\n%.6f,%.6f,%.3f,%.3f\n",row,bat,row/bat,(row-bat)*1000/L);
}
