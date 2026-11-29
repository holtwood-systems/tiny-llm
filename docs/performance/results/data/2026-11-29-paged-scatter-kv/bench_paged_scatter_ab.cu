#include "paged_kv.cuh"
#include <chrono>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using Clock=std::chrono::steady_clock;
static void ck(cudaError_t e,const char*w){if(e){fprintf(stderr,"%s:%s\n",w,cudaGetErrorString(e));exit(1);}}
template<class F>double bench(F f){for(int i=0;i<20;i++)f();ck(cudaDeviceSynchronize(),"s0");auto a=Clock::now();for(int i=0;i<200;i++)f();ck(cudaDeviceSynchronize(),"s1");auto b=Clock::now();return std::chrono::duration<double,std::milli>(b-a).count()/200;}
template<class F>double graph(F body,cudaStream_t s){cudaGraph_t g;cudaGraphExec_t x;ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal),"bc");body();ck(cudaStreamEndCapture(s,&g),"ec");ck(cudaGraphInstantiate(&x,g,nullptr,nullptr,0),"in");for(int i=0;i<20;i++)ck(cudaGraphLaunch(x,s),"l");ck(cudaStreamSynchronize(s),"s0");auto a=Clock::now();for(int i=0;i<200;i++)ck(cudaGraphLaunch(x,s),"l");ck(cudaStreamSynchronize(s),"s1");auto b=Clock::now();cudaGraphExecDestroy(x);cudaGraphDestroy(g);return std::chrono::duration<double,std::milli>(b-a).count()/200;}
int main(){int nt=1,cd=128,bs=16,mb=128,pn=mb*bs*cd;half *sk,*sv,*pk,*pv;int *bt,*pos;cudaMalloc(&sk,nt*cd*2);cudaMalloc(&sv,nt*cd*2);cudaMalloc(&pk,pn*2);cudaMalloc(&pv,pn*2);cudaMalloc(&bt,mb*4);cudaMalloc(&pos,4);int z=0;cudaMemcpy(pos,&z,4,cudaMemcpyHostToDevice);int host_bt[128];for(int i=0;i<128;i++)host_bt[i]=i;cudaMemcpy(bt,host_bt,sizeof(host_bt),cudaMemcpyHostToDevice);cudaMemset(pk,0,pn*2);cudaMemset(pv,0,pn*2);
auto sep=[&]{tiny_llm::kernels::paged_scatter_blocks_dev(sk,pk,bt,nt,pos,bs,cd,mb,0);tiny_llm::kernels::paged_scatter_blocks_dev(sv,pv,bt,nt,pos,bs,cd,mb,0);};
auto fus=[&]{tiny_llm::kernels::paged_scatter_blocks_kv_dev(sk,pk,sv,pv,bt,nt,pos,bs,cd,mb,0);};
double s1=bench(sep),f1=bench(fus),f2=bench(fus),s2=bench(sep);printf("pair separate=%.5f fused=%.5f speedup=%.3fx\n",(s1+s2)/2,(f1+f2)/2,((s1+s2)/2)/((f1+f2)/2));
cudaStream_t st;cudaStreamCreate(&st);auto sep24=[&]{for(int i=0;i<24;i++){tiny_llm::kernels::paged_scatter_blocks_dev(sk,pk,bt,nt,pos,bs,cd,mb,st);tiny_llm::kernels::paged_scatter_blocks_dev(sv,pv,bt,nt,pos,bs,cd,mb,st);}};auto fus24=[&]{for(int i=0;i<24;i++)tiny_llm::kernels::paged_scatter_blocks_kv_dev(sk,pk,sv,pv,bt,nt,pos,bs,cd,mb,st);};
double gs1=graph(sep24,st),gf1=graph(fus24,st),gf2=graph(fus24,st),gs2=graph(sep24,st),gs=(gs1+gs2)/2,gf=(gf1+gf2)/2;printf("graph24 separate=%.5f fused=%.5f speedup=%.3fx saving_per_layer_us=%.3f\n",gs,gf,gs/gf,(gs-gf)*1000/24);}
