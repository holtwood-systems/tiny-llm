#include "elementwise.cuh"
#include "rmsnorm.cuh"
#include "paged_kv.cuh"
#include <chrono>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
using Clock=std::chrono::steady_clock;
#define CK(x) do{cudaError_t e=(x);if(e){fprintf(stderr,"err %s\n",cudaGetErrorString(e));exit(1);}}while(0)
template<class F>double graph(F body,cudaStream_t s){cudaGraph_t g;cudaGraphExec_t x;CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));body();CK(cudaStreamEndCapture(s,&g));CK(cudaGraphInstantiate(&x,g,nullptr,nullptr,0));for(int i=0;i<20;i++)CK(cudaGraphLaunch(x,s));CK(cudaStreamSynchronize(s));auto a=Clock::now();for(int i=0;i<200;i++)CK(cudaGraphLaunch(x,s));CK(cudaStreamSynchronize(s));auto b=Clock::now();cudaGraphExecDestroy(x);cudaGraphDestroy(g);return std::chrono::duration<double,std::milli>(b-a).count()/200;}
int main(){int H=896,KV=128,cd=128,bs=16,mb=128,mv=128,nt=1,pn=mb*bs*cd;half *h,*a,*no,*w,*q,*k,*v,*qb,*kb,*vb,*pk,*pv,*sk,*sv;int *bt,*pos,*len;CK(cudaMalloc(&h,H*2));CK(cudaMalloc(&a,H*2));CK(cudaMalloc(&no,H*2));CK(cudaMalloc(&w,H*2));CK(cudaMalloc(&q,H*2));CK(cudaMalloc(&k,KV*2));CK(cudaMalloc(&v,KV*2));CK(cudaMalloc(&qb,H*2));CK(cudaMalloc(&kb,KV*2));CK(cudaMalloc(&vb,KV*2));CK(cudaMalloc(&pk,pn*2));CK(cudaMalloc(&pv,pn*2));CK(cudaMalloc(&sk,mv*cd*2));CK(cudaMalloc(&sv,mv*cd*2));CK(cudaMalloc(&bt,mb*4));CK(cudaMalloc(&pos,4));CK(cudaMalloc(&len,4));int hb[128],zv=0,lv=128;for(int i=0;i<128;i++)hb[i]=i;CK(cudaMemcpy(bt,hb,sizeof(hb),cudaMemcpyHostToDevice));CK(cudaMemcpy(pos,&zv,4,cudaMemcpyHostToDevice));CK(cudaMemcpy(len,&lv,4,cudaMemcpyHostToDevice));
using namespace tiny_llm::kernels;
cudaStream_t st;CK(cudaStreamCreate(&st));
auto sep=[&]{for(int i=0;i<24;i++){add_inplace(h,a,H,st);rmsnorm(h,w,no,1,H,1e-6f,st);add_bias_inplace(q,qb,1,H,st);add_bias_inplace(k,kb,1,KV,st);add_bias_inplace(v,vb,1,KV,st);paged_scatter_blocks_dev(k,pk,bt,nt,pos,bs,cd,mb,st);paged_scatter_blocks_dev(v,pv,bt,nt,pos,bs,cd,mb,st);paged_gather_blocks_dev(sk,pk,bt,len,bs,cd,mb,mv,st);paged_gather_blocks_dev(sv,pv,bt,len,bs,cd,mb,mv,st);}};
auto fus=[&]{for(int i=0;i<24;i++){add_rmsnorm_inplace(h,a,w,no,1,H,1e-6f,st);add_bias_qkv_inplace(q,qb,k,kb,v,vb,1,H,KV,st);paged_scatter_blocks_kv_dev(k,pk,v,pv,bt,nt,pos,bs,cd,mb,st);paged_gather_blocks_kv_dev(sk,pk,sv,pv,bt,len,bs,cd,mb,mv,st);}};
// stream capture bodies use stream 0 above; replace capture semantics by default stream is legacy and not capture-safe. Use explicit stream overloads where available is complex; measure direct graph capture on default stream as comparative kernel-node chain.
double s1=graph(sep,st),f1=graph(fus,st),f2=graph(fus,st),s2=graph(sep,st),gs=(s1+s2)/2,gf=(f1+f2)/2;printf("composite24 separate=%.5f fused=%.5f speedup=%.3fx saving_per_layer_us=%.3f\n",gs,gf,gs/gf,(gs-gf)*1000/24);}
