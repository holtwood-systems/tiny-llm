#include "elementwise.cuh"

#include <chrono>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using Clock = std::chrono::steady_clock;
static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err)); std::exit(1); }
}
template <typename F> static double bench(F &&f, int warmup, int iters) {
    for (int i=0;i<warmup;++i)f(); check(cudaDeviceSynchronize(),"sync0");
    auto a=Clock::now(); for(int i=0;i<iters;++i)f(); check(cudaDeviceSynchronize(),"sync1"); auto b=Clock::now();
    return std::chrono::duration<double,std::milli>(b-a).count()/iters;
}
template <typename F> static double bench_graph(F &&body, cudaStream_t s, int warmup, int iters) {
    cudaGraph_t g=nullptr; cudaGraphExec_t ex=nullptr;
    check(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal),"begin"); body(); check(cudaStreamEndCapture(s,&g),"end");
    check(cudaGraphInstantiate(&ex,g,nullptr,nullptr,0),"inst");
    for(int i=0;i<warmup;++i)check(cudaGraphLaunch(ex,s),"warm"); check(cudaStreamSynchronize(s),"sync0");
    auto a=Clock::now(); for(int i=0;i<iters;++i)check(cudaGraphLaunch(ex,s),"launch"); check(cudaStreamSynchronize(s),"sync1"); auto b=Clock::now();
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g); return std::chrono::duration<double,std::milli>(b-a).count()/iters;
}
int main(){
    constexpr int rows=1,qcols=896,kvcols=128,qn=rows*qcols,kvn=rows*kvcols,layers=24;
    half *q,*k,*v,*qb,*kb,*vb;
    cudaMalloc(&q,qn*2);cudaMalloc(&k,kvn*2);cudaMalloc(&v,kvn*2);cudaMalloc(&qb,qcols*2);cudaMalloc(&kb,kvcols*2);cudaMalloc(&vb,kvcols*2);
    cudaMemset(q,0,qn*2);cudaMemset(k,0,kvn*2);cudaMemset(v,0,kvn*2);cudaMemset(qb,0,qcols*2);cudaMemset(kb,0,kvcols*2);cudaMemset(vb,0,kvcols*2);
    auto sep=[&]{tiny_llm::kernels::add_bias_inplace(q,qb,rows,qcols,0);tiny_llm::kernels::add_bias_inplace(k,kb,rows,kvcols,0);tiny_llm::kernels::add_bias_inplace(v,vb,rows,kvcols,0);};
    auto fus=[&]{tiny_llm::kernels::add_bias_qkv_inplace(q,qb,k,kb,v,vb,rows,qcols,kvcols,0);};
    double s1=bench(sep,20,200),f1=bench(fus,20,200),f2=bench(fus,20,200),s2=bench(sep,20,200);
    printf("pair separate=%.5f fused=%.5f speedup=%.3fx\n",(s1+s2)/2,(f1+f2)/2,((s1+s2)/2)/((f1+f2)/2));
    cudaStream_t st;cudaStreamCreate(&st);
    auto sep24=[&]{for(int i=0;i<layers;++i){tiny_llm::kernels::add_bias_inplace(q,qb,rows,qcols,st);tiny_llm::kernels::add_bias_inplace(k,kb,rows,kvcols,st);tiny_llm::kernels::add_bias_inplace(v,vb,rows,kvcols,st);}};
    auto fus24=[&]{for(int i=0;i<layers;++i)tiny_llm::kernels::add_bias_qkv_inplace(q,qb,k,kb,v,vb,rows,qcols,kvcols,st);};
    double gs1=bench_graph(sep24,st,20,200),gf1=bench_graph(fus24,st,20,200),gf2=bench_graph(fus24,st,20,200),gs2=bench_graph(sep24,st,20,200);
    double gs=(gs1+gs2)/2,gf=(gf1+gf2)/2;
    printf("graph24 separate=%.5f fused=%.5f speedup=%.3fx saving_per_layer_us=%.3f\n",gs,gf,gs/gf,(gs-gf)*1000/layers);
}
