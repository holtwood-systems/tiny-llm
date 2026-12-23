#include "elementwise.cuh"
#include "paged_kv.cuh"
#include "qkv_epilogue.cuh"
#include "rope.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace tiny_llm::kernels;
void ck(cudaError_t e, const char *file, int line) {
    if (e != cudaSuccess) {
        fprintf(stderr, "cuda error %s:%d %s\n", file, line, cudaGetErrorString(e));
        exit(1);
    }
}
#define CK(x) ck((x), __FILE__, __LINE__)

int main(){
    constexpr int Hq=14,Hkv=2,D=64,L=24;
    constexpr int qcols=Hq*D, kvcols=Hkv*D, block_size=16, max_blocks=64;
    constexpr int pos=37;
    const size_t pool_elems=(size_t)max_blocks*block_size*kvcols;
    half *q,*k,*v,*qb,*kb,*vb,*pk,*pv; float *cs,*sn; int *bt,*position;
    CK(cudaMalloc(&q,(size_t)qcols*2)); CK(cudaMalloc(&k,(size_t)kvcols*2)); CK(cudaMalloc(&v,(size_t)kvcols*2));
    CK(cudaMalloc(&qb,qcols*2)); CK(cudaMalloc(&kb,kvcols*2)); CK(cudaMalloc(&vb,kvcols*2));
    CK(cudaMalloc(&pk,(size_t)pool_elems*2)); CK(cudaMalloc(&pv,(size_t)pool_elems*2));
    CK(cudaMalloc(&cs,128*(D/2)*4)); CK(cudaMalloc(&sn,128*(D/2)*4));
    CK(cudaMalloc(&bt,max_blocks*4)); CK(cudaMalloc(&position,4));
    CK(cudaMemset(q,0x20,(size_t)qcols*2)); CK(cudaMemset(k,0x21,(size_t)kvcols*2)); CK(cudaMemset(v,0x22,(size_t)kvcols*2));
    CK(cudaMemset(qb,0x01,qcols*2)); CK(cudaMemset(kb,0x01,kvcols*2)); CK(cudaMemset(vb,0x01,kvcols*2));
    CK(cudaMemset(cs,0,128*(D/2)*4)); CK(cudaMemset(sn,0,128*(D/2)*4));
    std::vector<int> hb(max_blocks); for(int i=0;i<max_blocks;++i)hb[i]=i;
    CK(cudaMemcpy(bt,hb.data(),max_blocks*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(position,&pos,4,cudaMemcpyHostToDevice));
    cudaStream_t stream; CK(cudaStreamCreate(&stream));

    auto chain_once=[&](int l){
        (void)l;
        half *ql=q, *kl=k, *vl=v;
        half *pkl=pk, *pvl=pv;
        add_bias_qkv_inplace(ql,qb,kl,kb,vl,vb,1,qcols,kvcols,stream);
        apply_rope_inplace(ql,kl,cs,sn,1,position,Hq,Hkv,D,stream);
        paged_scatter_blocks_kv_dev(kl,pkl,vl,pvl,bt,1,position,block_size,kvcols,max_blocks,stream);
    };
    auto fused_once=[&](int l){
        (void)l;
        half *ql=q, *kl=k, *vl=v;
        half *pkl=pk, *pvl=pv;
        qkv_bias_rope_scatter(ql,qb,kl,kb,vl,vb,cs,sn,1,position,position,pkl,pvl,bt,Hq,Hkv,D,block_size,max_blocks,stream);
    };
    auto capture=[&](bool fused, cudaGraphExec_t *exec){
        cudaGraph_t graph; CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int l=0;l<L;++l) fused?fused_once(l):chain_once(l);
        CK(cudaStreamEndCapture(stream,&graph));
        CK(cudaGraphInstantiate(exec,graph,nullptr,nullptr,0));
        CK(cudaGraphDestroy(graph));
        return cudaSuccess;
    };
    cudaGraphExec_t eg_chain=nullptr,eg_fused=nullptr;
    if(capture(false,&eg_chain)!=cudaSuccess)return 1;
    if(capture(true,&eg_fused)!=cudaSuccess)return 1;
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto time_replay=[&](cudaGraphExec_t eg,int reps){
        for(int i=0;i<3;++i)CK(cudaGraphLaunch(eg,stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(e0,stream));
        for(int i=0;i<reps;++i)CK(cudaGraphLaunch(eg,stream));
        CK(cudaEventRecord(e1,stream));
        CK(cudaEventSynchronize(e1));
        float ms=0.0f; CK(cudaEventElapsedTime(&ms,e0,e1));
        return static_cast<double>(ms)/reps;
    };
    std::vector<double> chain,fused;
    for(int round=0;round<9;++round){
        chain.push_back(time_replay(eg_chain,20));
        fused.push_back(time_replay(eg_fused,20));
    }
    auto med=[](std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];};
    printf("graph 24-layer epilogue chain_ms fused_ms ratio (per round)\n");
    for(size_t i=0;i<chain.size();++i)printf("%zu,%.5f,%.5f,%.3f\n",i,chain[i],fused[i],chain[i]/fused[i]);
    printf("median,%.5f,%.5f,%.3f\n",med(chain),med(fused),med(chain)/med(fused));
    cudaGraphExecDestroy(eg_chain);cudaGraphExecDestroy(eg_fused);
    return 0;
}
