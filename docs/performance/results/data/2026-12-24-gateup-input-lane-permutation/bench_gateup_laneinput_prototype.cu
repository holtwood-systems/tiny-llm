#include "w8a16_matmul.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using tiny_llm::kernels::w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite;
using tiny_llm::kernels::w8a16_matmul2_silu_mul_same_input_permuted_dualwrite;
using tiny_llm::kernels::w8a16_pack_input_lane_permuted;

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static double bench_graph(cudaGraphExec_t exec, cudaStream_t stream, int iters) {
    cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> times;
    for (int i=0;i<iters;++i) {
        ck(cudaEventRecord(a,stream),"event a");
        ck(cudaGraphLaunch(exec,stream),"graph launch");
        ck(cudaEventRecord(b,stream),"event b");
        ck(cudaEventSynchronize(b),"event sync");
        float ms=0; cudaEventElapsedTime(&ms,a,b); times.push_back(ms);
    }
    std::sort(times.begin(),times.end());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return times[times.size()/2];
}

int main() {
    constexpr int M=8,N=4864,K=896,GS=128,LAYERS=24;
    const int sr=K/GS;
    std::vector<half> x(M*K), xp(M*K);
    for (int i=0;i<M*K;++i) x[i]=__float2half(((i*37)%101-50)*0.01f);
    for (int m=0;m<M;++m) for(int k=0;k<K;++k) {
        size_t r=(size_t)k;
        size_t pos=(r&~(size_t)127)|((r&31)<<2)|((r>>5)&3);
        xp[(size_t)m*K+pos]=x[(size_t)m*K+k];
    }
    half *dx=nullptr,*dxp=nullptr,*dout=nullptr,*doutp=nullptr;
    ck(cudaMalloc(&dx,M*K*sizeof(half)),"malloc x");
    ck(cudaMalloc(&dxp,M*K*sizeof(half)),"malloc xp");
    ck(cudaMalloc(&dout,M*N*sizeof(half)),"malloc out");
    ck(cudaMalloc(&doutp,M*N*sizeof(half)),"malloc outp");
    ck(cudaMemcpy(dx,x.data(),M*K*sizeof(half),cudaMemcpyHostToDevice),"copy x");
    ck(cudaMemcpy(dxp,xp.data(),M*K*sizeof(half),cudaMemcpyHostToDevice),"copy xp");

    struct LayerBuf { int8_t *gw,*uw; half *gs,*us; };
    std::vector<LayerBuf> bufs(LAYERS);
    for (auto &b:bufs) {
        ck(cudaMalloc(&b.gw,(size_t)N*K),"malloc gw");
        ck(cudaMalloc(&b.uw,(size_t)N*K),"malloc uw");
        ck(cudaMalloc(&b.gs,(size_t)N*sr*sizeof(half)),"malloc gs");
        ck(cudaMalloc(&b.us,(size_t)N*sr*sizeof(half)),"malloc us");
        ck(cudaMemset(b.gw,0x11,(size_t)N*K),"memset gw");
        ck(cudaMemset(b.uw,0x23,(size_t)N*K),"memset uw");
        ck(cudaMemset(b.gs,0x3c,(size_t)N*sr*sizeof(half)),"memset gs");
        ck(cudaMemset(b.us,0x3c,(size_t)N*sr*sizeof(half)),"memset us");
    }

    cudaStream_t stream; ck(cudaStreamCreate(&stream),"stream");
    auto capture=[&](bool laneinput,cudaGraphExec_t *exec_out){
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal),"begin capture");
        for (auto &b:bufs) {
            bool ok=false;
            if (laneinput) {
                ok=w8a16_matmul2_silu_mul_same_input_laneinput_permuted_dualwrite(
                    dxp,b.gw,b.gs,b.uw,b.us,dout,doutp,N,M,K,GS,stream);
            } else {
                ok=w8a16_matmul2_silu_mul_same_input_permuted_dualwrite(
                    dx,b.gw,b.gs,b.uw,b.us,dout,doutp,N,M,K,GS,stream);
            }
            if(!ok){std::fprintf(stderr,"launch rejected laneinput=%d\n",(int)laneinput);std::exit(2);}
        }
        ck(cudaStreamEndCapture(stream,&graph),"end capture");
        ck(cudaGraphInstantiate(exec_out,graph,nullptr,nullptr,0),"instantiate");
        cudaGraphDestroy(graph);
    };
    cudaGraphExec_t base=nullptr,fused=nullptr;
    capture(false,&base); capture(true,&fused);
    // warm both
    for(int i=0;i<4;++i){ck(cudaGraphLaunch(base,stream),"warm base");ck(cudaGraphLaunch(fused,stream),"warm fused");}
    ck(cudaStreamSynchronize(stream),"warm sync");
    double tb=bench_graph(base,stream,30);
    double tf=bench_graph(fused,stream,30);
    double tb2=bench_graph(base,stream,30);
    double tf2=bench_graph(fused,stream,30);
    std::printf("standard_ms,%.6f,%.6f\nlaneinput_ms,%.6f,%.6f\nspeedup,%.4f,%.4f\n",tb,tb2,tf,tf2,tb/tf,tb2/tf2);
    cudaGraphExecDestroy(base); cudaGraphExecDestroy(fused);
    for(auto &b:bufs){cudaFree(b.gw);cudaFree(b.uw);cudaFree(b.gs);cudaFree(b.us);}
    cudaFree(dx);cudaFree(dxp);cudaFree(dout);cudaFree(doutp);cudaStreamDestroy(stream);
    return 0;
}
