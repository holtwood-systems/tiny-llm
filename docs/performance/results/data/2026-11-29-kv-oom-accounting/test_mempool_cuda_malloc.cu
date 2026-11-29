#include <cuda_runtime.h>
#include <cstdio>
int main(){int d=0;cudaGetDevice(&d);cudaMemPool_t p;cudaDeviceGetDefaultMemPool(&p,d);unsigned long long a=0,b=0,c=0;cudaMemPoolGetAttribute(p,cudaMemPoolAttrUsedMemCurrent,&a);void*x=nullptr;cudaMalloc(&x,1024*1024);cudaMemPoolGetAttribute(p,cudaMemPoolAttrUsedMemCurrent,&b);cudaFree(x);cudaMemPoolGetAttribute(p,cudaMemPoolAttrUsedMemCurrent,&c);printf("%llu %llu %llu\n",a,b,c);}
