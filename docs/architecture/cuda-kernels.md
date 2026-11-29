# CUDA Kernels

Hand-tuned CUDA kernels for inference optimization.

## Overview

Tiny-LLM implements custom CUDA kernels optimized for Transformer inference workloads:

```mermaid
mindmap
  root((CUDA Kernels))
    Matrix Operations
      w8a16_matmul
      Tensor Core INT8
    Attention
      attention_decode
      attention_prefill
      Online softmax
    Normalization
      rmsnorm
      Warp reduction
    Position Encoding
      rope
      Cached trigonometry
    Elementwise
      silu
      gelu
      Vectorized ops
```

---

## W8A16 Matrix Multiplication

### Kernel Signature

```cpp
void w8a16_matmul(
    const half* input,      // [M, K] FP16
    const int8_t* weight,   // [K, N] INT8
    const half* scales,     // [K/128, N] FP16
    half* output,           // [M, N] FP16
    int M, int N, int K,
    int group_size = 128,
    cudaStream_t stream = 0
);
```

### Optimization Pipeline

```mermaid
flowchart LR
    subgraph Input["Input Processing"]
        A["Vectorized Load<br/>128-bit per access"]
    end

    subgraph Compute["Computation"]
        B["Shared Memory Tiling"]
        C["INT8 Tensor Core"]
        D["Warp Shuffle Reduction"]
    end

    subgraph Output["Output"]
        E["Dequantize with Scale"]
        F["Coalesced Write"]
    end

    Input --> Compute --> Output

    style Input fill:#76B900,stroke:#5a8f00,color:#fff
    style Compute fill:#8B5CF6,stroke:#7c3aed,color:#fff
    style Output fill:#00D4AA,stroke:#00C49A,color:#fff
```

### Tiling Strategy

```mermaid
flowchart TB
    subgraph Grid["Grid Configuration"]
        G1["Block: (128, 128)"]
        G2["Warp: (32, 4)"]
        G3["Thread: 8 elements"]
    end

    subgraph SharedMem["Shared Memory"]
        S1["Input Tile: 128×128 FP16"]
        S2["Weight Tile: 128×128 INT8"]
        S3["Scale Cache: 128/128 = 1"]
    end

    Grid --> SharedMem

    style Grid fill:#00D4AA,stroke:#00C49A,color:#fff
    style SharedMem fill:#F59E0B,stroke:#d97706,color:#fff
```

### Code Example

```cpp
template<int TILE_M, int TILE_N, int TILE_K>
__global__ void w8a16_matmul_kernel(
    const half* __restrict__ input,
    const int8_t* __restrict__ weight,
    const half* __restrict__ scales,
    half* __restrict__ output,
    int M, int N, int K, int group_size
) {
    __shared__ half input_tile[TILE_M][TILE_K];
    __shared__ int8_t weight_tile[TILE_K][TILE_N];
    
    int row = blockIdx.y * TILE_M + threadIdx.y;
    int col = blockIdx.x * TILE_N + threadIdx.x;
    
    half accumulator = 0.0f;
    
    for (int k_tile = 0; k_tile < K; k_tile += TILE_K) {
        // Collaborative load
        load_input_tile(input_tile, input, row, k_tile);
        load_weight_tile(weight_tile, weight, k_tile, col);
        __syncthreads();
        
        // Compute with scale
        half scale = scales[(k_tile / group_size) * N + col];
        for (int k = 0; k < TILE_K; ++k) {
            accumulator += input_tile[threadIdx.y][k] * 
                           (half(weight_tile[k][threadIdx.x]) * scale);
        }
        __syncthreads();
    }
    
    if (row < M && col < N) {
        output[row * N + col] = accumulator;
    }
}
```

---

## Attention Kernels

### Decode Attention

Single token attention against cached KV.

```mermaid
flowchart TB
    subgraph Input["Input"]
        Q["Query: [1, heads, 1, dim]"]
        K["K Cache: [1, heads, seq, dim]"]
        V["V Cache: [1, heads, seq, dim]"]
    end

    subgraph Compute["Computation"]
        S["Score = Q @ K^T<br/>[1, heads, 1, seq]"]
        SM["Softmax"]
        O["Output = Score @ V<br/>[1, heads, 1, dim]"]
    end

    Q --> S
    K --> S
    S --> SM --> O
    V --> O

    style Input fill:#76B900,stroke:#5a8f00,color:#fff
    style Compute fill:#8B5CF6,stroke:#7c3aed,color:#fff
```

### Prefill Attention

Multi-token attention with causal masking.

```mermaid
flowchart TB
    subgraph Input["Input"]
        Q2["Query: [batch, heads, seq, dim]"]
        K2["Key: [batch, heads, seq, dim]"]
        V2["Value: [batch, heads, seq, dim]"]
    end

    subgraph Compute["Computation"]
        S2["Score = Q @ K^T / sqrt(d)"]
        M["Apply Causal Mask"]
        SM2["Online Softmax"]
        O2["Output = Score @ V"]
    end

    Q2 --> S2
    K2 --> S2
    S2 --> M --> SM2 --> O2
    V2 --> O2

    style Input fill:#76B900,stroke:#5a8f00,color:#fff
    style Compute fill:#8B5CF6,stroke:#7c3aed,color:#fff
```

### Online Softmax

Numerical stability for large sequences:

```cpp
// Online softmax: compute max and sum in single pass
__device__ void online_softmax(
    float* scores,      // [seq_len]
    int seq_len
) {
    float max_val = -INFINITY;
    float sum = 0.0f;
    
    // Single pass: max and exp sum
    for (int i = 0; i < seq_len; ++i) {
        float old_max = max_val;
        max_val = fmaxf(max_val, scores[i]);
        sum = sum * expf(old_max - max_val) + expf(scores[i] - max_val);
    }
    
    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < seq_len; ++i) {
        scores[i] = expf(scores[i] - max_val) * inv_sum;
    }
}
```

---

## Normalization Kernels

### RMSNorm

```mermaid
flowchart LR
    subgraph Input["Input"]
        X["X: [batch, seq, dim]"]
        W["Weight: [dim]"]
    end

    subgraph Compute["Computation"]
        S["Sum of squares"]
        R["RSQRT(sum / dim)"]
        N["X * rsqrt * W"]
    end

    X --> S --> R --> N
    W --> N

    style Input fill:#76B900,stroke:#5a8f00,color:#fff
    style Compute fill:#00D4AA,stroke:#00C49A,color:#fff
```

### Fused Residual Add + RMSNorm

Decode 的每个 Transformer layer 中，attention output projection 后原本连续执行
`add_inplace(hidden, attn_output)` 与 FFN 输入侧的 `rmsnorm`。当前实现提供
`add_rmsnorm_inplace`，在同一 kernel 中先按原有 FP32-add + half-round 语义写回
residual，再完成 RMS reduction 与归一化输出：

```text
hidden = hidden + attn_output
norm_output = rmsnorm(hidden) * rms_ffn_weight
```

该融合只消除一次小 kernel 边界/launch，不改变数学语义；FFN residual add 到下一层
attention RMSNorm 的跨层融合仍未做。RTX 4090 microbenchmark 见
`../performance/results/2026-11-29-rtx4090-add-rmsnorm.md`。

### Fused Q/K/V Bias Add

Qwen2 系模型在 Q/K/V projection 后分别执行 3 个 broadcast bias add。当前实现提供
`add_bias_qkv_inplace`：在三个 bias 都存在时，用一次 kernel launch 更新三块独立 buffer；
任一 bias 缺失时仍走逐张量 fallback。每个元素保持原有 FP32-add + half-round 语义：

```text
q[r, c] += q_bias[c]
k[r, c] += k_bias[c]
v[r, c] += v_bias[c]
```

该融合只减少小 kernel 边界/launch，不改变 GEMM 或数值语义。bias 没有注入
`w8a16_matmul` 本体，以避免同时扩大 reference/tiled/M=1/small-M 多 dispatch 的契约。
RTX 4090 microbenchmark 见
`../performance/results/2026-11-29-rtx4090-qkv-bias.md`。


### FP16 Small-M LM Head

FP16 transposed matmul 在 M∈{2,4,8} 时使用 small-M 行融合 kernel：一个 warp 负责一个输出列并持有 M 行累加器，权重读取摊薄到 batch 行；逐行 lane-k 归约顺序不变。M=1、非模板 M 或缺少转置权重时保留原路径。证据见 `../performance/results/2026-11-29-rtx4090-fp16-smallm-lmhead.md`。

### Fused Shared-Input Small-M Projections

batch decode 中 Q/K/V 共享同一份 RMSNorm 输入，gate/up 也共享同一份 FFN 输入。当前实现在
M∈{2,4,8}、转置权重/scale 齐备且 group_size 一致时，分别用 fused3/fused2 small-M kernel
把这些输出列放入一个扁平 column space；每个输出列仍由一个 warp 按原 small-M kernel 的
k 维顺序归约，因此与分开调用 small-M kernel 的输出 bitwise 一致。group_size 不一致、M 非
{2,4,8} 或缺少转置布局时保留逐投影 fallback。RTX 4090 证据见
`../performance/results/2026-11-29-rtx4090-fused-shared-input-smallm.md`。

### Warp Reduction

```cpp
__device__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_kernel(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half* __restrict__ output,
    int hidden_dim,
    float eps
) {
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    
    float sum = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float x = __half2float(input[idx * hidden_dim + i]);
        sum += x * x;
    }
    
    sum = warp_reduce_sum(sum);
    // ... reduce across warps ...
    
    float rms_rcp = rsqrtf(sum / hidden_dim + eps);
    
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float x = __half2float(input[idx * hidden_dim + i]);
        float w = __half2float(weight[i]);
        output[idx * hidden_dim + i] = __float2half(x * rms_rcp * w);
    }
}
```

---

## RoPE (Rotary Position Embedding)

### Implementation

```mermaid
flowchart TB
    subgraph Compute["Position Encoding"]
        F["freq = 1 / theta^(2i/dim)"]
        A["angle = pos × freq"]
        C["cos(angle), sin(angle)"]
    end

    subgraph Apply["Apply Rotation"]
        R["rotated = rotate_half(x)"]
        O["out = x × cos + rotated × sin"]
    end

    Compute --> Apply

    style Compute fill:#76B900,stroke:#5a8f00,color:#fff
    style Apply fill:#00D4AA,stroke:#00C49A,color:#fff
```

### Cached Trigonometry

```cpp
// Precompute cos/sin tables
void rope_precompute(
    half* cos_table,     // [max_seq, head_dim/2]
    half* sin_table,     // [max_seq, head_dim/2]
    int max_seq_len,
    int head_dim,
    float theta = 10000.0f
);

// Apply RoPE using cached tables
__global__ void rope_kernel(
    half* query,         // [batch, heads, seq, dim]
    const half* cos,
    const half* sin,
    int position
);
```

---

## 性能基准

> 本页不引用实测性能数字。kernel 的数值正确性由 `tests/test_kernels.cu` 与
> `tests/test_w8a16_matmul.cu` 的差分测试保证；吞吐与带宽数据需要在真实硬件上
> 用基准脚本产出，计划见仓库根目录 [ROADMAP](https://github.com/holtwood-systems/tiny-llm/blob/master/ROADMAP.md)。

---

## Optimization Guidelines

### Memory Access Patterns

```mermaid
flowchart TB
    subgraph Good["Good Patterns"]
        G1["Coalesced global access"]
        G2["Shared memory bank conflict free"]
        G3["Vectorized loads (128-bit)"]
    end

    subgraph Bad["Bad Patterns"]
        B1["Strided access"]
        B2["Bank conflicts"]
        B3["Scalar loads"]
    end

    style Good fill:#00D4AA,stroke:#00C49A,color:#fff
    style Bad fill:#ef4444,stroke:#dc2626,color:#fff
```

### Occupancy Considerations

| Factor | Recommendation |
|--------|----------------|
| Threads per Block | 128-512 (multiples of 32) |
| Shared Memory | < 48KB per block |
| Registers | < 64 per thread |
| Active Blocks | ≥ 4 per SM |

---

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135) - Dao et al., NeurIPS 2022
- [Cutlass Library](https://github.com/NVIDIA/cutlass) - NVIDIA
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
