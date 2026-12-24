# 2026-12-24 RTX 5070 Ti：continuous M=1 QKV projection + RoPE append 融合

> 本报告记录把 continuous M=1 QKV projection 与 bias/RoPE/连续 KV append epilogue
> 融合成单 kernel：block=64 的两 warp 计算一个 RoPE pair 的 d 与 d+half_d 两列，
> 经 shared raw[2] 交换后由 warp0 lane0 完成与 `qkv_bias_rope_append_decode` 相同的
> bias/RoPE/append 并直接写 q_buf 与 KV pool。**结论只绑定 RTX 5070 Ti/sm_120、
> Qwen2.5-0.5B Q4_K_M、prompt448 continuous workload 与当前 nvcc 13.3。
> B=1 total device-time -2.42%、kernel 数 197→173；B=8 continuous total -3.08%、
> kernel 数 1549→1357；production TPOT 短/长 prompt median -1.13% / -0.49%。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `3ff3e80`（M=1 low-N block 几何与 rejected note 已落地） |
| fused | 本补丁工作树；新增 continuous M=1 fused QKV+RoPE+append kernel 并接入 continuous decode |
| 原始数据 | `data/2026-12-24-continuous-m1-fused-qkv-rope-append/` |
| 机器限制 | 不能锁频；production TPOT 4轮噪声约 ±1%，短/长均3/4轮为负但含离群 |

baseline binary 从 `3ff3e80` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 baseline 120/120 device function 保持，
新增 1 个 `fused_qkv_projection_rope_append_kernel`；测量 binary 与最终 build
121/121 normalized instruction streams 一致。

## 2. 问题与方案

`3ff3e80` 后 continuous B=1 eager CUPTI 中 fused QKV projection 约87.4 μs/step，
`qkv_bias_rope_append_decode` epilogue 约35.2 μs/step。两者相邻，中间仅通过 q/k/v
raw half 交互；RoPE 需要同一 head 的 d 与 d+half_d 两列，现有 flat QKV kernel
每 warp 一列无法在 warp 内完成 RoPE。

最终契约：

1. 新增 `fused_qkv_projection_rope_append`：
   - block=64（2 warps）负责一个 pair（Q/K/V 的 d 与 d+half_d 两列）；
   - grid = `(num_q_heads + 2*num_kv_heads) * (head_dim/2)`；
   - 每 warp 沿用 M=1 permuted QKV kernel 的 lane-k 子集、j 升序累加、warp 树归约与
     GEMV half round；lane0 将 raw half 写入 `shared raw[2]`；
   - `__syncthreads()` 后 warp0 lane0 读取两列 raw，使用与
     `qkv_bias_rope_append_decode` 完全相同的 `__fadd_rn` bias half round、
     `detail::rope_rotate_first/second`、V bias 语义与地址公式，直接写：
     - Q：bias+RoPE 写 `q_buf`；
     - K：bias+RoPE 写连续 KV pool 的 `append_pos` 行；
     - V：bias 写连续 KV pool。
2. 仅在 continuous `attention()` 的 `use_fused_epilogue` 条件成立（M=1、bias/RoPE/
   device positions/decode_len 齐全、head_dim 偶数）、三投影 group_size 相同且新入口
   校验通过（cc12、K%128==0、group_size%128==0、permuted 权重/scale 指针齐全）时启用；
   否则回退原 projection + `qkv_bias_rope_append_decode` / 串行链。
3. paged batch、prefill、continuous 多 token、paged scalar 路径不变；不修改权重布局。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `QkvFusedAppendTest.MatchesProjectionAndAppendChainBitwise` | 新 kernel vs `w8a16_matmul3_same_input_transposed(M=1)` + `qkv_bias_rope_append_decode`：q_buf、pool K、pool V 逐 bit 一致；null input 与奇数 head_dim 拒绝 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 323**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous + fused append | **23/23 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 58 tests 覆盖 QkvFusedAppend、QkvEpilogue、ContiguousSplitKvDispatch、RMSNorm、W8A16MatMul；memcheck `0 errors`，racecheck `0 hazards` |
| continuous FFI strategy 2 eager CUPTI checksum | B=1 `16350965996342904643`、B=8 `8792930445340837763`，base/fused 完全一致 |
| sm_120 SASS 对照 | baseline 120/120 device function 保持，新增 1 个 fused QKV kernel；测量 binary 与最终 build 121/121 一致 |

## 4. eager CUPTI device-time

`bench_ffi_contig_attrib.cu`，真实 GGUF、FFI strategy 2 continuous、prompt448、4 warmup
后测8 decode step；表中为 step median。

| batch | 段 | baseline `3ff3e80` | fused | delta |
|------:|----|-------------------:|------:|------:|
| B=1 | fused QKV kernel | 87.42 μs | 92.30 μs | +4.88 μs |
| B=1 | QKV epilogue | 35.15 μs | 0.00 μs | **-35.15 μs** |
| B=1 | QKV 合计 | 122.57 μs | 92.30 μs | **-30.27 μs** |
| B=1 | total kernel duration 算术和 | 1379.95 μs | 1346.49 μs | **-33.46 μs（-2.42%）** |
| B=8 continuous | QKV 合计 | 972.37 μs | 738.18 μs | **-234.19 μs** |
| B=8 continuous | total | 8740.03 μs | 8470.97 μs | **-269.06 μs（-3.08%）** |

kernel 数：B=1 **197→173**（-24，每层少一个 epilogue）；B=8 continuous
**1549→1357**（-192=24×8 逐行）。checksum 完全一致。

## 5. production TPOT

`measure_tinybench_paired.py`，baseline `3ff3e80` vs fused，CUDA Graph 默认开启，
`--max-tokens 64 --warmup 2 --iters 8`，4轮交替顺序：

- 短 prompt（`你好`，prompt_tokens=1）TPOT p50 delta：`-0.939%, -1.556%, -1.330%,
  +0.261%`，median **-1.134%**、mean -0.891%、3/4负，range -1.556%..+0.261%。
- 长 prompt（`'hello '*448`，prompt_tokens=449）delta：`-0.579%, -0.782%, -0.398%,
  +1.671%`，median **-0.489%**、mean -0.022%、3/4负，range -0.782%..+1.671%。

短/长 prompt 均3/4轮为负，方向与 device-time 一致；长 prompt 有一个正向离群，幅度
仍受本机噪声影响，不把 median 当精确物理收益。

## 6. 实现取舍与边界

- **2 warps/pair + shared 交换**：保持每 warp 一列的权重流/延迟形态；一 warp 两列会
  减半 warp 数并翻倍寄存器/工作，未采用。
- **仅 continuous M=1**：新 kernel 处理标准 input + permuted 权重 + 连续 append；paged
  batch M4/8 需处理多行/laneinput/block table scatter，作为后续独立切片；prefill 与
  multi-token 保持原链。
- **严格 fallback**：cc12、K/group 对齐、指针齐全、group_size 相同任一不满足即回退原
  projection+epilogue；不改变数值/布局契约。
- **收益只绑定当前 GPU/模型/workload 与 nvcc 13.3**：不能外推到 paged batch、prefill、
  其他 head_dim/K/group_size/硬件。

## 7. 重访触发

- 若 paged batch 成为该融合的下一目标，需要为 M4/8 laneinput 与 block table scatter
  设计独立 kernel/测试，不能直接复用 M=1 实现。
- 若 group_size 不相同、非 permuted 布局或非 cc12，必须继续走原 fallback；若这些路径
  成为主负载，需单独优化。
- 若 attention/QKV kernel 结构或 head_dim 变化，pair/shared 交换与寄存器形态需重测。
- 若 production TPOT 需要更强闭合，应增加轮数/降低噪声；当前4轮3/4负仅作方向支持。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-continuous-m1-fused-qkv-rope-append/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_contig_attrib.cu`、`bench_ffi_contig_wall.cu`
- CUPTI：`contig-b{1,8}-{m1geom,m1geom_scoped,fusedqkv}.csv.gz` 与 `.out`
- production TPOT：`tinybench-fusedqkv-{short,long}.jsonl`、
  `tinybench-fusedqkv-analysis.txt`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `qkv-fused-append-test.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
