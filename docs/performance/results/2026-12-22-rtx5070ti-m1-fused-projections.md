# 2026-12-22 RTX 5070 Ti：M=1 融合投影扩展（arch 门控，cc 12.x）

> B=1 单流 decode 此前完全未走融合投影路径——`launchSmallMFused` 的 `switch(M)`
> 只有 case 2/4/8，M=1 显式回退逐投影。本报告记录：根因归因、bitwise 等价证明、
> 链上收益、生产端到端 A/B，以及为什么按架构门控启用。**单模型单硬件单量化
> 变体快照，不构成跨硬件结论；sm_89 上同一机制曾被否决（见互链笔记）。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-22 |
| GPU | NVIDIA GeForce RTX 5070 Ti（16303 MiB），compute capability 12.0 |
| 驱动 / CUDA | 616.56 / driver 13040、runtime 13030 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，inter 4864，vocab 151936） |
| 时钟 | 无法锁定（无 root），所有关键对比用**同轮交替配对**排除时钟漂移 |
| 原始数据 | `data/2026-12-22-m1-fused-projections/`（探针源码、输出、CUPTI 归因 CSV） |

## 2. 根因归因（CUPTI activity，自研 harness，eager 模式逐步计时）

B=1 decode 每 step 发射 **389 个 kernel**，其中 169 个为未融合投影 GEMM，
占 step GPU 时间 **65.1%**（1201μs/1845μs）：每层 7 个独立投影 × 24 层
+ lm_head。Q/K/V 分裂为 N=896/128/128 三个 kernel——K/V 投影仅 128 个 warp，
并行度严重不足。根因：`launchSmallMFused` 模板门 `switch(M)` 只实例化
M∈{2,4,8}，M=1 走 `default: return false` 回退。原始 CSV：
`data/2026-12-22-m1-fused-projections/b1_eager.csv`。

## 3. bitwise 等价与链上收益（探针 `bench_m1_fusion.cu`）

融合 kernel 模板实例化 `MVAL=1` 后，与逐投影 m1 入口**同 lane-k 子集、同归约
顺序、同树归约**——逐位等价是结构性的，不依赖输入分布：

```
verify,qkv_fused_vs_unfused,bad_bits,0,of,896
verify,gateup_fused_vs_unfused,bad_bits,0,of,4864
```

冷权重组合链（每层不同权重，配对交替测量，8 轮）：unfused 5 kernel/层
0.5027ms vs fused 2 kernel/层 0.3738ms，**median ratio 1.345x**
（8 轮区间 1.322-1.377）。原始输出：`m1fusion-probe-output.txt`。

## 4. 生产端到端 A/B（真实模型，CUDA Graph 开）

基线二进制（修改前）与新二进制交替同轮测量：

| 口径 | 基线 | M=1 融合 | 变化 |
|------|------|----------|------|
| 每 step kernel 数（graph capture 记录） | 389 | **317**（-72 = 3/层 × 24） | fused smallm kernel 48/step 出现 |
| graph 内 wall/步（归因 harness，3 轮配对） | 1.780/1.781/1.970 ms | 1.689/1.638/1.622 ms | 约 -8% |
| `tiny_llm_bench` TPOT（门控版最终二进制，3 轮配对） | 2.013/2.017/2.003 ms | 1.883/1.858/1.860 ms | **median ratio 1.077x（吞吐 519-538 tok/s）** |
| 逐 token checksum | 4952952250420670809 | **逐位一致** | final 6853676602578112948 亦一致 |

正确性：双模型 fixture 下 `ctest` **287/287 通过**（含新增 M=1 bitwise 用例与
arch 门控断言，无跳过）。单次非配对测量曾出现 1.924ms 读数，配对复测确认为
时钟噪声——本机无法锁频，一切性能声明以同轮配对为准。

## 5. 为什么 arch 门控（cc 12.x only）

RTX 4090（sm_89）时代已做过 M=1 融合 prototype：bitwise 同样可保持，但
**冷权重组合链收益不稳定且可低于 1.0**，因此当时明确不启用（见
[2026-11-29-fused-shared-input-smallm 笔记](../../../.agents/notes/implemented/feature/2026-11-29-fused-shared-input-smallm.md)）。
sm_120 上同机制链上 1.345x 且端到端稳定——**跨代结论反转**，与 trifuse
gated_mlp 的 4090/5070Ti 反转同型。无条件启用会使 sm_89 已验证行为面临
退化风险，故 `case 1` 内查询 compute capability，仅 `major == 12` 启用，
其余架构保持逐投影回退。sm_89 机器已回收无法重测，门控是最诚实方案。

## 6. 被否决的替代方案：split-K

同批探针 `bench_m1_splitk.cu`（`splitk-probe-output.txt`）：down proj
（N=896,K=4864）splitk2 kernel 级 9.25→7.39μs（1.25x），但 K=896 的
q/k/v/o 已撞 launch 延迟地板反而更慢，gateup 中性；且 split-K **改变浮点
归约顺序**（max 偏差 2.4e-4，bad_bits 0-14/千），破坏现有 bitwise 契约。
系统级算账：GEMV 全链路仅 ~950μs/2037μs TPOT，即使全部落地端到端收益
~2%，不抵数值契约变更代价。**维持否决**（与 4090 时代审计结论一致）。

## 7. 边界与重访触发

- 收益绑定 Qwen2.5-0.5B 几何（N 小、层多）；hidden 更大的模型 K/V 并行度
  问题占比下降，收益预计减小。
- sm_120 之外架构行为不变；若未来实测 sm_89/sm_90 机器应重测门控边界。
- lm_head fp16 实测 821 GB/s（峰值 92%），无 kernel 级空间；decode 剩余
  大头是 attention（18.8%）与逐投影 o/down GEMM。
