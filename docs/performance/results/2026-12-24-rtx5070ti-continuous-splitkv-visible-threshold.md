# 2026-12-24 RTX 5070 Ti：continuous split-KV 按 visible 阈值自适应

> 本报告记录 continuous decode 在 `TLLM_ATTN_SPLITKV` 未设置时，按 host
> `position+1`（visible_len）选择默认 split：`>=384 ? 16 : 8`。显式 env 仍完全覆盖，
> paged/prefill 不变。**结论绑定 RTX 5070 Ti/sm_120、Qwen2.5-0.5B Q4_K_M、prompt448
> workload 与当前 nvcc 13.3；prompt448 eager CUPTI attention -5.2~5.9%、total
> -0.49~0.56%，但 FFI eager wall 与 production TPOT 受噪声影响未形成干净 wall 闭合，
> 按诚实边界记录。**

## 1. 环境与 provenance

| 项 | 值 |
|----|-----|
| 日期 | 2026-12-24 |
| GPU | NVIDIA GeForce RTX 5070 Ti，compute capability 12.0 |
| 驱动 / CUDA | driver 13040、runtime 13030、nvcc 13.3.73 |
| 模型 | `qwen2.5-0.5b-instruct-q4_k_m.gguf`（24 层，hidden 896，vocab 151936） |
| baseline | `426b05e`（non-dual RMSNorm warp-group output 已落地） |
| fused | 本补丁工作树；仅改 continuous decode 默认 split 选择与对应测试 |
| 原始数据 | `data/2026-12-24-continuous-splitkv-visible-threshold/` |
| 机器限制 | 不能锁频；FFI eager wall host 开销大，production TPOT 多轮噪声约 ±2% |

baseline binary 从 `426b05e` 的 `git archive` 快照独立编译；fused 测量 binary 来自
当前工作树。`sass-baseline-vs-final.txt` 显示 120/120 device function normalized
instruction streams 与 baseline 完全一致（只改 host dispatch）；测量 binary 与最终
build 120/120 一致。

## 2. 问题与方案

既有 `.agents/notes/implemented/feature/2026-12-24-contiguous-splitkv-default.md`
选择固定 split8 作为短 prompt（1 token）与长 prompt（449 tokens）折中：既有 sweep 中
visible≥384 时 split16 更快（visible448 isolated 7.084 vs split8 7.473 μs/层；长
prompt TPOT split16 1.766ms vs split8 1.827ms），但短 prompt split8 1.597ms 略优于
split16 1.622ms。

当前 RTX 5070 Ti/Qwen2.5-0.5B Q4_K_M、prompt448 continuous FFI strategy2 eager CUPTI
复测：显式 split8 attention 约194 μs、total 约1403 μs；显式 split16 attention 约
181.5 μs、total 约1398 μs。固定 split8 在长窗口仍留下 attention headroom。

最终契约：

1. continuous `attention()` 的 decode 分支（`num_tokens==1 && decode_len!=nullptr`）
   在 `TLLM_ATTN_SPLITKV` 未设置时，用 host `position+1` 作为 visible_len 选择默认：
   `visible_len >= 384 ? 16 : 8`。
2. 显式 `TLLM_ATTN_SPLITKV` 始终覆盖默认（含 `0/1/4/8/16/32` 与非法值显式失败）；
   不改 paged direct/scalar/legacy 默认，不改 prefill。
3. InferenceEngine CUDA Graph 在首次 decode 捕获时按当时 `position+1` 固化 split：
   长 prompt（如448/449）首次 decode 即 capture split16；短 prompt capture split8。
   短 prompt 增长跨过 threshold 后 graph 仍保持 split8（不劣化，但不会自动重录
   split16），作为已知边界记录；不引入 graph bucket 生命周期。
4. split>1 既有非 bitwise 契约不变；显式 `=1` 仍是逐位锚点。

## 3. 正确性证据

| 门禁 | 结果 |
|------|------|
| `ContiguousSplitKvDispatchTest.*` | **6/6 passed**：短 visible 默认等价显式 split8 且写 partial8；新增 `LongVisibleDefaultUsesSplitKv16AndWritesPartials`（prompt384、decode visible385）默认与显式 split16 逐 bit 一致且写满16槽；0/1、非法值、prefill 不受影响 |
| 完整 `ctest`（真实 Qwen fixture 启用） | **0 failed out of 322**；仅可选第二模型 fixture skip（`ctest-output.txt`） |
| targeted FFI/paged/CUDA Graph + contiguous dispatch | **22/22 passed**（`targeted-ffi-graph-tests.txt`） |
| targeted `compute-sanitizer` memcheck / racecheck | 25 tests 覆盖 ContiguousSplitKvDispatchTest 全套、RMSNorm、QkvEpilogue、FFI/lane/pair；memcheck `0 errors`，racecheck `0 hazards` |
| 真实模型 greedy canary checksum | baseline/adapt/显式8/显式16 fixed-input checksum 相同（仅 canary，不改变 split>1 非 bitwise 契约，也不作为路由证明） |
| sm_120 SASS 对照 | baseline/final 120/120 device function normalized streams 全部一致（host dispatch 改动，无 device kernel 变化）；测量 binary 与最终 build 120/120 一致 |

## 4. eager CUPTI device-time

`bench_ffi_contig_attrib.cu` 使用真实 GGUF、FFI strategy 2 continuous KV、
prompt448、4 warmup 后测 8 decode step；表中为 step median。

| batch | 段 | baseline `426b05e` | adaptive | delta |
|------:|----|-------------------:|---------:|------:|
| B=1 | attention | 192.64 μs/step | 181.36 μs/step | **-11.28 μs（-5.86%）** |
| B=1 | total kernel duration 算术和 | 1392.66 μs | 1385.89 μs | **-6.77 μs（-0.49%）** |
| B=8 continuous | attention | 1529.76 μs/step | 1449.63 μs/step | **-80.13 μs（-5.24%）** |
| B=8 continuous | total | 8884.00 μs | 8834.28 μs | **-49.72 μs（-0.56%）** |

kernel 数保持 B=1 197→197、B=8 continuous 1549→1549。显式控制组（同一 adaptive
binary、B=1）：显式 split8 attention 194.04 μs / total 1403.07 μs；显式 split16
attention 181.53 μs / total 1397.70 μs；运行间 total 噪声约1%，attention 方向与
默认 adaptive 一致。

## 5. wall / production TPOT（诚实边界）

### 5.1 FFI strategy 2 eager wall（prompt448）

- adaptive vs baseline B=1 6 轮 delta：`-6.368%, +0.527%, +2.604%, +2.965%, +2.740%,
  +2.846%`，median +2.672%、mean +0.886%、1/6 负。
- adaptive vs baseline B=8 continuous 4 轮 delta：`+0.918%, +1.506%, +1.694%,
  -2.849%`，median +1.212%、mean +0.317%、1/4 负。
- 同一 baseline binary 显式 split8 vs split16 B=1 6 轮 delta：`+1.603%, -9.305%,
  +6.245%, -0.229%, +1.003%, -2.676%`，median +0.387%、mean -0.560%、3/6 负，
  range -9.305%..+6.245%。

结论：FFI eager wall 的 host/同步开销与噪声远大于约0.5% device 收益，不能形成
正向 wall 证明；显式同二进制控制组范围也说明噪声极大。

### 5.2 production `tiny_llm_bench` 长 prompt TPOT

`measure_tinybench_paired.py`，prompt=`'hello '*448`（prompt_tokens=449），
`--max-tokens 64 --warmup 2 --iters 8`，CUDA Graph 默认开启；baseline `426b05e` vs
adaptive：

- 首次 4 轮 delta：`-0.039%, +2.317%, +2.983%, +1.876%`，median +2.097%、mean
  +1.784%、1/4 负。
- 重跑 4 轮 delta：`+0.639%, +1.210%, -1.832%, -0.281%`，median +0.179%、mean
  -0.066%、2/4 负。
- 同一 baseline binary 显式 split8 vs split16 4 轮 delta：`-4.305%, -0.897%,
  +0.146%, -6.493%`，median **-2.601%**、mean -2.888%、3/4 负，range
  -6.493%..+0.146%。

结论：同一 binary 的显式 split16 控制组方向支持长窗口 split16 更快，且既有
[continuous split-KV 报告](2026-12-24-rtx5070ti-contiguous-splitkv.md) 的长 prompt
TPOT sweep 也支持 split16；但 adaptive binary 的 production TPOT 两次运行噪声大、
符号混合，**不把 TPOT 当强正向闭合证据**。本改动主要由确定性 attention device-time
收益与显式控制组方向支持，wall/TPOT 按噪声边界记录。

## 6. 实现取舍与边界

- **阈值384**：来自既有 isolated/TPOT sweep 中 visible256 split8 更快、visible448
  split16 更快的保守分界；不是所有 visible/模型的理论最优。
- **不引入多 bucket graph**：短 prompt 增长跨阈值不会自动重录 split16，但不劣化；
  完整按 visible 多 bucket 生命周期留作后续。
- **host `position+1` 而非 device visible**：split 是 launch grid 参数，graph 固化；
  host position 与既有 visible=position+1 契约一致，长 prompt 首次捕获即生效。
- **不改 device kernel**：120/120 SASS 与 baseline 相同，收益来自 split 选择；split>1
  非 bitwise 契约与显式 `=1` 锚点不变。
- **只绑定当前 GPU/模型/workload**：FFI eager wall 与 TPOT 噪声大；不外推到其他 prompt
  长度、模型、硬件或 batch continuous。

## 7. 重访触发

- 若 fused combine 后 split16 的 TPOT 优势需要再次确认，应使用同一 binary 显式
  split8/16/32 控制组与更长 iters/更多轮；当前显式控制组仅4轮。
- 若实现按 visible 多 bucket graph，短 prompt 增长跨阈值也可自动切换，需重测阈值与
  graph 生命周期测试。
- 若 paged direct、prefill 或 continuous batch>1 成为主要 workload，不能沿用本结论。
- 若 attention kernel 结构、K/V 向量宽度或模型几何变化，需重新 sweep split 值。

## 8. 数据索引

- 分析汇总：`data/2026-12-24-continuous-splitkv-visible-threshold/analysis-output.txt`
- CUPTI/wall harness：`bench_ffi_contig_attrib.cu`、`bench_ffi_contig_wall.cu`
- FFI wall 配对脚本：`measure_paged_batch_wall_paired.py`
- CUPTI：`contig-b{1,8}-{nondual,adapt}.csv.gz` 与 `.out`；显式控制组
  `contig-b1-adapt-s{8,16}.csv.gz` 与 `.out`
- FFI wall：`adapt-wall-b{1,8}.jsonl`、`adapt-wall-b{1,8}-analysis.txt`；
  `split-wall-b1.jsonl`、`split-wall-b1-analysis.txt`
- production TPOT：`tinybench-adapt-long.jsonl`、`tinybench-adapt-long-rerun.jsonl`、
  `tinybench-split-s16-vs-s8-long.jsonl`、对应 `*-analysis.txt`、
  `measure_tinybench_paired.py`
- correctness/测试日志：`ctest-output.txt`、`targeted-ffi-graph-tests.txt`、
  `contiguous-splitkv-tests.txt`、`sanitizer-memcheck.txt`、`sanitizer-racecheck.txt`
- codegen 对照：`sass-baseline-vs-final.txt`、`sass-measured-vs-final.txt`、
  `compare_sass_normalized.py`
- 格式回归对照：`format-check.txt`；SHA256 登记：`data/SHA256SUMS`
