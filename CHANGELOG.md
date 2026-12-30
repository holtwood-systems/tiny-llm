# Changelog

All notable tracked releases of Tiny-LLM are recorded here.

## [Unreleased]

### Breaking Changes（ABI v3）

- `tinyllm_step` 新增必填出参 `int *seq_status`（ABI v2 → v3）。
  返回值语义收窄：`TLLM_OK` 仅表示调用级执行完成，逐序列结果经
  `seq_status[i]`（`TLLM_SEQ_OK`/`TLLM_SEQ_ERR`）表达——单个序列失败
  不再株连整个 batch，且失败序列的 position/KV 不推进（可安全重试或
  释放）。`TLLM_ERR` 保留给调用级违约（空指针、logprobs_k 越界、
  内部缓冲分配失败等）。paged-serving 侧 `tiny_llm_ffi.rs` 同步更新，
  引擎按"调度集合 − 输出集合"归因逐序列失败。

### Added

- 2026-12-01：完成 attention K-row vec8 的 sm120 三臂归因并归档 memcpy 原型负证据：direct 单遍长窗口相对 scalar base 约 −21% 到 −22%；assume-aligned memcpy 原型在 CUDA 13.3/sm120 上性能与正确性持平，但 CUDA 11.8 + GCC 10 CI 编译 attention.cu 时 nvcc segmentation fault。为避免该真实工具链故障，撤回 memcpy 原型；生产实现保留惯用 `uint4` 向量读取，不引入仅为理论类型纯洁性的工具链条件分支。
- 2026-12-01：收紧 attention K-row vec8 边界并完成 FFI 链接审计：half 解包改为显式 16-bit 位提取；visible<64 保留标量路径以消除小形状回归；direct paged 单遍不做全局禁用，因为 RTX 5070 Ti/sm120 复测证明该禁用会造成跨架构退化。生产 direct split-KV visible≥64 路径不变。prompt192 FFI 已确认使用 base/vec8 独立静态库分别链接，不依赖旧 object 前置覆盖；RTX 5070 Ti/sm120 复测 checksum 相同，final/pregate 差距约 0.15%–0.30%。
- 2026-12-01：补充 attention K-row vec8 的 prompt192 FFI 配对与小形状边界：真实 GGUF B=8 graph-on prompt192 为 2.804384→2.698177 ms/step（−3.79%，checksum 相同）；direct splitkv8 kernel sweep 在 visible 8/32 有 0.4–0.5µs 级小幅回归，visible≥64 为正，paged-serving 配对闭环 TPOT p50 c1–c8 −1.7%至−2.9%。证据见 `docs/performance/results/2026-11-30-rtx4090-attention-krow-vec8.md`。
- 2026-11-30：decode attention 的 QK K 行读取在 `head_dim%8==0` 且 16B 对齐时改用 `uint4`/16B 向量加载，`head_dim=64` 编译期展开，非对齐/非倍数几何保留标量 fallback；仍按原 d 升序 FP32 累加，不叠加 V 侧或 GQA 结构变更。RTX 4090 孤立 24 层 graph 原型 B=8/split8 为 −53.2%，真实 GGUF FFI batch graph-on 交替 A/B 为 3.053145→2.832894 ms/step（−7.21%，checksum 相同）；ctest 285/285、targeted memcheck/racecheck 干净。证据见 `docs/performance/results/2026-11-30-rtx4090-attention-krow-vec8.md`。
- 2026-11-30：permuted vec4 推广至全部 w8a16 权重（wq/wk/wv/w1/w3）——M=1 逐投影 GEMV 走已落地的 permuted 入口，M∈{2,4,8} 融合 kernel（qkv/gate-up）新增列内置换向量化变体；每 lane k 子集与累加顺序不变，输出与标量路径 bitwise 相同（ctest 285/285 零失败，含融合 bitwise 生产契约口径测试）。FFI 交替 A/B 数字见 `docs/performance/results/2026-11-30-rtx4090-w8a16-permuted-rollup.md`。
- 2026-11-30：oproj/down 非融合 small-M W8A16 GEMM 改用列内置换布局+向量化解码（scoped 仅 wo/w2）。收益机制经两轮微基准归因：kernel 为内存并行度受限，权重读取 4x 变宽提高每 warp 在途字节并消除逐 k 整数除法；每 lane k 子集与累加顺序不变、输出与原路径 **bitwise 相同**。微基准 combo（oproj+down，24 层冷权重 graph chain）M=2/4/8 分别 −23%/−46%/−30%；FFI 交替 A/B 见 `docs/performance/results/2026-11-30-rtx4090-smallm-permuted-vec4.md`；ctest 284/284 零失败。
- 2026-11-29：CUPTI Activity kernel 归因（绕过本机 ncu 的 ERR_NVGPUCTRPERM 限制）+ 归因驱动的 greedy argmax 两趟并行归约优化。argmax kernel 每 step 135.9→8.0us（B=8，17×）；交替 A/B 墙钟 B=8 graph −3.5%、B=1 graph −7.9%；ctest 281/282 零失败，graph/eager checksum 逐位一致。证据见 `docs/performance/results/2026-11-29-rtx4090-cupti-kernel-attribution.md`。

- 2026-11-29：FFI batch decode 报告补充 serving 闭环交叉链接——paged-serving 同机型同模型当前 HEAD 四臂矩阵 graph-batch/graph-scalar 吞吐 c8 +88.3%，方向一致、幅度收窄；两者口径不同不能换算。见 `docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md`。
- 2026-11-29：建立真实 Qwen2.5-0.5B-Instruct Q4_K_M 的 RTX 4090 FFI B=8 batch decode matrix（模型 SHA256 已校验）：默认 batch graph 3.459825 ms/step，row graph 13.110602 ms/step，batch/row step 时间比 3.789×；该口径不是 serving 吞吐承诺。证据见 `docs/performance/results/2026-11-29-rtx4090-realmodel-ffi-batch.md`。
- 2026-11-29：补充 FP16 small-M LM head targeted compute-sanitizer：memcheck 0 errors，racecheck 0 hazards / 0 warnings。
- 2026-11-29：补充 vocab=32768 合成 FFI batch graph A/B：FP16 small-M median 约 1.012×–1.019×，但单轮重叠且个别配对反转，仅支持弱正向、未观察到稳定退化；不外推端到端 TPOT。
- 2026-11-29：FP16 transposed matmul 在 M∈{2,4,8} 时改用 small-M 行融合 kernel，LM head 权重读取不再随 batch 行重复；RTX 4090 M=8,K=896 kernel 口径 N=32768 为 3.317×、N=65536 为 8.679×，bitwise 对齐，未测真实模型端到端 TPOT。
- 2026-11-29：审计共享输入 small-M 融合向 M=1 扩展：bitwise 可保持，但冷权重 CUDA Graph 组合链正/反序测量收益不稳定且单轮可低于 1.0，故不启用；M=1 仍走原逐投影 transposed GEMV。
- 2026-11-29：补充共享输入 small-M 融合 targeted compute-sanitizer：memcheck 0 errors，racecheck 0 hazards / 0 warnings。
- 2026-11-29：batch decode small-M 路径融合共享输入的 Q/K/V 与 gate/up projection；M∈{2,4,8} 且转置布局/group_size 满足时输出与分开 small-M bitwise 一致，其他情况保留 fallback。RTX 4090 24 层冷权重 CUDA Graph 组合链 1.213×，合成大几何 FFI batch graph 3.082196→2.697708 ms/step（1.143×），未测真实 GGUF 端到端 TPOT。
- 2026-11-29：归档 small-M W8A16 preload/vec4/split-warp 审计负证据：孤立热 cache kernel bench 曾显示 preload 最高约 1.23×，但 24 层不同权重 CUDA Graph 组合链与合成 FFI batch graph 均无收益且寄存器占用上升；生产 kernel 保持原样。证据见 `docs/performance/results/2026-11-29-rtx4090-smallm-preload-audit.md`。
- 2026-11-29：修复 KV OOM 泄漏测试的并行假阳性：改用 KV pool 进程内 live-bytes 记账，不再用 device-wide `cudaMemGetInfo` 判断本进程泄漏。
- 2026-11-29：batch decode 在 direct+split 且 block table/decode_len 连续布局下把逐行 split-KV attention 合并为 batched partial/combine；RTX 4090 B=8、24 层 CUDA Graph 孤立 attention 链最高 4.0×–4.8×；合成大几何 FFI batch graph step 4.107294→3.097828 ms（1.326×）。非连续布局保留逐行 fallback，未测真实模型端到端 TPOT。
- 2026-11-29：batch decode 在 block table 连续布局下把逐行 K/V scatter 合并为一次 batched kernel；RTX 4090 B=8、24 层 CUDA Graph 孤立 scatter 链 0.214391→0.029143 ms（7.357×），非连续布局保留逐行 fallback。未测端到端 TPOT。
- 2026-11-29：补充 direct+splitkv8 targeted compute-sanitizer：racecheck 4/4、0 hazards；memcheck 4/4、0 errors；同时修正 performance index 与 RTX 4090 DPA 报告中“默认仍 legacy/split 关闭”的过时表述，明确历史结论与当前默认的时序关系。
- 2026-11-29：paged decode 默认改为 `direct/auto + split-KV=8`；显式
  `TLLM_PAGED_ATTENTION=legacy` 且未设置 split 时仍回退到旧的 legacy + 单遍语义。
  RTX 4090 kernel sweep 中 direct_splitkv=8 相对 legacy 单遍约 1.37×–4.83×；
  split>1 改变归约顺序，不承诺与旧路径逐位相同。
- 2026-11-29：归档 RTX 4090 paged decode attention kernel sweep：direct 单遍短窗口快于 legacy、长窗口略慢；`direct_splitkv=16` 长窗口显著更快。该归档是默认翻转前的决策证据；后续默认配置见上一条。
- 2026-11-29：补充 decode 小 kernel 组合链测量：四项融合后 24 层 CUDA Graph 孤立链 0.23569→0.12884 ms（1.829×，约 4.452 µs/layer）；该口径省略共同 GEMM/attention，不代表端到端 TPOT。
- 2026-11-29：新增 `paged_gather_blocks_kv` host/device 变体，把 legacy paged 路径的 K/V gather 合并为一次 launch；RTX 4090 kernel pair 0.00566→0.00288 ms，24 层 graph 孤立链 0.04324→0.02116 ms。未测端到端 TPOT。
- 2026-11-29：新增 `paged_scatter_blocks_kv` host/device 变体，把每层新 K/V 两次 paged
  scatter 合并为一次 kernel launch，并复用块表/位置索引计算；非法块 id 跳过语义不变。
  RTX 4090 decode 形状 microbenchmark 中 separate 0.00566 ms、fused 0.00290 ms
  （kernel pair 1.947×）；24 层 CUDA Graph replay 孤立 kernel 链 0.05353→0.02722 ms
  （1.967×）。该结果只说明 kernel 边界减少，未测量端到端 TPOT。证据见
  `docs/performance/results/2026-11-29-rtx4090-paged-scatter-kv.md`。
- 2026-11-29：新增 `kernels::add_bias_qkv_inplace`，在 Q/K/V 三个 bias 都存在时把三次
  broadcast bias add 合并为一次 kernel launch；任一 bias 缺失时保留逐张量 fallback。数值语义
  与旧路径逐元素相同。RTX 4090 microbenchmark 中 separate 0.00855 ms、fused 0.00290 ms
  （该 kernel group 2.950×）；24 层 CUDA Graph replay 孤立 kernel 链 0.06355→0.02286 ms
  （2.781×）。该结果只说明 kernel 边界减少，未测量端到端 TPOT。证据见
  `docs/performance/results/2026-11-29-rtx4090-qkv-bias.md`。
- 2026-11-29：新增 `kernels::add_rmsnorm_inplace`，融合每个 Transformer layer 中
  attention residual add 与 FFN input RMSNorm；残差加法保持旧路径 FP32-add +
  half-round 后再求 RMS 的语义。RTX 4090 microbenchmark 中 separate pair 0.0056–0.0058 ms、
  fused 0.0029–0.0033 ms（batch rows 1–128，1.695×–2.009×）；24 层 CUDA Graph replay
  孤立 kernel 链为 0.07164→0.05353 ms（1.338×）。该结果只说明 kernel
  边界减少，未测量端到端 TPOT。证据见
  `docs/performance/results/2026-11-29-rtx4090-add-rmsnorm.md`。
- FFI 策略 1 decode 路径接入 **CUDA Graph**：句柄级固定 device buffer
  （`g_token_in` / `g_decode_len` / `g_rope_pos` / `g_hidden_row`）承载每步
  token、可见长度与绝对位置；首次 decode 直接执行后在同 stream 捕获
  embed + 逐层 `forwardPaged`，后续 replay。graph 固化的是地址而非内容，
  同一张 graph 可重放任意序列的 decode。`TLLM_FFI_CUDA_GRAPHS=0` 显式
  关闭；捕获/实例化失败自动回退常规路径。**注意：这消除的是 kernel
  launch 开销，不等于 Transformer 层计算批量化**（layer forward 仍逐
  序列执行）。
- `PagedKVCacheView::position_dev`（device int 绝对位置）与
  `kernels::paged_scatter_blocks_dev` / `paged_gather_blocks_dev`：scatter
  起始位置与 gather 可见长度改从 device 内存读取，使 decode 路径的
  paged KV kernel 可被 CUDA Graph 捕获。gather_dev 的 grid 按
  `max_visible_tokens` 满配发射、kernel 内按 `*visible_dev` 早退
  （graph 要求固定 launch 形状）。host 标量路径保留给 prefill 与非
  graph 调用方。
- `tinyllm_step` 策略 1 块表 host 侧 `block_id` 值域校验：坏块表显式
  标记该序列 `TLLM_SEQ_ERR`，不再依赖 kernel 的值域防护把控制面 bug
  吞成静默错误输出。
- `ffi.h` 契约注释澄清：`positions` 两种策略均不生效（序列位置由后端
  `SeqState` 内部跟踪）；策略 1 下 `tinyllm_allocate_sequence` 的
  `num_tokens` 仅登记序列、不参与容量预留（分页容量权威是共享
  block pool + `max_seq_len`）。
- `tests/test_ffi_paged_dispatch.cpp` 新增 ABI v3 用例：混合 batch 中
  一个序列块表不足/未分配时只败自身（`PartialBatchFailureDoesNotCascade`、
  `UnallocatedSeqIdFailsOnlyItself`），且失败序列 position 不推进、
  合法重试成功。

- `TLLM_PAGED_ATTENTION` 开关（`auto | legacy | direct`，大小写不敏感）与
  `TransformerLayer::attentionPaged` 的 decode 路由：`direct` 时 decode 直接调用
  `attention_decode_paged` 并**跳过 gather**；`legacy` 时保留原 gather + 连续 attention
  路径；`auto` 当前等价于 `direct`（设计包 §7 已取消不可达的"按几何回落"分支）。
  **默认（未设置）= legacy**，因此本变更不改变生产默认行为——按设计包 §11，默认值将在
  PR-5 的三路 benchmark 通过后改为 `auto`。非法取值显式返回错误，不静默回退；
  显式选择 legacy 时打一次 `TLLM_WARN`，便于 benchmark / 结果包区分实际走的路径。
  prefill 一律保留 legacy 路径（设计包 §1 non-goals）。
- `kernels/attention.{cuh,cu}::attention_decode_paged`（TLLM-P0-004）：decode 阶段直接
  按物理 K/V pool + block table 寻址的 attention，不再把可见窗口 gather 成连续
  scratch。语义与 "gather 到连续缓冲后调用 `attention_decode`" 完全等价——包括
  非法块 id 与 `b >= table_len` 一律按零行处理（零 K 行点积为 0、零 V 行贡献为 0，
  但仍参与 softmax 归一化）。`visible_tokens` 走 device int，launch 路径无 D2H、
  无分配，保持 CUDA Graph 可捕获。decode 路由由 `TLLM_PAGED_ATTENTION` 控制（见上一条），
  默认 `legacy`，因此生产 decode 路径行为不变。
- decode 的 online-softmax 循环抽取为 `decode_online_softmax` 模板 + 取址策略
  （`ContiguousRows` / `PagedRows`），连续 KV 与分页 KV 共用同一份归约循环。无效行
  由策略返回**共享内存零行**而不是 `nullptr`，循环内因此没有任何有效性分支，累加
  表达式保持不变。该抽取会给 `attention_decode` 带来已测量的 **+1.4~2.3%** kernel
  回归（最坏 +4.9%，同进程交替 A/B，见 issue #8 与设计包 §10.1）；之所以接受，是因为
  复制方案唯一的风险（两份实现漂移）已由下面的"逐位相同"门禁自动覆盖。
- `tests/test_paged_direct.cpp`：direct 路径的差分门禁——同一份 pool 上
  `attention_decode_paged` 与 legacy（scatter + gather + `attention_decode`）的输出
  **逐位相同**（12 组几何 × 3 seed），并另外对照独立 oracle；覆盖非法块 id、
  `visible_tokens = 0`、块表长度不足、多 layer pool offset。
- `tests/paged_attention_oracle.h`（TLLM-P0-002）：不依赖外部 GGUF 的
  paged/contiguous synthetic correctness oracle。纯 host 参考实现，冻结 paged KV
  地址公式、块表长度 contract 与 GQA 映射，并独立计算 fp32 decode attention；
  **不调用** `paged_gather_blocks` / `paged_scatter_blocks` / `attention_decode`。
- `tests/test_paged_oracle.cpp`：上述 oracle 的 kernel 级与 layer 级差分门禁。
  kernel 级把生产 scatter + gather + attention_decode 对照独立参考；layer 级把
  `TransformerLayer::forwardPaged` 的 pool 内容按冻结公式读回，与连续 KV cache
  的可见 K/V 做逐层位级比较。

### Fixed

- 2026-12-30 修复同一 FFI 句柄从小批次切到大批次后重放旧图时使用过期输出
  地址的问题。扩容前销毁全部批量图，后续按需重新捕获。标量图不受影响。
- 2026-12-30 静态库排除 `kernel_bench.cpp` 的 `main`，修复独立链接时
  GoogleTest 入口被基准程序抢先解析的问题。保留独立的 kernel 基准目标。
- 2026-12-30 批量 decode 工作区分配失败时释放已分配成员，调用级异常在
  `tinyllm_step` 内返回 `TLLM_ERR`。混批时清零失败行，避免末端投影读取
  未写入的状态。`TLLM_FFI_DEBUG=1` 可观察批量图重放的提交记录。
- 2026-12-30 将输入切片的两个主机测试独立到 `tests/test_ffi_step_input.cpp`，
  可用 C++17 和 GoogleTest 单独运行，完整 CMake 测试集继续收集。
- 2026-12-30 修复 GPU 门禁对零用例和禁用项的误判，要求有明确的正数测试总量。
  重跑保留此前日志，支持通过 `GPU_GATE_LOG_DIR` 指定目录。新增 CPU 脚本回归。
- 2026-12-01：修复 CI/Pages 遗留红灯：CI clang-format 门禁不再扫描 `docs/performance/results/data/**` 冻结证据附件；维护面源码按 clang-format 18.1.8 重排并恢复格式合规。docs 中指向 `.cu` 证据源码的相对链接改为 GitHub blob 外链，保留 VitePress dead-link 检查。Pages workflow 进一步拆成 build/deploy 两个 job 并使用 `npm ci`，修复 artifact 上传成功后 deploy 立即查询不到元数据的竞态。验证：本地非 docs 维护面 clang-format dry-run 0 违规，`docs/npm run build` 成功；4078600 的 CI/Pages 已全绿。
- 2026-11-29：修复 scalar FFI decode CUDA Graph 在块表增长后漏读 KV：
  decode 视图的 `visible_blocks` 改为固定池上界 `max_num_blocks`；该值只是
  attention kernel 的块表越界保护，实际可见长度仍由 device `decode_len` 界定。
  修复前 graph 会把首个 decode 的 host 块数固化，真实 Qwen2.5-0.5B row-graph
  checksum 与 eager 不一致；修复后一致。
- 2026-11-29：修复 scalar/batch FFI decode CUDA Graph 绕过运行中 attention
  dispatch env 的问题。capture 记录 `TLLM_PAGED_ATTENTION` /
  `TLLM_ATTN_SPLITKV` 原始字符串，replay 前不一致即销毁并按当前 env direct
  execute + 重新 capture；非法 env 因此保持逐序列显式失败，不会被旧 graph
  静默吞掉。`TLLM_FFI_CUDA_GRAPHS` 仍是 load-time 总开关。
- 2026-11-08：C ABI 不再静默忽略 `positions` 与 `TinyLlmConfig` 的 6 个几何
  字段。`positions` 改为必填并校验：prefill 段必须是 `0..len-1` 的连续绝对
  位置，decode 段必须等于后端内部位置计数（调用方 `context_len - 1`），
  decode 的 `seq_len` 必须为 1；不一致返回错误而不是把 token 写到错误的
  RoPE 位置。几何字段传 0 表示由 GGUF 提取，非 0 时必须与 GGUF 一致，
  否则 `tinyllm_load` 返回 NULL 并指出不匹配字段。新增
  `TinyLlmLoadRejectsMismatchedGeometry` 与
  `TinyLlmStepRejectsMismatchedPositions` 回归。
- 2026-11-08：`tinyllm_load` 在任一中间步骤失败时泄漏已分配的 GPU 资源。
  释放逻辑收敛到 `TinyLlmHandleImpl` 析构（权重、RoPE / 激活 / logits /
  分页 KV 缓冲、stream），失败路径上的 `unique_ptr` 在离开作用域时自动回收；
  `tinyllm_free` 简化为 `delete`，与失败路径共用同一套清理。
- 2026-11-08：`GGUFParser::validateTensorShapes` 在 GPU 分配前把已知张量的
  dimensions 与 `ModelConfig` 交叉校验（GGUF 反序维度：`dimensions[0]` =
  in_features）。维度写反（如 `ffn_down` 的 `[in,out]` 颠倒）元素总数不变，
  旧实现会按错误布局静默加载；词表维与 `config.vocab_size` 不一致还会让
  `lm_head_fp16_t` 的转置按错误步长读行。`ModelLoader::loadGGUF` 在缺失检查
  之后调用，错误一次性列出全部不匹配的张量。
- 2026-11-08：旧 CMake（<3.24）的 CUDA 回退架构列表改为按工具链版本生成：
  `70;75;80` 恒有，CUDA ≥11.1 追加 `86`、≥11.8 追加 `89`。原先固定写
  `86;89` 会让 README 声称支持的 CUDA 11.0–11.7 + CMake 3.18–3.23 在 build
  阶段报 "Unsupported gpu architecture"。
- 2026-11-08：`GGUFParser::readTensorData` 在分配前校验声明的张量尺寸不超过
  文件剩余字节。旧路径先按伪造 dimensions 分配（可被构造 GGUF 触发数 GB 分配
  与 OOM-kill）再读文件；新增
  `GGUFParser.RejectsTensorDataExceedingFileRemainder` 回归。
- 2026-11-08：`dequantizeQ4_0` 的 4-bit 展开顺序改为 GGML/GGUF 的
  split-half 布局（低 nibble = 值 `j`，高 nibble = 值 `j+16`），与同文件
  `dequantizeQ5_0` 一致。旧实现按 `2j`/`2j+1` 交错展开，导致 Q4_0 GGUF 的
  每个 32 值块被静默重排、模型输出错误而不报错。新增
  `DequantizeQ4_0.MatchesGGMLSplitHalfLayout` 合成块测试；README 与
  `docs/performance/index.md` 同步把「真实模型验证」限定到 Q4_K_M 实际覆盖的
  Q5_0/Q4_K/Q6_K。
- `LayerWorkspace::allocate` 补齐 `attn_partial` 的分配（`num_heads *
  kAttnMaxSplits * (2 + head_dim)` fp32，布局见 `transformer.h`）。此前 PR-C
  接线时留下了 "EXPERIMENT: allocation disabled" 标记，生产路径上该指针恒为
  `nullptr`；两个 splitkv kernel 入口对 `partial_workspace == nullptr` 的防御
  检查会**静默返回**，注意力输出从未写入，`wo` 投影随后消费 `attn_buf` 中的
  陈旧数据。经 C ABI 表现为 logit 漂移（实测 top-1 prob 0.051 vs 0.009）而非
  崩溃，因此既有 layer 级门禁全部漏检：`SplitKvLegacyAndDirectAgreeBitwiseAtSameSplits`
  比较的是两条同样空转的路径，单遍冒烟检查 5% 相对容差吸收了陈旧读差异。
  由新增的 FFI 级差分门禁（`tests/test_ffi_paged_dispatch.cpp`）捕获。
- `TransformerLayer::forwardPaged` 增加块表长度校验：`visible_blocks` 必须
  `>= ceil(visible_tokens / block_size)`，否则返回错误。此前过短的块表会让
  `paged_gather_blocks` 越界读 `block_table`（未定义行为）；该 contract 已由
  `src/ffi.cpp` 的 `need_blocks` 检查使用，现下移到层入口。
- `KVCacheManager::create` 显式把 `append_pos_` 清零（与 `memory_pool_` 的
  `cudaMemset` 约定一致）。此前依赖 `cudaMalloc` 返回清零内存：调用方未先
  `setAppendPos` 时，`appendKV` 会按未初始化值把 K/V 写到错误位置。
- C ABI 路径（`tinyllm_load`）现在校验模型几何。此前只有 `InferenceEngine::Load`
  调用 `Validator::validateModelConfig`，C ABI 完全不校验：`num_heads` 不被
  `num_kv_heads` 整除时，attention kernel 的
  `kv_head = q_head / (num_heads / num_kv_heads)` 会超出 `[0, num_kv_heads)`，
  最后一个 token 的 K/V 读越过缓冲末尾——Compute Sanitizer 可复现的 illegal
  address，会毒化整个 CUDA 上下文（不只是当次请求失败）。
  `GGUFParser::extractModelConfig` 对这类元数据是"补默认值"而非报错，因此必须在
  进入 kernel 前显式拒绝。校验位置在 `loadGGUF` 之前，对合法模型零行为变化。

### Changed

- C ABI 正常 greedy 路径（`logprobs_k == 0`）现在在每个序列 layer forward 完成后把
  末层 hidden 写入独立 GPU batch buffer；循环结束后批量执行 final RMSNorm、LM head 与
  argmax，并由 `tinyllm_step` 一次性回传该 batch 的 token。C ABI 布局、输出顺序与
  `logprobs` 路径均未改变；请求 logprobs 时仍保留主机侧完整 logits / top-k 计算。
  Transformer layer forward 仍逐序列执行，因此这不是 fused batch，也尚无新的 serving
  性能结论。

### Added

- `kernels/sampling.cu`：多行 GPU greedy argmax，保持 CPU 顺序扫描的同分 token id 选择
  与首项 NaN 语义。
- FP16 转置 LM head 的每行 coalesced 路径，供批量末端输出阶段复用。
- RoPE 内部 CUDA API 新增 `[num_tokens]` device 绝对位置输入，支持 ragged sequence 的
  非连续、非单调位置；现有连续位置 API 与 C ABI 均不变，尚未接入逐层 batch compute。

### Tests

- TLLM-P0-005 FFI 级差分门禁（4 项，`tests/test_ffi_paged_dispatch.cpp`）：把
  direct paged attention 的验证推进到生产 C ABI——按 GGUF v3 规范在测试内构造
  合成模型（F16 tensor、2 层 qwen2 小几何、确定性权重），走完整的
  `tinyllm_load` → `allocate_sequence` → `step`（prefill+decode）→ `free_sequence`。
  断言分级与 kernel/layer 门禁口径一致：`legacy`/`direct`/`auto`/`splitkv=1`
  之间逐位等价（逐步 token id 严格相等，且逐步概率分布在容差 0 下逐位相同）；
  `splitkv>1` 容忍 fp32 归约序差异，改为逐步比较完整输出概率分布
  （|Δprob| ≤ 0.02，direct 与 legacy 两条 splitkv 入口都覆盖）；decode 固定喂
  token 使单步 argmax 翻转不会级联污染后续比较，块表随可见窗口在 decode
  中途增长（第 17 步跨进第 5 块）；概率比较显式拒绝 NaN 并过滤 top-k 哨兵。
  另覆盖：策略 2（`max_num_blocks == 0`）不受开关影响；块表不足返回
  `TLLM_ERR` 且序列保持可用；非法 `TLLM_ATTN_SPLITKV` 取值干净失败且句柄
  可恢复。该门禁落地即捕获上方 `attn_partial` 未分配的生产缺陷。
- TLLM-P0-004 dispatch（8 项，`tests/test_paged_dispatch.cpp`）：用"共享 scratch 是否被
  写入"直接观测路由结果——legacy 必须 gather（scratch 被覆写），direct 必须不碰
  scratch；覆盖默认值=legacy、`auto`/`direct`、大小写不敏感、非法取值显式失败、
  prefill 不受开关影响；并做**层级端到端**逐位比对（同一 pool 上 direct 与 legacy 的
  decode 输出逐位相同，含连续多步）。变异检验：忽略开关一律 direct → 3 项失败；
  dispatch 处把 `table_len` 传 0 → 层级逐位比对失败（max|diff| 0.011）；
  非法取值静默回退 → 对应用例失败。
- TLLM-P0-004 direct paged kernel（5 项）：direct 与 legacy 在同一 pool、同一块表、
  同一输入下**逐位相同**；`compute-sanitizer --tool memcheck` 0 error。变异检验三项：
  ① 块内偏移写错（`r+1`）→ 被逐位门禁捕获；② 去掉 `table_len` 防护 → 被短块表用例
  捕获；③ **在共享循环里丢掉 online rescale**（两条路径同等出错）→ 逐位门禁通过、由
  独立 oracle 捕获——这验证了"共享归约 + 独立参考"分层门禁的必要性。
  边界：本变更只测 kernel 级接口；dispatch 由另一条 commit 接入，也不产生任何
  性能数字（kernel 级收益必须由后续 benchmark PR 单独给出）。
- TLLM-P0-002 oracle（8 项）：kernel 级与 layer 级 paged/contiguous 差分，覆盖
  block_size 1/16/32、跨块尾部、MHA/GQA/MQA、head_dim 32/64/128、绝对位置增量
  scatter、多 layer pool offset、非法块 id 与过短块表、随机 seed；oracle 已做变异
  检验（破坏 scatter 位置写入或 layer 步长会分别被对应门禁捕获），
  `compute-sanitizer --tool memcheck` 0 error。边界：被测路径仍是
  scatter → gather → continuous attention，**不是** direct PagedAttention；
  本变更不产生任何性能数字。
- 新增 `tests/test_validator.cpp`（纯 host，无 GPU 也运行）：`validateModelConfig`
  的 9 项单元测试（此前 `Validator` 零覆盖，含全部非整除 head 组合的穷举），
  以及 2 项 C ABI 边界回归——用字节级构造的 GGUF 断言 `tinyllm_load` 拒绝
  `14/3` 几何、且不误拒 `14/2`。变异检验：移除 `tinyllm_load` 中的校验调用会让
  边界测试失败。
- CUDA kernel 直接对照 CPU greedy（跨 block scan、同分 token、首项 NaN 与双行 batch）；
  batch final RMSNorm / LM head 对照逐行单 token 路径，转置 FP16 M=4 对照 reference。
  RoPE 每 token 位置数组以非连续、非单调位置逐元素对照 CPU half-split 参考。
  真实 GGUF 门控对照 device 与 host/logprobs 路径连续 4 token、分页/连续 KV 差分；
  paged-serving `tiny-llm` feature 的真实后端、文本与三并发分页 e2e 复验通过。

## [2.0.2] - 2026-08-28

### Fixed
- 修复 `tiny_llm_bench` 指标口径：TTFT 与 TPOT 改为从同一次 `generate()` 请求取样，
  不再用独立 1-token 请求从另一条完整请求中相减；`GenerationStats` 新增
  `time_to_first_token_ms`，真实模型 Graph on/off 测试断言该字段有效。
- benchmark 不再把加载前/运行后的 `cudaMemGetInfo` 差值冒充“峰值显存”，统一改称
  常驻显存差值；删除从未赋值的 `GenerationStats::peak_memory_bytes`。
- 澄清并收紧 `tinyllm_step` 的 logprobs ABI：输出缓冲区至少为
  `num_sequences * logprobs_k * 2` 个 `float`；拒绝负 `logprobs_k`、超过词表大小
  或请求输出但传空缓冲区。新增双序列 stride 与首尾 canary 回归测试。
- Unicode 类别表生成器固定并校验 Unicode 15.0.0，生成文件标注不再错误声称 15.1；
  生成区间用 clang-format guard 保持确定性，格式 CI 明确豁免只读 tokenizer fixture。
- 按 CI 使用的 clang-format 18 统一 FFI、benchmark JSON 输出与模型权重结构体排版，
  消除本机缺少同版本格式器时未被发现的远端 Format 门禁失败。
- CUDA 安装 Action 更新至 `Jimver/cuda-toolkit@v0.2.23`，并把版本写成完整的
  `11.8.0`，避免 Node.js 24 执行环境把 `11.8` 判为无效语义版本而阻断构建。
- 补齐 `ExecutionCommon` 与超长输入回归测试的 GPU-less 门控；CUDA runtime 返回
  `cudaErrorNoDevice` 时按其他 GPU 测试的既有约定跳过，而不是误判为功能失败。
- GGUF 解析器健壮性加固（审计 llama.cpp#26366/#26978 同类问题时发现并修复）：
  - `readTensorInfoEntry`：`n_dims` 原无上限，文件可控的恶意值（如 0xFFFFFFFF）
    会使 `dimensions.resize` 尝试 ~32GB 分配，未捕获的 bad_alloc 直接 abort；
    现按 GGML_MAX_DIMS(4) 拒绝
  - `readTensorData`：`data_offset_ + tensor.offset` 无溢出检查，64 位回绕后
    seek 到错误偏移读垃圾数据（静默损坏）；现相加前拒绝
  - 两个字节级构造的回归测试（`test_gguf_parser.cpp`）；当前全量 193 测试通过

### Changed
- `tiny_llm_bench --json` 升级为 schema v2：stdout 只输出一个合法 JSON 对象，包含
  GPU、warmup/iterations、Graph 实际 enabled/captured 状态；单 token 场景的 TPOT/tok/s
  输出 `null`。`--graphs` 现显式启用，且与 `--no-graphs` 冲突时失败。
- 修正性能方法论：llama.cpp `-t` 是 CPU 线程数而非采样开关；`llama-bench pp1`
  不再标为 TTFT；合成 decode 吞吐与同 prompt `llama-cli --temp 0` 行为核验分开报告。
- 新增 2026-08-23 CUDA Graph schema v2 clean-commit 正式 A/B：5 组交错配对、
  10 个独立进程均归档原始 JSONL；TPOT 跨进程中位数 8.322→5.225 ms（-37.2%），
  decode 吞吐 120.168→191.384 tok/s（+59.3%）。同时提供机器可读聚合、模型哈希、
  常驻显存口径与 ncu/nsys 限制；TTFT 因配对波动不作改善声明。
- 更新 VitePress 文档依赖锁文件到兼容范围内的安全补丁版本，`npm audit` 从 12 项降至
  4 项；剩余项均来自 VitePress 1.6.4 的 Vite 5/esbuild 链，当前无兼容修复，未强制
  升级到 VitePress 2 alpha。
- 面向用户的 GitHub 链接统一为 `github.com/open-infra-ai/...`（tokenizer 差分夹具原文不改）
- 默认 CUDA 架构加入 sm_70（`CMAKE_CUDA_ARCHITECTURES` 非新版本路径下为 `70 75 80 86 89`）
- `model_loader` 中 `data_t` 显式 `* sizeof(int8_t)`（显式以字节为单位的语义，避免换量化元素类型时踩坑）
- 消除 `quantizeF16ToW8A16` 中冗余的 `static_cast<half>(scale)`

### Added

- gpt2 风格字节级 BPE tokenizer：从 GGUF 读取 tokens/merges/token_type，
  手写 Qwen2 预分词正则（Unicode 感知）+ GPT-2 字节编码 + BPE 合并，
  支持 CONTROL/USER_DEFINED 特殊 token 精确隔离与字节级无损 decode
- `loadTokenizerData`：从 GGUF 元数据提取 TokenizerData
- 测试：tokenizer 差分测试（对照 HuggingFace tokenizers 库，30 例 417 token
  逐 id 对齐 + decode 无损往返），门控于 TLLM_GGUF_TEST_MODEL

- Q5_0 / Q4_K / Q6_K GGUF 反量化（Q4_K_M 文件的实际量化类型）
- 架构感知的 GGUF 配置提取：按 general.architecture 前缀读取（qwen2/llama/...），
  vocab_size 从 tokenizer.ggml.tokens 数组长度派生
- `tiny_llm_demo --inspect model.gguf`：CPU-only 的 GGUF 配置/tensor 摘要
- 测试：合成块反量化单元测试（期望值来自 Python gguf 参考实现）；
  真实模型门控测试（TLLM_GGUF_TEST_MODEL）

### Fixed

- **各投影使用自身 group_size 反量化**：attention/attentionPaged/feedForward 不再复用
  `wq`/`w1` 的 group_size，K/V/输出与 gate/up/down 各按各自张量的 group_size 索引 scale
  （异构/重量化场景下原实现 scale 行号整体错位）
- **softmax 改为 O(1) 共享内存**：旧实现按 `(seq_len+32)*4B` 缓存 exp 值，
  seq_len ≈ 12K 即超 48KB 动态共享内存上限导致 launch 失败；现三遍法（max → sum → 重算 exp），
  任意 seq_len 正确
- **paged 块 id 值域防护**：`paged_scatter/gather_blocks` 增加 `max_num_blocks` 参数，
  越界块 id 跳过写入（scatter）/写 0（gather），坏块表不再造成越界访存毒化 CUDA 上下文
- **GGUF 计数上界校验**：`tensor_count`/`metadata_kv_count` 超 `1<<20` 直接报错，
  损坏/恶意文件的巨大计数不再穿透 `parse()` 抛 `length_error`/`bad_alloc`
- **UTF-8 continuation 校验**：多字节序列后续字节必须为 0x80–0xBF，否则 leader 按单字节
  回退（与 HF GPT-2 byte-level 语义一致）；残缺尾部逐字节处理；新增 `decodeUtf8Codepoints`
  诊断接口
- **Qwen2 attention bias 缺失（GPU 端到端乱码根因）**：加载并应用 attn_q/k/v.bias，
  补齐 Qwen2 系 q/k/v 投影的 bias 项；修复后输出与 llama.cpp 前 14 token 完全一致
- **共享层工作区（OOM 修复）**：中间激活缓冲改为所有层复用（LayerWorkspace），
  修复 24 层每层独立分配导致的显存爆炸（0.5B 模型在 6GB 卡无法加载）
- **attention O 投影非就地（未初始化内存/不确定输出）**：注意力输出改用独立 attn_buf，
  修复就地 matmul 输入被覆盖导致的数据竞争与不确定生成
- **lm_head 支持 FP16**：output 层不量化，保持 logits 精度（W8A16 作为后备）
- calculateSize 不再对未知量化类型按 FP16 估算（会导致静默错位读取），改为显式失败
- 移除断言旧行为（"GGUF 运行时加载不支持"）的过时测试，改为验证真实的加载错误路径

### Fixed（2026-08-21 bug 专项修复）

- **add_bias_inplace kernel 越界写**：`add_bias_kernel` 增加 `idx >= rows*cols` 边界
  检查（grid 按 ceil(total/256) 启动，尾块线程在非 256 倍数尺寸下会越界读写；
  Qwen2 系 hidden=896 的 decode/奇数 token prefill 会触发）
- **CUDA Graph H2D host 源指针固化（未定义行为）**：decodeStep 的 token_id /
  decode_len / rope_pos 与 setAppendPos 的 H2D memcpy 源指针由栈/临时变量改为
  引擎/KVCache 成员变量——graph capture 会固化 host 指针并在重放时读取当前值，
  此前正确性依赖栈地址复用（未定义行为）
- **CUDA Graph 捕获异常路径 stream 卡死**：capture 中抛 CudaException 时补充
  `cudaStreamEndCapture` 清理，避免 stream 永久停在 capture 状态
- **repetition_penalty 静默失效**：实现 llama.cpp 语义的重复惩罚（负 logit ×
  penalty、正 logit ÷ penalty，作用于 prompt + 已生成 token），greedy 与各
  采样策略统一生效；新增 `applyRepetitionPenalty` 公共静态辅助（供测试）
- **重复 seq_id 分配泄漏**：`KVCacheManager::allocateSequence(seq_id, ...)` 与
  FFI `tinyllm_allocate_sequence` 显式拒绝已存在的 seq_id，避免旧 slot 永久泄漏
- **FFI 越界校验缺失**：prefill 长度 / decode 绝对位置增加 `max_seq_len` 边界
  校验（hidden_buf 与 RoPE 表越界防护）；`logprobs_k` 增加 vocab_size 上限
- **异常路径 GPU 资源泄漏**：`InferenceEngine` 构造函数与 `ModelLoader::loadGGUF` /
  `loadBin` 增加 try/catch 清理（CUDA_CHECK 抛出时释放裸指针与已上传权重）
- **GGUF head_count_kv 缺失静默错配**：MHA 老 GGUF 缺该键时显式回退 num_heads，
  不再保持默认 32
- **GQA/head_dim 整除校验**：`validateModelConfig` 校验 `num_heads % num_kv_heads`
  与 `hidden_dim % num_heads`，畸形配置显式报错而非静默截断
- **权重 tensor 维度防御**：`load_quantized` / lm_head 校验 `dimensions.size() >= 2`
- **CLI `--max-tokens` 非法输入**：`std::stoi` 异常捕获 + 正值校验，不再直接 abort
- 清理编译警告：loadGGUF 未用变量、attention() 未用 position、kernel_bench 未用 name

### Added

- C ABI 执行后端（`include/tiny_llm/ffi.h` + `src/ffi.cpp`）：`tinyllm_load` /
  `tinyllm_step` / `tinyllm_allocate_sequence` / `tinyllm_free_sequence` / `tinyllm_free`，
  契约与 paged-serving `src/tiny_llm_ffi.rs` 逐字段对齐（策略 2：连续 KV，位置引擎内部跟踪）。
  真实模型端到端验证：prefill/decode 步进生成与 demo CLI 输出一致。

### Tests

- **repetition_penalty 单元测试**：llama.cpp 语义（正/负 logit、no-op、越界 id 忽略、
  greedy 避开重复 token）
- **重复 seq_id 拒绝测试**：KVCache 二次分配同一 id 返回错误且不消耗新 slot，
  释放后可复用
- **add_bias 非对齐尺寸测试**：rows*cols 非 256 倍数时结果正确且不越界
- C ABI 端到端测试（TLLM_GGUF_TEST_MODEL 门控）：load/allocate/step/free 全流程 +
  非法参数错误处理
- W8A16 大矩阵差分测试（M*N >= 4096 走 tiled 分支，与 reference 对齐）
- Attention GQA decode 与 CPU 参考逐元素对比（此前仅验证"不 crash/非零"）
- 真实模型权重量化往返测试（反量化 -> 转置 -> W8A16 量化 -> 重建误差受控）
- demo CLI 支持 `--prompt` / `--max-tokens` / `--show-tokens` / `--use-reference`（GPU 端到端生成入口）

### Verified

- tokenizer：C++ encode 与 HuggingFace tokenizers 权威实现逐 id 一致
  （151936 词表，含 CJK/emoji/缩写/空白/特殊 token 等 30 例）

- Qwen2.5-0.5B-Instruct Q4_K_M（GGUF v3，291 tensors，469MB）：
  配置提取与 Q5_0/Q4_K/Q6_K 首块反量化同 Python gguf 参考实现一致

## Releases

| Version | Date | Summary |
|---|---|---|
| v2.0.2 | 2026-04-27 | Code quality improvements, GGUF quantization utilities, and repository cleanup |
| v2.0.1 | 2026-04-16 | Bug-fix release for scale-dimension handling and loader cleanup |
| v2.0.0 | 2026-03-09 | Core engine milestone with KV cache API redesign |

## Policy

- This file is the only tracked changelog in the repository.
- Keep entries short and focused on meaningful user-facing or maintainer-relevant milestones.
- Do not duplicate release history in the documentation site.
