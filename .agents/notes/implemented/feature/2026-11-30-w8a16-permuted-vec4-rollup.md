# Agent Note: permuted vec4 推广至 wq/wk/wv/w1/w3（M=1 GEMV 与融合 kernel）

Status: implemented

## Problem

permuted vec4 落地后的新 CUPTI 归因（eager 口径，数据在
`docs/performance/results/data/2026-11-30-cupti-attribution-post-permuted/`）：

- B=1（kernel time 2155us/step）：qkv/gate/up 逐投影 m1 GEMV x120 = 713us（33%）；
  elementwise 小 kernel 群固定约 504us（23%）；lm head 289us 已贴带宽地板
  （272MB 权重 / 纯读带宽的 1.06-1.15×，空间 ≤15%，不立项）。
- B=8（3385us/step）：permuted oproj/down 1055us（31%）；融合 gate/up（Li2）
  651us + 融合 qkv（Li3）336us = 986us（29%）；attention 515us；lm head 313us；
  elementwise 约 504us 固定。

wq/wk/wv/w1/w3 的 data_t 仍是标准布局、解码走标量 stride-32 + 逐 k 整数除法
——与 oproj/down 优化前完全同构。permuted vec4 的收益机制（权重读取 4x 变宽
提高每 warp 在途字节 + 除法消除）对该类权重同样成立，且每 lane k 子集与
累加顺序不变的 bitwise 论证已在 oproj/down 落地中验证（ctest bitwise +
bad_bits=0）。融合 kernel（smallm_fused_transposed Li2/Li3）内循环与标量
smallm 逐行相同（已核对源码），同一置换语义直接适用。

## Decision

将 permuted 布局推广到全部剩余 w8a16 权重（wq/wk/wv/w1/w3）：

1. loader：5 张权重改用 transpose_int8_permuted（wo/w2 已置换，即全量置换）。
2. M=1 逐投影 GEMV：transformer 调用点切到 w8a16_matmul_permuted（入口与
   kernel 已存在，已 bitwise 验证）。
3. 融合 kernel：新增 smallm_fused_permuted 变体（Li2/Li3），内层向量化解码
   与 smallm_permuted 相同；融合调度入口按同一 K%128/gs%128 规则 dispatch，
   非 conforming 回退走现有路径。
4. 验证链同前：kernel bitwise 测试（融合 permuted vs 融合标量 + M=1 路径）
   → ctest → FFI 交替 A/B B∈{1,2,4,8}。

收益预估（仅方向性，以实测为准）：B=1 qkv/gate/up GEMV 713us 与 B=8 融合
986us 均为权重流主导，参照 oproj/down 微基准 M=2/4 −23%/−46% 与 M=1 GEMV
已贴地板但 vec4 仍有 −23%（M=2 combo）的实测，预期 kernel 级 −15%~−30%。

## 实现设计（已定型，2026-11-30 会话确认）

1. `launchSmallMFused` 内部 dispatch（kernels/w8a16_matmul.cu ~line 600）：
   K%128==0 且 gs%128==0 → 新增 `w8a16_matmul_smallm_fused_permuted_kernel
   <MVAL,COUNT>`（内层解码照抄 smallm_permuted：uint32 在 g*32+lane、scale
   每组一次 srow[(128*g)/gs]、k0=lane+128g、j 步进 32；外层 flat_col→part
   映射照抄标量 fused kernel）；K%128!=0 → 现有标量 fused（布局未置换）；
   K%128==0 且 gs%128!=0 → 返回 false（生产不存在）。**不改函数签名，
   transformer 融合调用点（行 111/121）零改动**。
2. transformer 逐投影 `w8a16_matmul` → `w8a16_matmul_permuted` 共 11 处：
   行 481/484/487、616/622/628、697/700/703（q/k/v x3 组）与 830/835
   （w1/w3）。大 M prefill 也安全（permuted 入口大 M 走非转置 tiled）。
3. loader：GGUF 路径 load_qw 对 wq/wk/wv/w1/w3 加 permuted=true（5 处，
   参照 wo/w2 已落地的写法）；binary 路径 load_qweight 同 5 处。
4. 测试：fused permuted bitwise——对比 tryFused 路径 vs 逐投影参考输出
   逐位一致（可在 test_w8a16_matmul.cu 仿照 permuted bitwise 测试构造
   2/3-operand 情形）；M=1 推广已由既有 PermutedFastPath 测试覆盖机制。
5. 验证链：远程 build_tllm.sh + build_tllm_tests.sh + ctest → FFI 交替 A/B
   （/tmp/prep_ab.sh 模式：stash 构建 baseline lib+harness A、恢复构建 B；
   /tmp/ab_permuted.sh 交替脚本模式，B∈{1,2,4,8} 3 轮）→ 笔记转 implemented
   + CHANGELOG + verify-notes rc=0 → 提交推送。harness 重编译必须链接新
   libtiny_llm.a。eager CUPTI 归因数据在
   docs/performance/results/data/2026-11-30-cupti-attribution-post-permuted/。
6. 远程机器 root@222.210.35.170:40000；归因 harness bench_ab_A/B 在
   /root/holtwood-work/attrib/；构建脚本 build_tllm.sh/build_tllm_tests.sh。

## Alternatives considered

- lm head 优化：不立项。289-313us 已达纯读带宽地板的 1.06-1.15×。
- elementwise 小 kernel 合并（约 504us/step 固定）：候选但暂缓。单 kernel
  2-3.7us 而数据量仅 ~14KB（B=8），为延迟/占用率地板；graph 内真实占比
  小于 eager 口径，且 bias/rope/rmsnorm 合并涉及跨 kernel 数据依赖重排，
  收益证据不足。待 w8a16 推广闭环后再评估。
- dp4a/张量核重构 small-M 计算：放弃本轮。改变数值语义（int32 累加非
  bitwise），论证成本高、工程量大。
- 只做 M=1 推广不动融合 kernel：范围不完整——B∈{2,4,8} 融合路径仍消费
  同一 data_t，布局必须全路径统一，不可分割。

## 结果与代价

- 正确性：ctest 285/285 通过 0 失败。fused bitwise 测试改造为生产契约
  口径（fused 传 permuted 布局 vs 逐投影标准布局标量路径，M∈{2,4,8} 逐位一致）；
  新增 gs%128!=0 且 K%128==0 时 fused 拒绝回退测试。
- FFI 交替 A/B（RTX 4090，qwen2.5-0.5b Q4_K_M，graph on，3 轮交替，
  A=wo/w2-only permuted（3258599）、B=全量推广）：
  B=1 1.7951→1.6910ms/step（−5.8%）、B=2 1.8033→1.6981（−5.8%）、
  B=4 2.3625→1.9958（−15.5%，逐轮极稳定）、B=8 3.1090→3.0588（−1.6%）。
  每个 B 值内 checksum canary 逐位一致。形态与微基准 kernel 级 M=4 峰值
  一致。详见 `docs/performance/results/2026-11-30-rtx4090-w8a16-permuted-rollup.md`。
- 代价：全部 w8a16 权重 data_t 均为列内置换布局，任何未来直接消费 data_t 的
  新 kernel 必须知晓契约；K%128==0 且 gs%128!=0 时 fused 路径退回逐投影
  （生产不存在）。

## Risks

- 融合 kernel 每 warp 跨 operand 寻址（flat_col→part 映射）与向量化交互可能
  增加寄存器压力；参照 v4/v7 负结果教训，若实测变差则保留标量融合路径
  仅推广 M=1。
- M∉{1,2,4,8} 逐行 fallback 消费 permuted data_t 走 m1_permuted（bitwise
  等价已证），prefill 大 M 走非转置路径不受影响。
