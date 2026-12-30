# Agent Note: 混批中按输入布局切分每一行

Status: implemented

## Problem

tinyllm_step 在逐序列路径中先查序列，再推进 token 和块表偏移。首行
未分配时，后一行会读到首行的数据。批量预扫描的顺序相反，导致相同
输入是否出错取决于实际执行路径。

## Decision

让[批量预扫描](../feature/2026-11-11-batch-decode-forward-wiring.md)
和逐行执行共用一个无分配的输入游标。分片取决于调用方传入的长度和
块数。长度合法的行即使未分配或刚释放，仍占据自己的输入切片。保留
[ABI v3](../feature/2026-11-09-abi-v3-seq-status-graphs.md)
对非法 decode 长度不占 token 的约定。分页块表按声明的正块数独立推进。

将只依赖主机的测试放在 `tests/test_ffi_step_input.cpp`，避免无卡复查
还需 CUDA 头文件或从设备测试中提取片段。CMake 重新配置后仍通过
`tests/*.cpp` 收集到完整门禁。设备分派测试继续留在原文件。

独立测试也可以把 `libtiny_llm.a` 放在 `gtest_main` 之前链接。
`CMakeLists.txt` 从静态库排除三个程序入口。此前 `src/kernel_bench.cpp`
被一起打包，会抢先提供 `main`，导致这种链接顺序下运行基准程序。
仓内的 `tests/test_main.cpp` 自带入口，常规 CTest 不会暴露这个问题。

## Alternatives considered

- 在主循环内提前推进两个偏移，修改量最小。两套逻辑仍可能在下一次增加
  校验后再次分歧。
- 一次构造全部行的指针数组，便于按行随机访问。当前只做顺序遍历，
  每步都多分配一份与批量大小成比例的元数据没有收益。
- 调换测试的链接顺序可以选中 GoogleTest 入口，但无法消除静态库对其他
  消费者的影响。排除独立程序的源文件后仍能单独构建各个可执行目标。

## Consequences

首行失败时，随后有效行使用自己的 token 和块表。连续 KV 不读取块表。
错误码和函数签名保持不变。调用方须按 ABI 提供完整输入数组，混批测试
也给未分配和块数不足的行保留实际空间。

## Verification

主机测试 FfiStepInputTest 覆盖跳过行、非法长度及连续 KV。独立主机
检查以 ASan 和 UBSan 枚举 128000 种三行组合。CUDA 12.8 编译通过，
当前环境缺少 CUDA 设备，FfiPagedDispatchTest.UnallocatedSeqIdFailsOnlyItself
等设备测试跳过，不能据此判断实际模型输出。

2026-12-30 按 `ROADMAP.md` 的 S0 命令在临时目录使用 GoogleTest 1.17
独立构建，两项通过。再用 Clang 18 开启 ASan、UBSan 复跑，两项通过。
完整 CUDA 工程使用 CMake 中固定的 GoogleTest 版本。独立链接时还要检查
`nm -g --defined-only build/libtiny_llm.a` 不包含 `main`，并实际执行两个测试。
使用 GoogleTest 1.14 按 `libtiny_llm.a`、`libgtest_main.a`、`libgtest.a`
的顺序重新链接。修复前进入 `kernel_bench`，拒绝测试过滤器并返回 2。
修复后静态库不再导出 `main`，两项测试通过，四个程序各自只有一个入口。
