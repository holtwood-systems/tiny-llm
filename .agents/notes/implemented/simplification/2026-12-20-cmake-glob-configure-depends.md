# Agent Note: CMake 源文件登记去重——CONFIGURE_DEPENDS 替代显式 APPEND

Status: implemented

## Problem

`CMakeLists.txt` 主库源文件存在双重登记：`file(GLOB_RECURSE SOURCES "src/*.cpp"
"kernels/*.cu")` 已覆盖的 4 个文件（`src/execution_common.cpp`、
`kernels/transpose_weights.cu`、`kernels/paged_kv.cu`、`kernels/sampling.cu`）
又被 `list(APPEND)` 显式追加。注释说明动机是"GLOB 在增量构建时不会发现新
文件"，但手动追加**已存在**的文件解决不了这个问题——真正的新文件依然不会被
追加；这是对正确机制（`CONFIGURE_DEPENDS`）的防御性死代码，且让 SOURCE 列表
出现重复条目。

## Decision

`file(GLOB_RECURSE)` 加 `CONFIGURE_DEPENDS`（构建时重新 glob，新增源文件
无需手动重跑 cmake），删除 4 行冗余 `list(APPEND)`。源文件集合不变——被删的
文件本就被 GLOB 模式覆盖。

## Alternatives considered

- **保留显式追加不动**——零风险但保留误导性注释与重复条目，后来者会以为
  新增文件需要手动登记两处，否决。
- **改为完全显式列表弃用 GLOB**——最明确但每次新增 kernel/源文件都要编辑
  CMakeLists，与本仓高频 kernel 迭代的实际工作流不符，否决。

## Consequences

- **收益**：单一登记点；新增源文件在增量构建中自动纳入（`CONFIGURE_DEPENDS`
  的语义正是原注释想要的行为）；消除"到底要不要手动 append"的认知负担。
- **代价与已知上限**：`CONFIGURE_DEPENDS` 在每次构建时多一次目录扫描（对本仓
  规模的耗时可忽略）；它是 CMake 约定俗成的"有代价但实用"机制，若未来构建
  系统迁移（如换用显式源文件清单生成器），本决定自然失效。

## Verification

源文件集合逐项比对不变（4 个被删 APPEND 的文件均匹配 GLOB 模式）；
本地无 CUDA 工具链未做编译验证——改动仅限列表构造逻辑，不涉及编译选项，
下次 GPU 环境构建（CI 或远端）即为实际验证。
