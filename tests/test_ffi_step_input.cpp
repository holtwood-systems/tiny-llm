#include "../src/ffi_step_input.h"

#include <gtest/gtest.h>

TEST(FfiStepInputTest, SkippedRowsKeepTokenAndBlockSlicesAligned) {
    const int                         tokens[] = {67, 42, 19, 23};
    const int                         blocks[] = {-1, 7, 4, 6, 3};
    const int                         counts[] = {1, 1, 2, 1};
    tiny_llm::detail::StepInputCursor inputs{tokens, blocks, counts};
    auto                              scan = inputs;
    for (auto *cursor : {&scan, &inputs}) {
        cursor->take(0, 1, false); // 切分后发现序列未分配
        const auto second = cursor->take(1, 1, false);
        EXPECT_EQ(second.tokens[0], 42);
        EXPECT_EQ(second.blocks[0], 7);
        EXPECT_EQ(cursor->take(2, 2, false).tokens, nullptr); // 非法 decode 长度
        const auto last = cursor->take(3, 2, true);
        EXPECT_EQ(last.tokens, tokens + 2);
        EXPECT_EQ(last.blocks, blocks + 4);
        EXPECT_EQ(last.block_count, 1);
    }
}

TEST(FfiStepInputTest, ContiguousKvDoesNotNeedBlockTables) {
    const int                         tokens[] = {67, 19, 42};
    tiny_llm::detail::StepInputCursor inputs{tokens, nullptr, nullptr};
    EXPECT_EQ(inputs.take(0, 0, true).tokens, nullptr);
    inputs.take(1, 2, true);
    const auto row = inputs.take(2, 1, false);
    EXPECT_EQ(row.tokens[0], 42);
    EXPECT_EQ(row.blocks, nullptr);
    EXPECT_EQ(row.block_count, 0);
}
