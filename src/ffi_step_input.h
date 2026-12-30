#pragma once

namespace tiny_llm::detail {

struct StepInputCursor {
    const int *tokens;
    const int *blocks;
    const int *block_counts;

    struct Row {
        const int *tokens;
        const int *blocks;
        int        block_count;
    };

    // 输入布局由调用方声明。先切分，再检查序列是否存在，避免失败行影响下一行。
    Row take(int index, int len, bool prefill) {
        const int count = blocks && block_counts ? block_counts[index] : 0;
        Row       row{nullptr, blocks, count};
        if (count > 0) blocks += count;
        // ABI v3 的非法长度行不占 token，块表仍按 num_blocks 独立切分。
        if (len > 0 && (prefill || len == 1)) {
            row.tokens = tokens;
            tokens += len;
        }
        return row;
    }
};

} // namespace tiny_llm::detail
