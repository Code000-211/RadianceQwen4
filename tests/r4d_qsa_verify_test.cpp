#include "rad_test.h"
#include "../libr4d/r4d_qsa_verify.h"

TEST(qsa_verify_preserves_scratch_for_both_rank_shapes) {
    for (int heads : {1, 2}) {
        for (int rows = 1; rows <= 33; ++rows) {
            const int original = 256 / (rows * heads);
            for (int mode = 0; mode <= 3; ++mode) {
                for (int width : {512, 513, 600}) {
                    const auto p = r4d_qsa::plan(mode, original, heads, rows, width, 16);
                    const bool eligible = rows >= 2 && rows <= 32 && width == 513;
                    CHECK_EQ(p.row_first, eligible && (mode & 2));
                    CHECK(p.splits >= 1 && p.splits <= original);
                    if (!eligible || !(mode & 1)) CHECK_EQ(p.splits, original);
                    else {
                        CHECK(p.splits <= 64);
                        const int span = (129 + p.splits - 1) / p.splits;
                        CHECK((p.splits - 1) * span < 129);
                        CHECK(p.splits * span >= 129);
                    }
                }
            }
        }
    }
}

TEST(qsa_verify_pairs_only_equal_token_ranges) {
    for (int splits : {1, 4, 8, 16, 26, 32, 43, 64, 128}) {
        for (int ctx : {1, 4, 16, 17, 2047, 2048, 2049, 2050, 2051}) {
            const int span = (ctx + 16 * splits - 1) / (16 * splits);
            for (int sp = 0; sp * span * 16 < ctx; ++sp) {
                const int start = sp * span * 16;
                const int end = std::min(ctx, start + span * 16);
                for (int other = 0; other <= 2051; ++other) {
                    const int stride = 16 * ((other + 16 * splits - 1) / (16 * splits));
                    const bool equal = sp * stride == start &&
                                       std::min(other, (sp + 1) * stride) == end;
                    const bool pair = r4d_qsa::same_span(other, splits, span, start / 16, end);
                    CHECK(!pair || equal);
                    if (other == ctx) CHECK(pair);
                    if (pair) CHECK(r4d_qsa::same_span(ctx, splits, stride / 16, start / 16, end));
                }
            }
        }
    }
}

RAD_TEST_MAIN()
