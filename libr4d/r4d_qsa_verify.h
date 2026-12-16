#pragma once

// Launch policy for the 513-page Qwen4 selection (512 full + optional tail).
// The caller specializes on h256, GQA8, page size 4, i8 and a gated merge.
namespace r4d_qsa {
struct Plan {
    int splits;
    bool row_first;
};

inline Plan plan(int mode, int original, int kv_heads, int rows, int width, int tile) {
    if (mode < 1 || mode > 3 || (kv_heads != 1 && kv_heads != 2) ||
        rows < 2 || rows > 32 || width != 513 || original <= 1)
        return {original, false};

    int splits = original;
    if (mode & 1) {
        // Limit the merge to 64 partials. Collapse trailing idle groups after
        // rounding up tiles/segment, without exceeding the reserved scratch.
        const int tiles = (512 * 4 + 3 + tile - 1) / tile;
        const int limit = original < 64 ? original : 64;
        const int span = (tiles + limit - 1) / limit;
        splits = (tiles + span - 1) / span;
    }
    return {splits, (mode & 2) != 0};
}
// Both sides must make the same decision. Compare the effective span,
// including the last partial tile, before examining any page IDs.
#ifdef __HIP__
__host__ __device__
#endif
inline bool same_span(int other, int splits, int span, int first, int end) {
    if (other <= 0) return false;
    const int tiles = (other + 15) / 16;
    const int limit = (first + span) * 16;
    return (tiles + splits - 1) / splits == span && (other < limit ? other : limit) == end;
}
} // namespace r4d_qsa
