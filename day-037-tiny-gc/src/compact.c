/* Mark-compact with a mark bitmap.
 *
 * Marking sets one bit for every word of every live object. That bitmap is
 * all it takes to compute where an object will go: its new address is the
 * number of live words below it. Counting them from the start of the heap
 * each time would be slow, so a prefix sum per 64-word block is kept and
 * the rest is one popcount:
 *
 *   new(p) = lo + offset[block(p)] + popcount(bitmap[block(p)] below p)
 *
 * With forwarding addresses computable on demand there is nothing to store
 * in the objects. Three passes follow: mark, update every pointer in the
 * roots and in live objects, then slide each live object down in address
 * order. Unlike copying, it needs no second half; unlike mark-sweep, it
 * leaves no holes and allocation is a bump pointer.
 *
 * bitmap_compact is shared with gen, whose full collections run it over the
 * old generation and the nursery together. */
#include <stdlib.h>
#include <string.h>

#include "gc.h"

static uint64_t *c_lo, *c_hi;
static uint64_t *bitmap;
static uint64_t *offsets;
static Value *mstack;
static size_t msp, mcap;

static int marked(const uint64_t *p) {
    size_t w = (size_t)(p - c_lo);
    return (bitmap[w >> 6] >> (w & 63)) & 1;
}

static void set_range(size_t w, size_t n) {
    while (n) {
        size_t bit = w & 63;
        size_t take = 64 - bit < n ? 64 - bit : n;
        uint64_t mask = take == 64 ? ~0ull : ((1ull << take) - 1) << bit;
        bitmap[w >> 6] |= mask;
        w += take;
        n -= take;
    }
}

static void mark_push(Value v) {
    uint64_t *p = (uint64_t *)v;
    if (marked(p)) return;
    size_t words = OBJ_WORDS(p[0]);
    set_range((size_t)(p - c_lo), words);
    gc_stats.bytes_traced += words * 8;
    if (msp == mcap) mstack = realloc(mstack, (mcap *= 2) * sizeof *mstack);
    mstack[msp++] = v;
}

static void mark_slot(Value *slot) { mark_push(*slot); }

static uint64_t *forward(uint64_t *p) {
    size_t w = (size_t)(p - c_lo);
    uint64_t below = bitmap[w >> 6] & ((1ull << (w & 63)) - 1);
    return c_lo + offsets[w >> 6] + (size_t)__builtin_popcountll(below);
}

static void update_slot(Value *slot) { *slot = (Value)forward((uint64_t *)*slot); }

uint64_t *bitmap_compact(uint64_t *lo, uint64_t *hi, Space *segs, int nsegs) {
    c_lo = lo;
    c_hi = hi;
    size_t nblocks = ((size_t)(hi - lo) + 63) / 64;
    bitmap = calloc(nblocks, sizeof *bitmap);
    offsets = malloc(nblocks * sizeof *offsets);
    if (!mstack) {
        mcap = 4096;
        mstack = malloc(mcap * sizeof *mstack);
    }
    msp = 0;

    /* 1. Mark. */
    gc_each_root(mark_slot);
    while (msp) {
        Value v = mstack[--msp];
        uint64_t h = HDR(v);
        if (!has_pointers(HDR_TYPE(h))) continue;
        Value *f = FIELDS(v);
        for (size_t i = 0, n = HDR_SIZE(h); i < n; i++)
            if (IS_PTR(f[i])) mark_push(f[i]);
    }

    /* 2. Where everything goes: live words below each block. */
    uint64_t sum = 0;
    for (size_t b = 0; b < nblocks; b++) {
        offsets[b] = sum;
        sum += (uint64_t)__builtin_popcountll(bitmap[b]);
    }

    /* 3. Point everything at the new addresses. */
    gc_each_root(update_slot);
    for (int s = 0; s < nsegs; s++) {
        for (uint64_t *p = segs[s].lo; p < segs[s].top; p += OBJ_WORDS(p[0])) {
            if (!marked(p)) continue;
            p[0] &= ~F_REMEMBERED;
            if (!has_pointers(HDR_TYPE(p[0]))) continue;
            Value *f = (Value *)p + 1;
            for (size_t i = 0, n = HDR_SIZE(p[0]); i < n; i++)
                if (IS_PTR(f[i])) f[i] = (Value)forward((uint64_t *)f[i]);
        }
    }

    /* 4. Slide. Destinations are never above sources, so moving in address
     * order never overwrites an object that has yet to move. */
    for (int s = 0; s < nsegs; s++) {
        uint64_t *p = segs[s].lo;
        while (p < segs[s].top) {
            size_t w = OBJ_WORDS(p[0]);
            if (marked(p)) {
                uint64_t *dst = forward(p);
                if (dst != p) {
                    memmove(dst, p, w * 8);
                    gc_stats.bytes_copied += w * 8;
                }
            }
            p += w;
        }
    }
    uint64_t *new_top = lo + sum;
    for (int s = 0; s < nsegs; s++) {
        uint64_t *from = segs[s].lo > new_top ? segs[s].lo : new_top;
        if (segs[s].top > from) gc_poison(from, (size_t)(segs[s].top - from) * 8);
    }
    free(bitmap);
    free(offsets);
    bitmap = offsets = NULL;
    return new_top;
}

/* ---- the compact collector: one arena, bump allocation ---- */

static uint64_t *arena, *arena_end, *top;

static void compact_init(void) {
    size_t words = gc_cfg.heap_bytes / 8;
    arena = malloc(words * 8);
    arena_end = arena + words;
    top = arena;
}

void bitmap_compact_free(void) {
    free(mstack);
    mstack = NULL;
    mcap = 0;
}

static void compact_shutdown(void) {
    free(arena);
    arena = NULL;
    bitmap_compact_free();
}

static uint64_t *compact_alloc(size_t words) {
    if ((size_t)(arena_end - top) < words) return NULL;
    uint64_t *p = top;
    top += words;
    return p;
}

static void compact_collect(int full) {
    (void)full;
    double t0 = gc_now();
    gc_stats.collections++;
    gc_stats.major++;
    Space seg = {arena, top};
    top = bitmap_compact(arena, arena_end, &seg, 1);
    size_t live = (size_t)(top - arena) * 8;
    if (live > gc_stats.peak_live) gc_stats.peak_live = live;
    gc_note_pause(gc_now() - t0);
}

static int compact_spaces(Space *out) {
    out[0] = (Space){arena, top};
    return 1;
}

static size_t compact_used(void) { return (size_t)(top - arena) * 8; }
static size_t compact_capacity(void) { return (size_t)(arena_end - arena) * 8; }

const Collector compact_collector = {
    "compact", compact_init, compact_shutdown, compact_alloc, compact_collect, compact_spaces,
    compact_used, compact_capacity,
};
