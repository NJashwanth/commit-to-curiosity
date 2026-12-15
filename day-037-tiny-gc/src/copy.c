/* Cheney's semispace copying collector.
 *
 * The heap is split into two halves. Allocation bumps a pointer through the
 * current half. A collection copies every object reachable from the roots
 * into the other half, breadth first, using the to-space itself as the
 * queue: `scan` chases `free` until there is nothing left to copy. A copied
 * object leaves a forwarding header behind so that every other reference to
 * it finds the one copy. The cost is proportional to what survives, not to
 * the size of the heap, and the survivors end up compacted for free. */
#include <stdlib.h>
#include <string.h>

#include "gc.h"

static uint64_t *space[2];
static int cur;
static size_t half_words;
static uint64_t *top, *limit;
static uint64_t *to_free, *to_limit;

static void copy_init(void) {
    half_words = gc_cfg.heap_bytes / 16;
    space[0] = malloc(half_words * 8);
    space[1] = malloc(half_words * 8);
    cur = 0;
    top = space[0];
    limit = space[0] + half_words;
}

static void copy_shutdown(void) {
    free(space[0]);
    free(space[1]);
    space[0] = space[1] = NULL;
}

static uint64_t *copy_alloc(size_t words) {
    if ((size_t)(limit - top) < words) return NULL;
    uint64_t *p = top;
    top += words;
    return p;
}

static int in_from(const uint64_t *p) {
    return p >= space[cur] && p < space[cur] + half_words;
}

static void evacuate(Value *slot) {
    uint64_t *p = (uint64_t *)*slot;
    if (!in_from(p)) return;
    uint64_t h = p[0];
    if (HDR_TYPE(h) == T_FORWARD) {
        *slot = p[1];
        return;
    }
    size_t w = OBJ_WORDS(h);
    if ((size_t)(to_limit - to_free) < w) gc_out_of_memory("to-space overflow while copying");
    memcpy(to_free, p, w * 8);
    if (gc_cfg.bug != BUG_NO_FORWARD) {
        p[0] = MAKE_HDR(T_FORWARD, HDR_SIZE(h));
        p[1] = (uint64_t)to_free;
    }
    *slot = (Value)to_free;
    to_free += w;
    gc_stats.bytes_copied += w * 8;
}

static void copy_collect(int full) {
    (void)full;
    double t0 = gc_now();
    gc_stats.collections++;
    gc_stats.major++;
    uint64_t *to = space[1 - cur];
    to_free = to;
    to_limit = to + half_words;
    gc_each_root(evacuate);
    for (uint64_t *scan = to; scan < to_free;) {
        uint64_t h = scan[0];
        if (has_pointers(HDR_TYPE(h))) {
            Value *f = (Value *)scan + 1;
            for (size_t i = 0, n = HDR_SIZE(h); i < n; i++)
                if (IS_PTR(f[i])) evacuate(&f[i]);
        }
        scan += OBJ_WORDS(h);
    }
    gc_poison(space[cur], half_words * 8);
    cur = 1 - cur;
    top = to_free;
    limit = space[cur] + half_words;
    size_t live = (size_t)(top - space[cur]) * 8;
    if (live > gc_stats.peak_live) gc_stats.peak_live = live;
    gc_note_pause(gc_now() - t0);
}

static int copy_spaces(Space *out) {
    out[0] = (Space){space[cur], top};
    return 1;
}

static size_t copy_used(void) { return (size_t)(top - space[cur]) * 8; }
static size_t copy_capacity(void) { return half_words * 8; }

const Collector copy_collector = {
    "copy", copy_init, copy_shutdown, copy_alloc, copy_collect, copy_spaces, copy_used,
    copy_capacity,
};
