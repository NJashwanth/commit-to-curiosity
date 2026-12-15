/* Mark-sweep: a non-moving collector over one arena.
 *
 * Free memory is kept as FREE chunks with ordinary headers, so the arena is
 * always parseable from start to end. Chunks of 2 to 32 words sit on exact
 * size lists; bigger ones sit on one list searched first fit. A one-word
 * chunk has no room for a link and waits for the next sweep to coalesce it.
 *
 * Marking uses the header's mark bit and an explicit stack, never C
 * recursion, so a million-element list costs no C stack. Sweeping walks the
 * arena once, merges runs of dead and free chunks, and rebuilds the lists.
 */
#include <stdlib.h>
#include <string.h>

#include "gc.h"

#define NCLASS 33   /* exact lists for chunks of 2..32 words */

static uint64_t *arena, *arena_end;
static uint64_t *lists[NCLASS];   /* index = chunk words */
static uint64_t *large;           /* chunks of more than 32 words */
static size_t free_words;
size_t ms_largest_free;   /* bytes in the biggest hole after the last sweep */

static Value *mstack;
static size_t msp, mcap;

#define NEXT(c) (*(uint64_t **)&(c)[1])

static void push_free(uint64_t *c, size_t words) {
    c[0] = MAKE_HDR(T_FREE, words - 1);
    if (words < 2) return;              /* a fragment: no room for a link */
    if (words < NCLASS) {
        NEXT(c) = lists[words];
        lists[words] = c;
    } else {
        NEXT(c) = large;
        large = c;
    }
}

static void ms_init(void) {
    size_t words = gc_cfg.heap_bytes / 8;
    arena = malloc(words * 8);
    arena_end = arena + words;
    memset(lists, 0, sizeof lists);
    large = NULL;
    push_free(arena, words);
    free_words = words;
    msp = 0;
    mcap = 4096;
    mstack = malloc(mcap * sizeof *mstack);
}

static void ms_shutdown(void) {
    free(arena);
    free(mstack);
    arena = arena_end = NULL;
    mstack = NULL;
}

/* Carve `words` from the end of free chunk c, which has `have` words, and
 * return the carved part. The rest stays a free chunk. */
static uint64_t *carve(uint64_t *c, size_t have, size_t words) {
    size_t rest = have - words;
    uint64_t *p = c + rest;
    if (rest) push_free(c, rest);
    return p;
}

static uint64_t *ms_alloc(size_t words) {
    uint64_t *c;
    if (words < NCLASS && (c = lists[words])) {
        lists[words] = NEXT(c);
        free_words -= words;
        return c;
    }
    /* First fit in the large list. A chunk whose remainder would still be
     * large keeps its place in the list and is simply shortened. */
    uint64_t **link = &large;
    while ((c = *link)) {
        size_t have = OBJ_WORDS(c[0]);
        if (have >= words) {
            size_t rest = have - words;
            free_words -= words;
            if (rest >= NCLASS) {
                c[0] = MAKE_HDR(T_FREE, rest - 1);
                return c + rest;
            }
            *link = NEXT(c);
            return carve(c, have, words);
        }
        link = (uint64_t **)&c[1];
    }
    /* Split a bigger exact-size chunk. */
    for (size_t k = words + 1; k < NCLASS; k++) {
        if ((c = lists[k])) {
            lists[k] = NEXT(c);
            free_words -= words;
            return carve(c, k, words);
        }
    }
    return NULL;
}

static void mark_push(Value v) {
    uint64_t *p = (uint64_t *)v;
    if (p[0] & F_MARK) return;
    p[0] |= F_MARK;
    if (msp == mcap) mstack = realloc(mstack, (mcap *= 2) * sizeof *mstack);
    mstack[msp++] = v;
}

static void mark_slot(Value *slot) { mark_push(*slot); }

static void ms_collect(int full) {
    (void)full;
    double t0 = gc_now();
    gc_stats.collections++;
    gc_stats.major++;
    gc_each_root(mark_slot);
    while (msp) {
        Value v = mstack[--msp];
        uint64_t h = HDR(v);
        gc_stats.bytes_traced += OBJ_WORDS(h) * 8;
        if (!has_pointers(HDR_TYPE(h))) continue;
        Value *f = FIELDS(v);
        for (size_t i = 0, n = HDR_SIZE(h); i < n; i++)
            if (IS_PTR(f[i])) mark_push(f[i]);
    }
    /* Sweep, merging each run of dead and free chunks into one. */
    memset(lists, 0, sizeof lists);
    large = NULL;
    free_words = 0;
    uint64_t *run = NULL;
    for (uint64_t *p = arena; p < arena_end;) {
        uint64_t h = p[0];
        size_t w = OBJ_WORDS(h);
        if (h & F_MARK) {
            if (run) {
                gc_poison(run + 1, (size_t)(p - run - 1) * 8);
                push_free(run, (size_t)(p - run));
                free_words += (size_t)(p - run);
                run = NULL;
            }
            if (gc_cfg.bug != BUG_KEEP_MARKS) p[0] = h & ~F_MARK;
        } else if (!run) {
            run = p;
        }
        p += w;
    }
    if (run) {
        gc_poison(run + 1, (size_t)(arena_end - run - 1) * 8);
        push_free(run, (size_t)(arena_end - run));
        free_words += (size_t)(arena_end - run);
    }
    size_t biggest = 0;
    for (uint64_t *c = large; c; c = NEXT(c))
        if (OBJ_WORDS(c[0]) > biggest) biggest = OBJ_WORDS(c[0]);
    for (size_t k = NCLASS - 1; k >= 2 && !biggest; k--)
        if (lists[k]) biggest = k;
    ms_largest_free = biggest * 8;
    size_t used = (size_t)(arena_end - arena - free_words) * 8;
    if (used > gc_stats.peak_live) gc_stats.peak_live = used;
    gc_note_pause(gc_now() - t0);
}

static int ms_spaces(Space *out) {
    out[0] = (Space){arena, arena_end};
    return 1;
}

static size_t ms_used(void) { return (size_t)(arena_end - arena - free_words) * 8; }
static size_t ms_capacity(void) { return (size_t)(arena_end - arena) * 8; }

const Collector marksweep_collector = {
    "marksweep", ms_init, ms_shutdown, ms_alloc, ms_collect, ms_spaces, ms_used, ms_capacity,
};
