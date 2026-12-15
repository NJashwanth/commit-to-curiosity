/* A generational collector.
 *
 * One region holds the old generation at the bottom and the nursery at the
 * top. New objects are bump-allocated in the nursery. When it fills, a minor
 * collection copies the nursery's survivors to the end of the old
 * generation with Cheney's algorithm and empties the nursery. Most objects
 * die young, so a minor collection touches little.
 *
 * Its roots are the real roots plus every old object that may point into
 * the nursery. The write barrier (gc_write) finds those: a store of a young
 * pointer into an old object puts the object in the remembered set once,
 * flagged in its header. Survivors are promoted at their first minor
 * collection, so after one there are no young objects and the set starts
 * over empty.
 *
 * When the old generation cannot take a full nursery of survivors, a major
 * collection runs the bitmap mark-compact over both generations at once and
 * slides everything to the bottom. If the live data then reaches into the
 * nursery's space, the nursery shrinks for a while instead of failing.
 * Objects too big for the nursery are allocated old and remembered. */
#include <stdlib.h>

#include "gc.h"

static uint64_t *region, *region_hi;
static uint64_t *nominal_lo;      /* where the nursery starts when it has room */
static uint64_t *old_top;         /* old generation: [region, old_top) */
static uint64_t *nur_lo, *nur_top;
static size_t pretenure_words;
static Value *remset;
static size_t nrem, caprem;

static void set_nursery(uint64_t *lo) {
    nur_lo = lo;
    nur_top = lo;
    gc_young_lo = lo;
    gc_young_hi = region_hi;
}

static void remember(Value obj) {
    HDR(obj) |= F_REMEMBERED;
    if (nrem == caprem) {
        caprem = caprem ? caprem * 2 : 1024;
        remset = realloc(remset, caprem * sizeof *remset);
    }
    remset[nrem++] = obj;
    gc_stats.barrier_remembered++;
}

static void gen_init(void) {
    size_t words = gc_cfg.heap_bytes / 8;
    region = malloc(words * 8);
    region_hi = region + words;
    nominal_lo = region_hi - gc_cfg.nursery_bytes / 8;
    old_top = region;
    set_nursery(nominal_lo);
    pretenure_words = gc_cfg.nursery_bytes / 8 / 4;
    nrem = 0;
    gc_remember_hook = remember;
}

static void gen_shutdown(void) {
    free(region);
    free(remset);
    region = NULL;
    remset = NULL;
    nrem = caprem = 0;
    gc_young_lo = gc_young_hi = NULL;
    bitmap_compact_free();
}

static uint64_t *gen_alloc(size_t words) {
    if (words >= pretenure_words) {
        if ((size_t)(nur_lo - old_top) < words) return NULL;
        uint64_t *p = old_top;
        old_top += words;
        return p;    /* gc_alloc remembers it once the header is in place */
    }
    if ((size_t)(region_hi - nur_top) < words) return NULL;
    uint64_t *p = nur_top;
    nur_top += words;
    return p;
}

static uint64_t *promote_top;

static void evacuate(Value *slot) {
    uint64_t *p = (uint64_t *)*slot;
    if (p < nur_lo || p >= nur_top) return;
    uint64_t h = p[0];
    if (HDR_TYPE(h) == T_FORWARD) {
        *slot = p[1];
        return;
    }
    size_t w = OBJ_WORDS(h);
    uint64_t *to = promote_top;
    for (size_t i = 0; i < w; i++) to[i] = p[i];
    p[0] = MAKE_HDR(T_FORWARD, HDR_SIZE(h));
    p[1] = (uint64_t)to;
    *slot = (Value)to;
    promote_top += w;
    gc_stats.bytes_promoted += w * 8;
    gc_stats.bytes_copied += w * 8;
}

static void scan_fields(uint64_t *p) {
    uint64_t h = p[0];
    if (!has_pointers(HDR_TYPE(h))) return;
    Value *f = (Value *)p + 1;
    for (size_t i = 0, n = HDR_SIZE(h); i < n; i++)
        if (IS_PTR(f[i])) evacuate(&f[i]);
}

static void minor(void) {
    gc_stats.minor++;
    promote_top = old_top;
    gc_each_root(evacuate);
    for (size_t i = 0; i < nrem; i++) {
        uint64_t *obj = (uint64_t *)remset[i];
        obj[0] &= ~F_REMEMBERED;
        scan_fields(obj);
    }
    nrem = 0;
    for (uint64_t *scan = old_top; scan < promote_top; scan += OBJ_WORDS(scan[0]))
        scan_fields(scan);
    old_top = promote_top;
    gc_poison(nur_lo, (size_t)(nur_top - nur_lo) * 8);
    nur_top = nur_lo;
}

static void major(void) {
    gc_stats.major++;
    Space segs[2] = {{region, old_top}, {nur_lo, nur_top}};
    nrem = 0;
    old_top = bitmap_compact(region, region_hi, segs, 2);
    set_nursery(old_top > nominal_lo ? old_top : nominal_lo);
    size_t live = (size_t)(old_top - region) * 8;
    if (live > gc_stats.peak_live) gc_stats.peak_live = live;
}

static void gen_collect(int full) {
    double t0 = gc_now();
    gc_stats.collections++;
    /* A minor collection must be able to promote the whole nursery. */
    if (full || nur_lo - old_top < nur_top - nur_lo) major();
    else minor();
    gc_note_pause(gc_now() - t0);
}

static int gen_spaces(Space *out) {
    out[0] = (Space){region, old_top};
    out[1] = (Space){nur_lo, nur_top};
    return 2;
}

static size_t gen_used(void) {
    return (size_t)((old_top - region) + (nur_top - nur_lo)) * 8;
}

static size_t gen_capacity(void) { return (size_t)(nominal_lo - region) * 8; }

const Collector gen_collector = {
    "gen", gen_init, gen_shutdown, gen_alloc, gen_collect, gen_spaces, gen_used, gen_capacity,
};
