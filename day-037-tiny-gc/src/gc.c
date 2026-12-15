/* The collector-independent part of the heap: configuration, roots,
 * the allocation entry point, stress mode, statistics and the verifier. */
#include "gc.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

GcConfig gc_cfg;
GcStats gc_stats;
Value *gc_shadow[GC_SHADOW_MAX];
size_t gc_nshadow;
void (*gc_oom_handler)(const char *msg);

static const Collector *coll;
static unsigned stress_count;
static unsigned stress_collections;

static Value **roots;
static size_t nroots, cap_roots;
typedef struct { Value **array; size_t *count; } RootArray;
static RootArray *root_arrays;
static size_t nroot_arrays, cap_root_arrays;

static const char *const type_names[T_NTYPES] = {
    "free", "pair", "vector", "string", "symbol", "frame",
    "closure", "cont", "kont", "forward",
};

const char *type_name(int type) {
    return type >= 0 && type < T_NTYPES ? type_names[type] : "?";
}

static const char *const kind_names[GC_NKINDS] = {"marksweep", "copy", "compact", "gen"};
static const char *const bug_names[BUG_NBUGS] = {
    "none", "no-barrier", "skip-shadow", "no-forward", "keep-marks",
};

const char *gc_kind_name(GcKind k) { return k < GC_NKINDS ? kind_names[k] : "?"; }
const char *gc_bug_name(int bug) {
    return bug >= 0 && bug < BUG_NBUGS ? bug_names[bug] : "?";
}

int gc_kind_parse(const char *name, GcKind *out) {
    for (int k = 0; k < GC_NKINDS; k++)
        if (strcmp(name, kind_names[k]) == 0) { *out = (GcKind)k; return 1; }
    if (strcmp(name, "ms") == 0) { *out = GC_MARKSWEEP; return 1; }
    return 0;
}

void gc_init(const GcConfig *cfg) {
    gc_cfg = *cfg;
    if (gc_cfg.heap_bytes < 64 * 1024) gc_cfg.heap_bytes = 64 * 1024;
    gc_cfg.heap_bytes &= ~(size_t)4095;
    if (gc_cfg.kind == GC_GEN) {
        if (!gc_cfg.nursery_bytes) gc_cfg.nursery_bytes = gc_cfg.heap_bytes / 8;
        if (gc_cfg.nursery_bytes > gc_cfg.heap_bytes / 2)
            gc_cfg.nursery_bytes = gc_cfg.heap_bytes / 2;
        if (gc_cfg.nursery_bytes < 4096) gc_cfg.nursery_bytes = 4096;
        gc_cfg.nursery_bytes &= ~(size_t)63;
    }
    if (!gc_cfg.stress_full) gc_cfg.stress_full = 7;
    free(gc_stats.pauses);
    memset(&gc_stats, 0, sizeof gc_stats);
    stress_count = stress_collections = 0;
    gc_nshadow = 0;
    const Collector *const all[GC_NKINDS] = {
        &marksweep_collector, &copy_collector, &compact_collector, &gen_collector,
    };
    coll = all[gc_cfg.kind];
    gc_young_lo = gc_young_hi = NULL;
    coll->init();
}

void gc_shutdown(void) {
    if (coll) coll->shutdown();
    coll = NULL;
    gc_unroot_all();
    free(gc_stats.pauses);
    gc_stats.pauses = NULL;
    gc_stats.npauses = gc_stats.cap_pauses = 0;
}

void gc_root(Value *slot) {
    if (nroots == cap_roots) {
        cap_roots = cap_roots ? cap_roots * 2 : 32;
        roots = realloc(roots, cap_roots * sizeof *roots);
    }
    roots[nroots++] = slot;
}

void gc_root_array(Value **array, size_t *count) {
    if (nroot_arrays == cap_root_arrays) {
        cap_root_arrays = cap_root_arrays ? cap_root_arrays * 2 : 8;
        root_arrays = realloc(root_arrays, cap_root_arrays * sizeof *root_arrays);
    }
    root_arrays[nroot_arrays++] = (RootArray){array, count};
}

void gc_unroot_all(void) {
    free(roots);
    free(root_arrays);
    roots = NULL;
    root_arrays = NULL;
    nroots = cap_roots = nroot_arrays = cap_root_arrays = 0;
    gc_nshadow = 0;
}

void gc_each_root(SlotFn fn) {
    for (size_t i = 0; i < nroots; i++)
        if (IS_PTR(*roots[i])) fn(roots[i]);
    for (size_t a = 0; a < nroot_arrays; a++) {
        Value *arr = *root_arrays[a].array;
        size_t n = *root_arrays[a].count;
        for (size_t i = 0; i < n; i++)
            if (IS_PTR(arr[i])) fn(&arr[i]);
    }
    if (gc_cfg.bug == BUG_SKIP_SHADOW) return;
    for (size_t i = 0; i < gc_nshadow; i++)
        if (IS_PTR(*gc_shadow[i])) fn(gc_shadow[i]);
}

double gc_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void gc_note_pause(double s) {
    gc_stats.gc_seconds += s;
    if (s > gc_stats.max_pause) gc_stats.max_pause = s;
    if (gc_stats.npauses == gc_stats.cap_pauses) {
        gc_stats.cap_pauses = gc_stats.cap_pauses ? gc_stats.cap_pauses * 2 : 256;
        gc_stats.pauses = realloc(gc_stats.pauses, gc_stats.cap_pauses * sizeof(double));
    }
    gc_stats.pauses[gc_stats.npauses++] = s;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

double gc_pause_percentile(double p) {
    if (!gc_stats.npauses) return 0;
    double *tmp = malloc(gc_stats.npauses * sizeof *tmp);
    memcpy(tmp, gc_stats.pauses, gc_stats.npauses * sizeof *tmp);
    qsort(tmp, gc_stats.npauses, sizeof *tmp, cmp_double);
    size_t i = (size_t)(p / 100.0 * (double)(gc_stats.npauses - 1) + 0.5);
    double r = tmp[i];
    free(tmp);
    return r;
}

void gc_poison(void *p, size_t bytes) {
    if (!gc_cfg.poison) return;
    uint64_t *w = p;
    for (size_t i = 0; i < bytes / 8; i++) w[i] = 0xdeadbeefdeadbeefull;
}

_Noreturn void gc_out_of_memory(const char *what) {
    char msg[240];
    int n = snprintf(msg, sizeof msg, "heap exhausted (%s, %zu KiB heap, %s", what,
                     gc_cfg.heap_bytes / 1024, gc_kind_name(gc_cfg.kind));
    if (gc_cfg.kind == GC_MARKSWEEP) {
        extern size_t ms_largest_free;
        n += snprintf(msg + n, sizeof msg - (size_t)n,
                      ": %zu KiB free but the largest hole is %zu KiB",
                      (coll->capacity() - coll->used()) / 1024, ms_largest_free / 1024);
    }
    snprintf(msg + n, sizeof msg - (size_t)n, ")");
    if (gc_oom_handler) gc_oom_handler(msg);
    fprintf(stderr, "%s\n", msg);
    exit(3);
}

static void after_collection(void) {
    gc_stats.heap_used = coll->used();
    if (gc_cfg.verify) {
        char msg[256];
        gc_stats.verify_runs++;
        if (gc_verify(msg, sizeof msg, NULL)) {
            fprintf(stderr, "heap verification failed after collection %llu: %s\n",
                    (unsigned long long)gc_stats.collections, msg);
            abort();
        }
    }
}

void gc_collect(int full) {
    coll->collect(full);
    after_collection();
}

Value gc_alloc(int type, size_t n) {
    if (n == 0) n = 1;
    size_t words = 1 + n;
    if (gc_cfg.stress && ++stress_count >= gc_cfg.stress) {
        stress_count = 0;
        stress_collections++;
        gc_collect(stress_collections % gc_cfg.stress_full == 0);
    }
    uint64_t *p = coll->alloc(words);
    if (!p) {
        gc_collect(0);
        p = coll->alloc(words);
        if (!p) {
            gc_collect(1);
            p = coll->alloc(words);
            if (!p) gc_out_of_memory("allocation failed after a full collection");
        }
    }
    p[0] = MAKE_HDR(type, n);
    Value fill = type == T_STRING ? 0 : V_UNSPEC;
    for (size_t i = 1; i < words; i++) p[i] = fill;
    gc_stats.objects_allocated++;
    gc_stats.bytes_allocated += words * 8;
    /* Gen puts big objects straight into the old generation. Remember them
     * so that the caller can fill them without the barrier. */
    if (gc_young_hi && has_pointers(type) && !gc_is_young((Value)p)) gc_remember_hook((Value)p);
    return (Value)p;
}

uint64_t *gc_young_lo, *gc_young_hi;

int gc_is_young(Value v) {
    return IS_PTR(v) && (uint64_t *)v >= gc_young_lo && (uint64_t *)v < gc_young_hi;
}

void (*gc_remember_hook)(Value obj);

/* The write barrier. Only gen has a nursery; for the others the young
 * range is empty and the store is all there is. */
void gc_write(Value obj, size_t i, Value v) {
    FIELD(obj, i) = v;
    if (!gc_young_hi) return;
    gc_stats.barrier_calls++;
    if (gc_is_young(v) && !gc_is_young(obj) && !(HDR(obj) & F_REMEMBERED) &&
        gc_cfg.bug != BUG_NO_BARRIER)
        gc_remember_hook(obj);
}

size_t gc_heap_used(void) { return coll->used(); }
size_t gc_capacity(void) { return coll->capacity(); }

void gc_print_stats(FILE *out) {
    const GcStats *s = &gc_stats;
    fprintf(out, "collector      %s, heap %zu KiB", gc_kind_name(gc_cfg.kind),
            gc_cfg.heap_bytes / 1024);
    if (gc_cfg.kind == GC_GEN) fprintf(out, ", nursery %zu KiB", gc_cfg.nursery_bytes / 1024);
    fprintf(out, "\n");
    fprintf(out, "allocated      %llu objects, %.1f MiB\n",
            (unsigned long long)s->objects_allocated, (double)s->bytes_allocated / 1048576.0);
    fprintf(out, "collections    %llu", (unsigned long long)s->collections);
    if (gc_cfg.kind == GC_GEN)
        fprintf(out, " (%llu minor, %llu major)", (unsigned long long)s->minor,
                (unsigned long long)s->major);
    fprintf(out, "\n");
    fprintf(out, "gc time        %.3f s, max pause %.3f ms, p50 %.3f ms, p99 %.3f ms\n",
            s->gc_seconds, s->max_pause * 1e3, gc_pause_percentile(50) * 1e3,
            gc_pause_percentile(99) * 1e3);
    if (s->bytes_copied)
        fprintf(out, "copied         %.1f MiB\n", (double)s->bytes_copied / 1048576.0);
    if (s->bytes_traced)
        fprintf(out, "traced         %.1f MiB\n", (double)s->bytes_traced / 1048576.0);
    if (gc_cfg.kind == GC_GEN)
        fprintf(out, "promoted       %.1f MiB, barrier %llu calls, %llu remembered\n",
                (double)s->bytes_promoted / 1048576.0, (unsigned long long)s->barrier_calls,
                (unsigned long long)s->barrier_remembered);
    if (gc_cfg.kind == GC_GEN && s->major == 0)
        fprintf(out, "peak live      not measured (live data is only counted in a major collection)\n");
    else
        fprintf(out, "peak live      %.1f KiB\n", (double)s->peak_live / 1024.0);
}

/* ---- verifier ---- */

typedef struct {
    Space spaces[4];
    int nspaces;
    uint8_t *starts[4];   /* one bit per word: an object header starts here */
    uint8_t *seen[4];
} VerifyMap;

static int space_index(const VerifyMap *m, const uint64_t *p) {
    for (int i = 0; i < m->nspaces; i++)
        if (p >= m->spaces[i].lo && p < m->spaces[i].top) return i;
    return -1;
}

#define BIT_GET(map, i) (((map)[(i) >> 3] >> ((i) & 7)) & 1)
#define BIT_SET(map, i) ((map)[(i) >> 3] |= (uint8_t)(1u << ((i) & 7)))

static Value **verify_slots;
static size_t verify_nslots;
static size_t verify_cap;

static void collect_slot(Value *slot) {
    if (verify_nslots == verify_cap) {
        verify_cap = verify_cap ? verify_cap * 2 : 256;
        verify_slots = realloc(verify_slots, verify_cap * sizeof *verify_slots);
    }
    verify_slots[verify_nslots++] = slot;
}

int gc_verify(char *msg, size_t msglen, Census *census) {
    VerifyMap m;
    int errors = 0;
    msg[0] = 0;
#define FAIL(...)                                                   \
    do {                                                            \
        if (!errors++) snprintf(msg, msglen, __VA_ARGS__);          \
    } while (0)
    m.nspaces = coll->spaces(m.spaces);
    for (int s = 0; s < m.nspaces; s++) {
        size_t words = (size_t)(m.spaces[s].top - m.spaces[s].lo);
        m.starts[s] = calloc(words / 8 + 1, 1);
        m.seen[s] = calloc(words / 8 + 1, 1);
        uint64_t *p = m.spaces[s].lo;
        while (p < m.spaces[s].top) {
            uint64_t h = p[0];
            int t = HDR_TYPE(h);
            if (t >= T_NTYPES || t == T_FORWARD) {
                FAIL("bad header %#llx at %p", (unsigned long long)h, (void *)p);
                break;
            }
            if (p + OBJ_WORDS(h) > m.spaces[s].top) {
                FAIL("object at %p runs past its space", (void *)p);
                break;
            }
            if (gc_cfg.kind == GC_MARKSWEEP && (h & F_MARK))
                FAIL("%s at %p still has its mark bit set", type_name(t), (void *)p);
            BIT_SET(m.starts[s], (size_t)(p - m.spaces[s].lo));
            p += OBJ_WORDS(h);
        }
    }
    if (census) memset(census, 0, sizeof *census);

    size_t cap = 1024, sp = 0;
    Value *stack = malloc(cap * sizeof *stack);
    verify_nslots = 0;
    gc_each_root(collect_slot);
    for (size_t i = 0; i < verify_nslots; i++) {
        if (sp == cap) stack = realloc(stack, (cap *= 2) * sizeof *stack);
        stack[sp++] = *verify_slots[i];
    }
    while (sp) {
        Value v = stack[--sp];
        uint64_t *p = (uint64_t *)v;
        int s = space_index(&m, p);
        if (s < 0) {
            FAIL("pointer %p is outside every space", (void *)p);
            continue;
        }
        size_t w = (size_t)(p - m.spaces[s].lo);
        if (!BIT_GET(m.starts[s], w)) {
            FAIL("pointer %p is not the start of an object", (void *)p);
            continue;
        }
        if (BIT_GET(m.seen[s], w)) continue;
        BIT_SET(m.seen[s], w);
        uint64_t h = p[0];
        int t = HDR_TYPE(h);
        if (t == T_FREE) {
            FAIL("pointer %p leads to a free chunk", (void *)p);
            continue;
        }
        if (census) {
            census->objects[t]++;
            census->bytes[t] += OBJ_WORDS(h) * 8;
            census->total_objects++;
            census->total_bytes += OBJ_WORDS(h) * 8;
        }
        if (!has_pointers(t)) continue;
        int old_parent = gc_cfg.kind == GC_GEN && !gc_is_young(v);
        for (size_t i = 0; i < HDR_SIZE(h); i++) {
            Value c = FIELD(v, i);
            if (!IS_PTR(c)) continue;
            if (old_parent && gc_is_young(c) && !(h & F_REMEMBERED))
                FAIL("old %s at %p points to young %p but is not remembered",
                     type_name(t), (void *)p, (void *)c);
            if (sp == cap) stack = realloc(stack, (cap *= 2) * sizeof *stack);
            stack[sp++] = c;
        }
    }
    free(stack);
    for (int s = 0; s < m.nspaces; s++) {
        free(m.starts[s]);
        free(m.seen[s]);
    }
    return errors;
#undef FAIL
}

void gc_census(Census *c) {
    char msg[256];
    gc_verify(msg, sizeof msg, c);
}
