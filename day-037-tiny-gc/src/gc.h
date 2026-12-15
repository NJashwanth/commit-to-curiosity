/* The heap: one allocation interface, four collectors behind it.
 *
 *   marksweep  non-moving, segregated free lists, mark bit in the header
 *   copy       Cheney's semispace copying collector, bump allocation
 *   compact    mark-compact with a mark bitmap and per-block offsets
 *   gen        a bump nursery copied into an old generation, a remembered
 *              set kept by a write barrier, and full collections that
 *              compact the whole heap
 *
 * Roots are precise. The mutator registers every place that can hold a
 * heap pointer across an allocation: single slots, growable arrays, and a
 * shadow stack for C locals (GC_PUSH / GC_POP). A moving collector updates
 * those slots in place.
 */
#ifndef TGC_GC_H
#define TGC_GC_H

#include <stdio.h>

#include "value.h"

typedef enum { GC_MARKSWEEP, GC_COPY, GC_COMPACT, GC_GEN, GC_NKINDS } GcKind;

/* Planted bugs, for showing that the checks catch them. */
enum {
    BUG_NONE = 0,
    BUG_NO_BARRIER,    /* gen: the write barrier never remembers anything */
    BUG_SKIP_SHADOW,   /* the shadow stack is not scanned as roots */
    BUG_NO_FORWARD,    /* copy: an already copied object is copied again */
    BUG_KEEP_MARKS,    /* marksweep: sweep leaves mark bits set */
    BUG_NBUGS
};

typedef struct {
    GcKind kind;
    size_t heap_bytes;      /* total budget for the collector's spaces */
    size_t nursery_bytes;   /* gen only; 0 means heap_bytes / 8 */
    unsigned stress;        /* collect every n-th allocation (0 = off) */
    unsigned stress_full;   /* gen stress: every n-th forced collection is full */
    int verify;             /* run the heap verifier after every collection */
    int poison;             /* fill freed and evacuated memory with a pattern */
    int bug;
} GcConfig;

typedef struct {
    uint64_t collections, minor, major;
    uint64_t objects_allocated, bytes_allocated;
    uint64_t bytes_copied;      /* moved by a copying collection */
    uint64_t bytes_traced;      /* marked by a marking collection */
    uint64_t bytes_promoted;    /* gen: nursery survivors */
    uint64_t barrier_calls, barrier_remembered;
    uint64_t verify_runs;
    double gc_seconds, max_pause;
    size_t peak_live;           /* largest live size seen after a full collection */
    size_t heap_used;           /* bytes in use right now */
    double *pauses;             /* every pause, in seconds */
    size_t npauses, cap_pauses;
} GcStats;

typedef struct {
    uint64_t objects[T_NTYPES];
    uint64_t bytes[T_NTYPES];
    uint64_t total_objects, total_bytes;
} Census;

extern GcConfig gc_cfg;
extern GcStats gc_stats;

void gc_init(const GcConfig *cfg);
void gc_shutdown(void);
const char *gc_kind_name(GcKind k);
int gc_kind_parse(const char *name, GcKind *out);
const char *gc_bug_name(int bug);

/* Allocate an object with n payload words (n >= 1). Pointer fields start
 * as unspecified, a string's payload starts zeroed. May collect. */
Value gc_alloc(int type, size_t n);

/* Store into a field of an object that may be older than the value. */
void gc_write(Value obj, size_t i, Value v);

/* Force a collection; full = 1 asks gen for a major collection. */
void gc_collect(int full);

/* Roots. */
void gc_root(Value *slot);
void gc_root_array(Value **array, size_t *count);
void gc_unroot_all(void);

#define GC_SHADOW_MAX 4096
extern Value *gc_shadow[GC_SHADOW_MAX];
extern size_t gc_nshadow;
#define GC_PUSH(p) (gc_shadow[gc_nshadow++] = (p))
#define GC_POP(n)  (gc_nshadow -= (n))

/* Error hook: the interpreter longjmps out on heap exhaustion. */
extern void (*gc_oom_handler)(const char *msg);

/* Verification. Returns the number of problems found and writes the first
 * one to msg. A census of reachable objects goes to census if non-null. */
int gc_verify(char *msg, size_t msglen, Census *census);
void gc_census(Census *c);
int gc_is_young(Value v);
size_t gc_heap_used(void);
size_t gc_capacity(void);   /* bytes that can hold live data after a full GC */
void gc_print_stats(FILE *out);
double gc_pause_percentile(double p);

/* ---- internal, shared by the collectors ---- */
typedef void (*SlotFn)(Value *slot);
void gc_each_root(SlotFn fn);
void gc_note_pause(double seconds);
double gc_now(void);
void gc_poison(void *p, size_t bytes);
_Noreturn void gc_out_of_memory(const char *what);

typedef struct { uint64_t *lo, *top; } Space;
typedef struct {
    const char *name;
    void (*init)(void);
    void (*shutdown)(void);
    uint64_t *(*alloc)(size_t words);       /* 0 when there is no room */
    void (*collect)(int full);
    int (*spaces)(Space *out);              /* parseable spaces, returns count */
    size_t (*used)(void);
    size_t (*capacity)(void);
} Collector;

extern const Collector marksweep_collector, copy_collector, compact_collector,
    gen_collector;

/* Bitmap mark-compact over an address range made of parseable segments;
 * used by compact and by gen's full collections. Returns the new top. */
uint64_t *bitmap_compact(uint64_t *lo, uint64_t *hi, Space *segs, int nsegs);
void bitmap_compact_free(void);

/* Set by gen to the nursery's bounds; empty for the other collectors. */
extern uint64_t *gc_young_lo, *gc_young_hi;
extern void (*gc_remember_hook)(Value obj);

#endif
