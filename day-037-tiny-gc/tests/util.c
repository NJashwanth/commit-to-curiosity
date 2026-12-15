#include "util.h"

#include <string.h>

static int active;

void tg_teardown(void) {
    if (!active) return;
    rt_shutdown();
    gc_shutdown();
    rt_handler = NULL;
    active = 0;
}

void tg_setup_cfg(const GcConfig *cfg) {
    tg_teardown();
    gc_init(cfg);
    rt_init();
    active = 1;
}

void tg_setup(GcKind kind, size_t heap_bytes) {
    GcConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.kind = kind;
    cfg.heap_bytes = heap_bytes;
    cfg.poison = 1;
    tg_setup_cfg(&cfg);
}

Value tg_range_list(long n) {
    Value lst = V_NIL;
    GC_PUSH(&lst);
    for (long i = n - 1; i >= 0; i--) lst = cons(MAKE_FIX(i), lst);
    GC_POP(1);
    return lst;
}
