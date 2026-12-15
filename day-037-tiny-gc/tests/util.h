/* Shared test setup: a fresh heap and symbol table per test. */
#ifndef TGC_TEST_UTIL_H
#define TGC_TEST_UTIL_H

#include "../src/gc.h"
#include "../src/rt.h"

/* Every collector the tests run against. */
static const GcKind ALL_KINDS[] = {GC_MARKSWEEP, GC_COPY, GC_COMPACT, GC_GEN};
#define NKINDS ((int)(sizeof ALL_KINDS / sizeof ALL_KINDS[0]))

void tg_setup(GcKind kind, size_t heap_bytes);
void tg_setup_cfg(const GcConfig *cfg);
void tg_teardown(void);

/* A list (0 1 2 ... n-1) built from the tail. */
Value tg_range_list(long n);

#endif
