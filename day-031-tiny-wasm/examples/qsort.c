/* Quicksort through a comparator function pointer, so every comparison is a
 * call_indirect, over an array allocated with memory.grow. */
#include "env.h"

typedef int (*cmp_fn)(const int *, const int *);

NOINLINE static int ascending(const int *a, const int *b) { return (*a > *b) - (*a < *b); }
NOINLINE static int descending(const int *a, const int *b) { return (*a < *b) - (*a > *b); }
NOINLINE static int by_last_digit(const int *a, const int *b) {
    int x = *a % 10, y = *b % 10;
    return x != y ? x - y : ascending(a, b);
}

static void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }

static void sort(int *v, int n, cmp_fn cmp) {
    while (n > 16) {
        int mid = n / 2;
        if (cmp(&v[mid], &v[0]) < 0) swap(&v[mid], &v[0]);
        if (cmp(&v[n - 1], &v[0]) < 0) swap(&v[n - 1], &v[0]);
        if (cmp(&v[n - 1], &v[mid]) < 0) swap(&v[n - 1], &v[mid]);
        int pivot = v[mid], i = 0, j = n - 1;
        while (i <= j) {
            while (cmp(&v[i], &pivot) < 0) i++;
            while (cmp(&pivot, &v[j]) < 0) j--;
            if (i <= j) { swap(&v[i], &v[j]); i++; j--; }
        }
        /* recurse into the smaller half, loop on the larger */
        if (j + 1 < n - i) { sort(v, j + 1, cmp); v += i; n -= i; }
        else { sort(v + i, n - i, cmp); n = j + 1; }
    }
    for (int i = 1; i < n; i++)
        for (int k = i; k > 0 && cmp(&v[k], &v[k - 1]) < 0; k--) swap(&v[k], &v[k - 1]);
}

static int *alloc_ints(int n) {
    int pages = (int)(((unsigned)n * 4 + 65535) / 65536);
    int old = __builtin_wasm_memory_grow(0, pages);
    if (old < 0) { print("out of memory\n"); exit_with(3); }
    return (int *)((unsigned long)old * 65536);
}

static unsigned rng = 12345;
static int next(void) { rng = rng * 1103515245u + 12345u; return (int)((rng >> 1) % 1000000); }

static int check(const int *v, int n, cmp_fn cmp) {
    for (int i = 1; i < n; i++) if (cmp(&v[i - 1], &v[i]) > 0) return 0;
    return 1;
}

EXPORT("sort_test") int sort_test(int n) {
    static const cmp_fn cmps[3] = {ascending, descending, by_last_digit};
    static const char *names[3] = {"ascending", "descending", "by last digit"};
    int *v = alloc_ints(n);
    int ok = 1;
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < n; i++) v[i] = next();
        sort(v, n, cmps[c]);
        int good = check(v, n, cmps[c]);
        ok &= good;
        print(names[c]);
        print(": first ");
        print_i32(v[0]);
        print(", last ");
        print_i32(v[n - 1]);
        print(good ? ", sorted\n" : ", NOT SORTED\n");
    }
    return ok;
}

EXPORT("_start") void start(void) {
    if (!sort_test(30000)) exit_with(1);
}
