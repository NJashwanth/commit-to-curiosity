/* A program that fails on purpose, to show traps and backtraces. */
#include "env.h"

NOINLINE static int checksum(const int *table, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) s = s * 31 + table[i];
    return s;
}

NOINLINE static int scaled(const int *table, int n, int divisor) { return checksum(table, n) / divisor; }

NOINLINE static int load_table(int which) {
    /* an address past the end of memory */
    const int *table = (const int *)(unsigned long)(0x7ff00000u + (unsigned)which);
    return checksum(table, 4);
}

EXPORT("divide") int divide(int divisor) { static int t[4] = {1, 2, 3, 4}; return scaled(t, 4, divisor); }
EXPORT("out_of_bounds") int out_of_bounds(int which) { return load_table(which); }

EXPORT("_start") void start(void) {
    print("about to read past the end of memory\n");
    print_i32(out_of_bounds(0));
}
