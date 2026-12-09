#include <stdlib.h>

#include "test.h"

typedef struct { const char *name; TestFn fn; } Test;
static Test tests[1024];
static int ntests;
static int failures_in_test;
static int failed_tests;
long tw_checks;

void tw_register(const char *name, TestFn fn) {
    if (ntests < (int)(sizeof tests / sizeof tests[0])) tests[ntests++] = (Test){name, fn};
}

void tw_fail(const char *file, int line, const char *msg) {
    fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg);
    failures_in_test++;
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const Test *)a)->name, ((const Test *)b)->name);
}

int main(int argc, char **argv) {
    const char *filter = argc > 1 ? argv[1] : NULL;
    int ran = 0;
    qsort(tests, (size_t)ntests, sizeof tests[0], by_name);
    for (int i = 0; i < ntests; i++) {
        if (filter && !strstr(tests[i].name, filter)) continue;
        failures_in_test = 0;
        tests[i].fn();
        ran++;
        if (failures_in_test) {
            failed_tests++;
            fprintf(stderr, "FAILED %s\n", tests[i].name);
        }
    }
    printf("%d tests, %ld checks, %d failed\n", ran, tw_checks, failed_tests);
    return failed_tests ? 1 : 0;
}
