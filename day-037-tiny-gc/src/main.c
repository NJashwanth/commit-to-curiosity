/* tgc: run Scheme programs under any of the four collectors. */
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include "interp.h"

static const char usage[] =
    "usage: tgc run [options] FILE        run a program (FILE may be -)\n"
    "       tgc run [options] -e EXPR     run an expression\n"
    "       tgc compare [options] FILE    run under every collector and compare\n"
    "       tgc census [options] FILE     live objects by type after the program\n"
    "       tgc minheap [options] FILE    smallest heap each collector needs\n"
    "       tgc bugs [options] FILE       plant each bug and see whether it is caught\n"
    "options:\n"
    "  --gc NAME        marksweep (ms), copy, compact or gen (default gen)\n"
    "  --heap SIZE      heap budget, like 64M or 512K (default 64M)\n"
    "  --nursery SIZE   gen's nursery (default heap/8)\n"
    "  --stress N       collect every N-th allocation\n"
    "  --verify         check the heap after every collection\n"
    "  --poison         fill freed memory with 0xdeadbeef\n"
    "  --bug NAME       no-barrier, skip-shadow, no-forward or keep-marks\n"
    "  --stats          print collector statistics to stderr\n";

typedef struct {
    GcConfig gc;
    int stats;
    const char *expr;
    const char *file;
} Options;

static size_t parse_size(const char *s) {
    char *end;
    double v = strtod(s, &end);
    if (*end == 'K' || *end == 'k') v *= 1024;
    else if (*end == 'M' || *end == 'm') v *= 1024 * 1024;
    else if (*end == 'G' || *end == 'g') v *= 1024.0 * 1024 * 1024;
    return (size_t)v;
}

static int parse_options(int argc, char **argv, Options *o) {
    memset(o, 0, sizeof *o);
    o->gc.kind = GC_GEN;
    o->gc.heap_bytes = 64 << 20;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        const char *val = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--gc") && val) {
            if (!gc_kind_parse(val, &o->gc.kind)) {
                fprintf(stderr, "tgc: unknown collector '%s'\n", val);
                return 0;
            }
            i++;
        } else if (!strcmp(a, "--heap") && val) {
            o->gc.heap_bytes = parse_size(val);
            i++;
        } else if (!strcmp(a, "--nursery") && val) {
            o->gc.nursery_bytes = parse_size(val);
            i++;
        } else if (!strcmp(a, "--stress") && val) {
            o->gc.stress = (unsigned)atoi(val);
            i++;
        } else if (!strcmp(a, "--bug") && val) {
            int found = 0;
            for (int b = 1; b < BUG_NBUGS; b++)
                if (!strcmp(val, gc_bug_name(b))) o->gc.bug = b, found = 1;
            if (!found) {
                fprintf(stderr, "tgc: unknown bug '%s'\n", val);
                return 0;
            }
            i++;
        } else if (!strcmp(a, "--verify")) {
            o->gc.verify = 1;
        } else if (!strcmp(a, "--poison")) {
            o->gc.poison = 1;
        } else if (!strcmp(a, "--stats")) {
            o->stats = 1;
        } else if (!strcmp(a, "-e") && val) {
            o->expr = val;
            i++;
        } else if (a[0] == '-' && a[1]) {
            fprintf(stderr, "tgc: unknown option '%s'\n", a);
            return 0;
        } else {
            o->file = a;
        }
    }
    if (!o->file && !o->expr) {
        fprintf(stderr, "tgc: no program given\n");
        return 0;
    }
    return 1;
}

static char *read_file(const char *path) {
    FILE *f = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!f) return NULL;
    Buf b = {0};
    int c;
    while ((c = fgetc(f)) != EOF) buf_putc(&b, (char)c);
    if (f != stdin) fclose(f);
    if (!b.s) b.s = calloc(1, 1);
    return b.s;
}

/* Runs the program in this process. Output to out, statistics to err. */
typedef struct {
    int ok;
    double seconds;
    GcStats stats;
    Census census;
} RunResult;

static RunResult run_program(const Options *o, const char *src, FILE *out, FILE *err,
                             int want_census) {
    RunResult r;
    memset(&r, 0, sizeof r);
    gc_init(&o->gc);
    rt_init();
    gc_oom_handler = vm_oom_to_error;
    double t0 = gc_now();
    vm_init();
    vm_flush_to = out;
    int failed = vm_run(src);
    vm_flush();
    r.seconds = gc_now() - t0;
    if (failed) fprintf(err, "error: %s\n", rt_errmsg);
    r.ok = !failed;
    if (want_census) {
        gc_collect(1);
        gc_census(&r.census);
    }
    if (o->stats) {
        gc_print_stats(err);
        fprintf(err, "run time       %.3f s, %llu steps\n", r.seconds,
                (unsigned long long)vm_steps);
    }
    r.stats = gc_stats;
    r.stats.pauses = NULL;
    vm_shutdown();
    gc_oom_handler = NULL;
    rt_shutdown();
    gc_shutdown();
    return r;
}

static int cmd_run(const Options *o, const char *src) {
    RunResult r = run_program(o, src, stdout, stderr, 0);
    return r.ok ? 0 : 1;
}

static int cmd_census(Options *o, const char *src) {
    RunResult r = run_program(o, src, stdout, stderr, 1);
    printf("live after the program (%s):\n", gc_kind_name(o->gc.kind));
    for (int t = 1; t < T_NTYPES; t++)
        if (r.census.objects[t])
            printf("  %-8s %9llu objects %11llu bytes\n", type_name(t),
                   (unsigned long long)r.census.objects[t], (unsigned long long)r.census.bytes[t]);
    printf("  %-8s %9llu objects %11llu bytes\n", "total",
           (unsigned long long)r.census.total_objects, (unsigned long long)r.census.total_bytes);
    return r.ok ? 0 : 1;
}

/* Runs the program in a child process and captures its output, so that a
 * crash, an abort or a heap overflow cannot take tgc down with it. */
typedef struct {
    int status;        /* 0 ok, 1 error, 2 crashed or aborted */
    char *output;
    char *errors;
    RunResult result;
} ChildRun;

static char *slurp_fd(int fd) {
    Buf b = {0};
    char tmp[4096];
    ssize_t n;
    while ((n = read(fd, tmp, sizeof tmp)) > 0)
        for (ssize_t i = 0; i < n; i++) buf_putc(&b, tmp[i]);
    close(fd);
    if (!b.s) b.s = calloc(1, 1);
    return b.s;
}

/* Wall-clock limit for each child in seconds, 0 for none. A child that
 * runs out of time is killed and counts as a failure. */
static double child_limit;

static ChildRun run_child(const Options *o, const char *src) {
    ChildRun c;
    memset(&c, 0, sizeof c);
    char out_path[] = "/tmp/tgc-out-XXXXXX", err_path[] = "/tmp/tgc-err-XXXXXX";
    int out_fd = mkstemp(out_path), err_fd = mkstemp(err_path);
    int res_pipe[2];
    if (pipe(res_pipe) != 0) abort();
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        close(res_pipe[0]);
        dup2(err_fd, 2);
        if (child_limit > 0) {
            struct itimerval it = {{0, 0}, {(long)child_limit,
                                            (long)((child_limit - (long)child_limit) * 1e6)}};
            setitimer(ITIMER_REAL, &it, NULL);
        }   /* the verifier and the prelude report on stderr */
        FILE *out = fdopen(out_fd, "w"), *err = fdopen(err_fd, "w");
        RunResult r = run_program(o, src, out, err, 1);
        fclose(out);
        fclose(err);
        if (write(res_pipe[1], &r, sizeof r) != (ssize_t)sizeof r) _exit(4);
        _exit(r.ok ? 0 : 1);
    }
    close(res_pipe[1]);
    if (read(res_pipe[0], &c.result, sizeof c.result) != (ssize_t)sizeof c.result)
        memset(&c.result, 0, sizeof c.result);
    close(res_pipe[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    c.status = WIFEXITED(st) && WEXITSTATUS(st) <= 1 ? WEXITSTATUS(st) : 2;
    lseek(out_fd, 0, SEEK_SET);
    lseek(err_fd, 0, SEEK_SET);
    c.output = slurp_fd(out_fd);
    c.errors = slurp_fd(err_fd);
    unlink(out_path);
    unlink(err_path);
    return c;
}

static void free_child(ChildRun *c) {
    free(c->output);
    free(c->errors);
}

static int cmd_compare(Options *o, const char *src) {
    char *reference = NULL;
    int same = 1;
    printf("%-10s %8s %8s %6s %10s %10s %10s %9s\n", "collector", "time s", "gc s", "gcs",
           "max pause", "copied", "traced", "peak live");
    int unmeasured = 0;
    for (int k = 0; k < GC_NKINDS; k++) {
        o->gc.kind = (GcKind)k;
        ChildRun c = run_child(o, src);
        const GcStats *s = &c.result.stats;
        char live[32];
        if (o->gc.kind == GC_GEN && s->major == 0) {
            snprintf(live, sizeof live, "%9s", "*");
            unmeasured = 1;
        } else {
            snprintf(live, sizeof live, "%7.1fMB", (double)s->peak_live / 1048576.0);
        }
        printf("%-10s %8.3f %8.3f %6llu %8.2fms %8.1fMB %8.1fMB %s%s\n", gc_kind_name(o->gc.kind),
               c.result.seconds, s->gc_seconds, (unsigned long long)s->collections,
               s->max_pause * 1e3, (double)s->bytes_copied / 1048576.0,
               (double)s->bytes_traced / 1048576.0, live,
               c.status == 0 ? "" : c.status == 1 ? "  (error)" : "  (crashed)");
        if (c.status) same = 0;
        if (!reference) {
            reference = strdup(c.output);
        } else if (strcmp(reference, c.output) != 0) {
            same = 0;
            printf("  output differs from %s\n", gc_kind_name(GC_MARKSWEEP));
        }
        free_child(&c);
    }
    if (unmeasured) printf("* gen had no major collection, so it never counted its live data\n");
    printf("%s\n", same ? "all four collectors printed the same output"
                        : "the collectors disagree");
    free(reference);
    return same ? 0 : 1;
}

/* The smallest heap each collector runs the program in. Near that size a
 * collector can spend nearly all its time collecting, so a heap only counts
 * if the run finishes within 5 times its time in a 256 MiB heap (and at
 * least 2 seconds). */
static int cmd_minheap(Options *o, const char *src) {
    for (int k = 0; k < GC_NKINDS; k++) {
        o->gc.kind = (GcKind)k;
        o->gc.heap_bytes = (size_t)256 << 20;
        child_limit = 0;
        ChildRun big = run_child(o, src);
        double t = big.result.seconds;
        int big_ok = big.status == 0;
        free_child(&big);
        if (!big_ok) {
            printf("%-10s fails even in 256 MiB\n", gc_kind_name(o->gc.kind));
            continue;
        }
        child_limit = t * 5 > 2 ? t * 5 : 2;
        size_t lo = 64 << 10, hi = 64 << 10;
        for (;;) {
            o->gc.heap_bytes = hi;
            ChildRun c = run_child(o, src);
            int ok = c.status == 0;
            free_child(&c);
            if (ok) break;
            lo = hi;
            hi *= 2;
            if (hi > ((size_t)4 << 30)) break;
        }
        while (hi - lo > 16384 && hi - lo > hi / 100) {
            size_t mid = (lo + (hi - lo) / 2) & ~(size_t)4095;
            o->gc.heap_bytes = mid;
            ChildRun c = run_child(o, src);
            if (c.status == 0) hi = mid;
            else lo = mid;
            free_child(&c);
        }
        printf("%-10s %8.0f KiB\n", gc_kind_name(o->gc.kind), (double)hi / 1024.0);
    }
    child_limit = 0;
    return 0;
}

/* Each planted bug, with the collector it lives in and a stress setting that
 * exercises it. */
static const char *classify(const ChildRun *c, const ChildRun *ref, int *caught) {
    *caught = 1;
    if (c->status == 2 && strstr(c->errors, "heap verification failed")) return "verifier";
    if (c->status == 2) return "crash";
    if (c->status == 1) return "error";
    if (strcmp(c->output, ref->output) != 0) return "wrong answer";
    *caught = 0;
    return "NOT caught";
}

/* Plant each bug and run the program twice: once as a user would, and once
 * with the verifier on after frequent collections. */
static int cmd_bugs(Options *o, const char *src) {
    static const struct { int bug; GcKind kind; } plan[] = {
        {BUG_NO_BARRIER, GC_GEN},
        {BUG_SKIP_SHADOW, GC_COPY},
        {BUG_SKIP_SHADOW, GC_COMPACT},
        {BUG_NO_FORWARD, GC_COPY},
        {BUG_KEEP_MARKS, GC_MARKSWEEP},
    };
    Options clean = *o;
    clean.gc.kind = GC_MARKSWEEP;
    clean.gc.bug = BUG_NONE;
    clean.gc.verify = 0;
    clean.gc.stress = 0;
    ChildRun ref = run_child(&clean, src);
    int all_caught = 1;
    printf("%-12s %-10s %-14s %s\n", "bug", "collector", "plain run", "--verify --stress 50");
    for (size_t i = 0; i < sizeof plan / sizeof plan[0]; i++) {
        Options b = *o;
        b.gc.kind = plan[i].kind;
        b.gc.bug = plan[i].bug;
        b.gc.poison = 1;
        b.gc.verify = 0;
        b.gc.stress = 0;
        ChildRun plain = run_child(&b, src);
        b.gc.verify = 1;
        b.gc.stress = 50;
        ChildRun checked = run_child(&b, src);
        int c1, c2;
        const char *h1 = classify(&plain, &ref, &c1);
        const char *h2 = classify(&checked, &ref, &c2);
        if (!c2) all_caught = 0;
        printf("%-12s %-10s %-14s %s\n", gc_bug_name(plan[i].bug), gc_kind_name(plan[i].kind), h1, h2);
        free_child(&plain);
        free_child(&checked);
    }
    free_child(&ref);
    return all_caught ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fputs(usage, stderr);
        return 2;
    }
    const char *cmd = argv[1];
    Options o;
    if (!strcmp(cmd, "help") || !strcmp(cmd, "--help")) {
        fputs(usage, stdout);
        return 0;
    }
    if (!parse_options(argc - 2, argv + 2, &o)) {
        fputs(usage, stderr);
        return 2;
    }
    char *src = o.expr ? strdup(o.expr) : read_file(o.file);
    if (!src) {
        fprintf(stderr, "tgc: cannot read %s\n", o.file);
        return 2;
    }
    int rc;
    if (!strcmp(cmd, "run")) rc = cmd_run(&o, src);
    else if (!strcmp(cmd, "compare")) rc = cmd_compare(&o, src);
    else if (!strcmp(cmd, "census")) rc = cmd_census(&o, src);
    else if (!strcmp(cmd, "minheap")) rc = cmd_minheap(&o, src);
    else if (!strcmp(cmd, "bugs")) rc = cmd_bugs(&o, src);
    else {
        fprintf(stderr, "tgc: unknown command '%s'\n%s", cmd, usage);
        rc = 2;
    }
    free(src);
    return rc;
}
