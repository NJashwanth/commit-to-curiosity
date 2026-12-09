/* Drives the twasm command line in-process and checks its output, including
 * every example program against the output Node's engine produced. */
#include <stdarg.h>
#include <stdlib.h>
#include <sys/stat.h>

#include "../src/cli.h"
#include "test.h"
#include "wb.h"

typedef struct {
    int rc;
    char *out, *err;
} Cli;

static Cli cli_in(const char *input, int argc, ...) {
    char *argv[32];
    va_list ap;
    va_start(ap, argc);
    argv[0] = "twasm";
    for (int i = 0; i < argc; i++) argv[i + 1] = va_arg(ap, char *);
    va_end(ap);
    Cli c = {0};
    size_t no = 0, ne = 0;
    FILE *in = fmemopen((void *)(input ? input : ""), input ? strlen(input) : 0, "r");
    if (!input) in = fmemopen((void *)" ", 1, "r");
    FILE *out = open_memstream(&c.out, &no), *err = open_memstream(&c.err, &ne);
    c.rc = cli_main(argc + 1, argv, in, out, err);
    fclose(in);
    fclose(out);
    fclose(err);
    return c;
}
#define cli(...) cli_in(NULL, __VA_ARGS__)

static void cli_free(Cli *c) { free(c->out); free(c->err); }

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    s[fread(s, 1, (size_t)n, f)] = 0;
    fclose(f);
    return s;
}

static const char *write_module(const char *name, WB *w) {
    static char path[128];
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    mkdir("build", 0755);
    snprintf(path, sizeof path, "build/%s.wasm", name);
    FILE *f = fopen(path, "wb");
    fwrite(b, 1, n, f);
    fclose(f);
    free(b);
    return path;
}

TEST(cli_examples_match_node) {
    static const char *names[] = {"brainfuck", "fib", "mandelbrot", "nbody", "qsort", "sha256", "sieve", "trap"};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        char wasm[64], want_path[64];
        snprintf(wasm, sizeof wasm, "examples/%s.wasm", names[i]);
        snprintf(want_path, sizeof want_path, "examples/expected/%s.txt", names[i]);
        char *want = slurp(want_path);
        CHECK(want);
        Cli c = cli(2, "run", wasm);
        if (want && strcmp(c.out, want) != 0) fprintf(stderr, "    %s differs\n", names[i]);
        CHECK(want && strcmp(c.out, want) == 0);
        CHECK_EQ(c.rc, strcmp(names[i], "trap") == 0 ? 1 : 0);
        free(want);
        cli_free(&c);
    }
}

TEST(cli_traps_print_backtraces) {
    Cli c = cli(2, "run", "examples/trap.wasm");
    CHECK_CONTAINS(c.err, "trap: out of bounds memory access\n  #0 checksum\n  #1 load_table\n");
    cli_free(&c);
    c = cli(5, "run", "--invoke", "divide", "examples/trap.wasm", "0");
    CHECK_EQ(c.rc, 1);
    CHECK_CONTAINS(c.err, "trap: integer divide by zero\n  #0 scaled\n  #1 divide\n");
    cli_free(&c);
    c = cli(5, "run", "--invoke", "divide", "examples/trap.wasm", "2");
    CHECK_STR(c.out, "15905\n");
    cli_free(&c);
}

TEST(cli_invoke_with_arguments) {
    Cli c = cli(5, "run", "--invoke", "count_primes", "examples/sieve.wasm", "100");
    CHECK_STR(c.out, "25\n");
    cli_free(&c);
    c = cli(7, "run", "--dispatch", "switch", "--invoke", "fib", "examples/fib.wasm", "20");
    CHECK_STR(c.out, "6765\n");
    cli_free(&c);
    c = cli(5, "run", "--invoke", "sha_a", "examples/sha256.wasm", "3");
    CHECK_STR(c.out, "9834876dcfb05cb167a5c24953eba58c4ac89b1adf57f28f2f9d09af107ee8f0\n-1741387923\n");
    cli_free(&c);
    /* every parameter and result type */
    WB *w = wb_new();
    uint32_t f = wb_func(w, "iIfF>iIfF", NULL,
                         "local.get 0 i32.const 1 i32.add local.get 1 i64.const 1 i64.add "
                         "local.get 2 f32.neg local.get 3 f64.sqrt");
    wb_export(w, "all", EXT_FUNC, f);
    const char *path = write_module("cli_types", w);
    c = cli(8, "run", "--invoke", "all", path, "-5", "0x10", "1.5", "2.25");
    CHECK_STR(c.out, "-4 17 -1.5 1.5\n");
    cli_free(&c);
    c = cli(8, "run", "--invoke", "all", path, "1", "2", "3", "x");
    CHECK_EQ(c.rc, 2);
    CHECK_STR(c.err, "twasm: bad f64 argument: x\n");
    cli_free(&c);
    c = cli(5, "run", "--invoke", "all", path, "1");
    CHECK_STR(c.err, "twasm: all takes 4 arguments, got 1\n");
    cli_free(&c);
    c = cli(4, "run", "--invoke", "nope", path);
    CHECK_STR(c.err, "twasm: no exported function nope\n");
    cli_free(&c);
    c = cli(2, "run", path);
    CHECK_STR(c.err, "twasm: no _start export (use --invoke NAME)\n");
    cli_free(&c);
}

TEST(cli_exit_codes) {
    WB *w = wb_new();
    wb_import_func(w, "env", "exit", "i>");
    uint32_t s = wb_func(w, ">", NULL, "i32.const 7 call 0 unreachable");
    wb_export(w, "_start", EXT_FUNC, s);
    const char *path = write_module("cli_exit", w);
    Cli c = cli(2, "run", path);
    CHECK_EQ(c.rc, 7);
    CHECK_STR(c.err, "");
    cli_free(&c);
    /* exit inside a start function ends the program normally */
    w = wb_new();
    wb_import_func(w, "env", "exit", "i>");
    wb_start(w, wb_func(w, ">", NULL, "i32.const 0 call 0"));
    path = write_module("cli_start_exit", w);
    c = cli(2, "run", path);
    CHECK_EQ(c.rc, 0);
    cli_free(&c);
    /* a start function that traps is an instantiation error */
    w = wb_new();
    wb_start(w, wb_func(w, ">", NULL, "unreachable"));
    path = write_module("cli_start_trap", w);
    c = cli(2, "run", path);
    CHECK_EQ(c.rc, 1);
    CHECK_STR(c.err, "twasm: start function trapped: unreachable\n");
    cli_free(&c);
    /* print_str checks its bounds */
    w = wb_new();
    wb_import_func(w, "env", "print_str", "ii>");
    wb_memory(w, 1, -1);
    wb_export(w, "_start", EXT_FUNC, wb_func(w, ">", NULL, "i32.const 65530 i32.const 10 call 0"));
    path = write_module("cli_print_oob", w);
    c = cli(2, "run", path);
    CHECK_CONTAINS(c.err, "trap: out of bounds memory access");
    cli_free(&c);
}

TEST(cli_profile_stats_trace) {
    Cli c = cli(6, "run", "--profile", "--invoke", "fib", "examples/fib.wasm", "15");
    CHECK_STR(c.out, "610\n");
    CHECK_CONTAINS(c.err, "profile: ");
    CHECK_CONTAINS(c.err, "100.0%          987  fib\n");
    cli_free(&c);
    c = cli(4, "run", "--stats", "--dispatch", "trace");
    CHECK_EQ(c.rc, 2); /* no file */
    cli_free(&c);
    c = cli(6, "run", "--stats", "--dispatch", "trace", "examples/mandelbrot.wasm", "");
    CHECK_EQ(c.rc, 2); /* _start takes no arguments */
    cli_free(&c);
    c = cli(5, "run", "--stats", "--dispatch", "trace", "examples/fib.wasm");
    CHECK_CONTAINS(c.err, "time: ");
    CHECK_CONTAINS(c.err, " instructions, ");
    cli_free(&c);
    c = cli(6, "run", "--trace", "--invoke", "fib", "examples/fib.wasm", "1");
    CHECK_STR(c.out, "1\n");
    CHECK_CONTAINS(c.err, "fib                  0  local.get");
    CHECK_CONTAINS(c.err, "i32.ge_s");
    cli_free(&c);
    c = cli(9, "run", "--stack", "64", "--frames", "10", "--invoke", "fib", "examples/fib.wasm", "20");
    CHECK_CONTAINS(c.err, "trap: call stack exhausted");
    cli_free(&c);
}

TEST(cli_dump_disasm_validate) {
    Cli c = cli(2, "dump", "examples/qsort.wasm");
    CHECK_CONTAINS(c.out, "  code       offset 0x0000a1");
    CHECK_CONTAINS(c.out, "  custom     offset 0x0006ac  size 155  \"name\"");
    CHECK_CONTAINS(c.out, "  env.exit func (i32) -> ()\n");
    CHECK_CONTAINS(c.out, "  [5] ascending (i32 i32) -> (i32)  locals 0, 23 bytes -> 12 ops, stack 3\n");
    CHECK_CONTAINS(c.out, "table: funcref min 4 max 4\n");
    CHECK_CONTAINS(c.out, "memory: min 2 pages\n");
    CHECK_CONTAINS(c.out, "  [0] mut i32 = i32.const 66688\n");
    CHECK_CONTAINS(c.out, "  \"sort_test\" func 3\n");
    CHECK_CONTAINS(c.out, "elem[0] active, 3 entries at i32.const 1\n");
    CHECK_CONTAINS(c.out, "data[0] active, 115 bytes at i32.const 1024\n");
    cli_free(&c);
    c = cli(4, "disasm", "--func", "fib", "examples/fib.wasm");
    CHECK_CONTAINS(c.out, "func[3] fib (i32) -> (i32)\n  locals i32 i32 i32\n  00008b    block\n");
    CHECK_CONTAINS(c.out, "call 3 <fib>");
    CHECK(!strstr(c.out, "start"));
    cli_free(&c);
    c = cli(5, "disasm", "--compiled", "--func", "fib", "examples/fib.wasm");
    CHECK_CONTAINS(c.out, "  0003  jmp_if               -> 8\n");
    CHECK_CONTAINS(c.out, "  0007  return               1 values\n");
    cli_free(&c);
    c = cli(4, "disasm", "--func", "nope", "examples/fib.wasm");
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(2, "validate", "examples/nbody.wasm");
    CHECK_STR(c.out, "examples/nbody.wasm: valid, 5 functions\n");
    cli_free(&c);

    /* a module that exercises every immediate kind in both listings */
    WB *w = wb_new();
    wb_memory(w, 1, 1);
    wb_table(w, 2, -1);
    wb_global(w, VT_F64, false, 0x3FF0000000000000ull);
    wb_data_passive(w, "xy", 2);
    wb_datacount(w);
    uint32_t f = wb_func(w, "i>i", "IfF",
        "block i32 loop i32.const 5 block type 0 drop i32.const 3 end drop local.get 0 br_table 0 0 end i32.const 9 end drop "
        "local.get 0 if nop else nop end i32.const 1 i64.const -2 drop drop "
        "f32.const 1.5 drop f64.const 2 f64.const 3 i32.const 1 select.t f64 drop "
        "i32.const 0 i64.load offset=8 align=2 drop i32.const 0 i32.load drop memory.size memory.grow drop "
        "i32.const 0 i32.const 0 i32.const 0 memory.init 0 data.drop 0 i32.const 0 i32.const 0 i32.const 0 memory.copy "
        "i32.const 0 i32.const 0 i32.const 0 memory.fill global.get 0 drop "
        "i32.const 0 i32.const 1 call_indirect 0 drop i32.const 1 local.get 0 br_if 0");
    wb_elem(w, 0, (uint32_t[]){f}, 1);
    wb_export(w, "f", EXT_FUNC, f);
    wb_start(w, wb_func(w, ">", NULL, ""));
    const char *path = write_module("cli_all_imms", w);
    c = cli(2, "disasm", path);
    if (c.rc) fprintf(stderr, "%s", c.err);
    CHECK_CONTAINS(c.out, "block (result i32)");
    CHECK_CONTAINS(c.out, "block (type 0)");
    CHECK_CONTAINS(c.out, "br_table 0 0");
    CHECK_CONTAINS(c.out, "i64.load offset=8 align=4");
    CHECK_CONTAINS(c.out, "select f64");
    CHECK_CONTAINS(c.out, "f32.const 1.5");
    CHECK_CONTAINS(c.out, "f64.const 2");
    CHECK_CONTAINS(c.out, "memory.init 0");
    CHECK_CONTAINS(c.out, "call_indirect (type 0) (i32) -> (i32)");
    cli_free(&c);
    c = cli(3, "disasm", "--compiled", path);
    CHECK_CONTAINS(c.out, "br_table.adj");
    CHECK_CONTAINS(c.out, "(pc/keep/height)");
    CHECK_CONTAINS(c.out, "offset=8");
    CHECK_CONTAINS(c.out, "bits 0x");
    CHECK_CONTAINS(c.out, "call_indirect        (type 0)");
    cli_free(&c);
    c = cli(2, "dump", path);
    CHECK_CONTAINS(c.out, "memory: min 1 pages, max 1\n");
    CHECK_CONTAINS(c.out, "  [0] f64 = f64.const 1\n");
    CHECK_CONTAINS(c.out, "data[0] passive, 2 bytes\n");
    CHECK_CONTAINS(c.out, "start: func[1]\n");
    cli_free(&c);
}

TEST(cli_batch) {
    WB *w = wb_new();
    wb_export(w, "div", EXT_FUNC, wb_func(w, "ii>i", NULL, "local.get 0 local.get 1 i32.div_s"));
    wb_export(w, "fdiv", EXT_FUNC, wb_func(w, "ff>f", NULL, "local.get 0 local.get 1 f32.div"));
    wb_export(w, "ddiv", EXT_FUNC, wb_func(w, "FF>F", NULL, "local.get 0 local.get 1 f64.div"));
    wb_export(w, "wide", EXT_FUNC, wb_func(w, "I>I", NULL, "local.get 0 i64.const 1 i64.sub"));
    const char *path = write_module("cli_batch", w);
    Cli c = cli_in("div 7 2\ndiv -7 2\ndiv 1 0\nfdiv 0 0\nfdiv 1065353216 1073741824\n"
                   "ddiv 0 0\nddiv 4611686018427387904 4611686018427387904\nwide 0\n\n"
                   "nope 1\ndiv 1\ndiv 1 2 3\ndiv x 1\n",
                   2, "batch", path);
    CHECK_STR(c.out, "ok 3\nok 4294967293\ntrap div_zero\nok nan\nok 1056964608\nok nan\n"
                     "ok 4607182418800017408\nok 18446744073709551615\nerror no export nope\n"
                     "error bad arguments\nerror bad arguments\nerror bad arguments\n");
    CHECK_EQ(c.rc, 1);
    cli_free(&c);
    CHECK_STR(trap_short_name(TRAP_STACK_EXHAUSTED), "stack");
    CHECK_STR(trap_short_name(TRAP_COUNT), "unknown");
}

TEST(cli_usage_and_load_errors) {
    Cli c = cli(1, "run");
    CHECK_EQ(c.rc, 2);
    CHECK_CONTAINS(c.err, "usage: twasm dump FILE");
    cli_free(&c);
    c = cli(2, "frobnicate", "x.wasm");
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(3, "run", "--bogus", "x.wasm");
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(4, "run", "--dispatch", "jit", "x.wasm");
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(2, "dump", "build/does-not-exist.wasm");
    CHECK_EQ(c.rc, 1);
    CHECK_STR(c.err, "twasm: cannot open build/does-not-exist.wasm\n");
    cli_free(&c);
    c = cli(2, "validate", "examples/fib.c");
    CHECK_EQ(c.rc, 1);
    CHECK_STR(c.err, "examples/fib.c: offset 0x0: magic header not detected\n");
    cli_free(&c);
    /* a link error */
    WB *w = wb_new();
    wb_import_func(w, "env", "launch_rockets", ">");
    const char *path = write_module("cli_link", w);
    c = cli(2, "run", path);
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(4, "run", "--invoke", "launch", path);
    CHECK_EQ(c.rc, 2);
    cli_free(&c);
    c = cli(2, "batch", path);
    CHECK_STR(c.err, "twasm: unknown import env.launch_rockets\n");
    cli_free(&c);
}
