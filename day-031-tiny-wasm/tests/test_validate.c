#include <stdlib.h>

#include "../src/module.h"
#include "test.h"
#include "wb.h"

static char err[256];

/* Builds a module with a memory, a table, a mutable and an immutable global,
 * a passive data segment and one function, then decodes and validates it. */
static Module *build(const char *sig, const char *locals, const char *body) {
    WB *w = wb_new();
    wb_type(w, "ii>ii");
    wb_memory(w, 1, -1);
    wb_table(w, 1, -1);
    wb_global(w, VT_I32, true, 0);
    wb_global(w, VT_I64, false, 0);
    wb_func(w, sig, locals, body);
    wb_data_passive(w, "x", 1);
    wb_datacount(w);
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    err[0] = 0;
    Module *m = module_load(b, n, err, sizeof err);
    free(b);
    return m;
}

static bool ok(const char *sig, const char *locals, const char *body) {
    Module *m = build(sig, locals, body);
    if (!m) fprintf(stderr, "    unexpected error: %s\n    in: %s\n", err, body);
    module_free(m);
    return m != NULL;
}

static bool bad(const char *sig, const char *locals, const char *body, const char *msg) {
    Module *m = build(sig, locals, body);
    module_free(m);
    if (m) { fprintf(stderr, "    expected \"%s\" but it validated: %s\n", msg, body); return false; }
    if (!strstr(err, msg)) { fprintf(stderr, "    expected \"%s\", got \"%s\"\n", msg, err); return false; }
    return true;
}

TEST(validate_accepts) {
    CHECK(ok("ii>i", NULL, "local.get 0 local.get 1 i32.add"));
    CHECK(ok(">I", "I", "local.get 0 i64.const 3 i64.mul"));
    CHECK(ok(">i", NULL, "block i32 i32.const 1 end"));
    CHECK(ok("i>i", NULL, "local.get 0 if i32 i32.const 1 else i32.const 2 end"));
    CHECK(ok("i>", NULL, "local.get 0 if nop end"));
    CHECK(ok(">i", NULL, "i32.const 1 i32.const 2 i32.const 0 select"));
    CHECK(ok(">F", NULL, "f64.const 1 f64.const 2 i32.const 0 select.t f64"));
    CHECK(ok("i>i", NULL, "block i32 block i32 i32.const 5 local.get 0 br_table 0 1 0 end end"));
    CHECK(ok(">i", NULL, "i32.const 7 return"));
    CHECK(ok(">i", NULL, "i32.const 7 br 0"));
    CHECK(ok(">i", NULL, "global.get 0 i32.const 1 i32.add global.set 0 global.get 0"));
    CHECK(ok("i>i", NULL, "local.get 0 i32.load offset=8 local.get 0 i32.load8_u align=0 i32.add"));
    CHECK(ok(">i", NULL, "memory.size i32.const 1 memory.grow i32.add"));
    CHECK(ok(">", NULL, "i32.const 0 i32.const 0 i32.const 1 memory.init 0 data.drop 0"));
    CHECK(ok(">", NULL, "i32.const 0 i32.const 0 i32.const 1 memory.copy i32.const 0 i32.const 0 i32.const 1 memory.fill"));
    CHECK(ok("f>i", NULL, "local.get 0 i32.trunc_sat_f32_s"));
    CHECK(ok("i>i", NULL, "local.get 0 i32.extend8_s"));
    CHECK(ok("ii>i", NULL, "local.get 0 local.get 1 i32.const 0 call_indirect 0 drop"));
    CHECK(ok("i>i", NULL, "local.get 0 i32.const 2 call 0 drop"));
}

TEST(validate_unreachable_is_polymorphic) {
    CHECK(ok(">i", NULL, "unreachable"));
    CHECK(ok(">i", NULL, "unreachable i32.add"));
    CHECK(ok(">i", NULL, "unreachable select"));
    CHECK(ok(">", NULL, "unreachable i64.const 1 i64.add drop"));
    CHECK(ok(">i", NULL, "block i32 unreachable end"));
    CHECK(bad(">i", NULL, "i32.const 1 br 0 i64.const 1", "expected i32, got i64"));
    CHECK(ok(">i", NULL, "block i32 i32.const 9 i32.const 0 br_table 0 0 end"));
    CHECK(ok(">i", NULL, "i32.const 1 return i32.eqz"));
    CHECK(bad(">i", NULL, "unreachable i64.const 1 i32.add", "type mismatch: expected i32, got i64"));
    CHECK(bad(">", NULL, "unreachable i32.const 1", "values remaining"));
}

TEST(validate_multi_value) {
    /* type 0 is [i32 i32] -> [i32 i32] */
    CHECK(ok(">i", NULL, "i32.const 1 i32.const 2 block type 0 end i32.add"));
    CHECK(ok(">i", NULL, "i32.const 1 i32.const 2 loop type 0 i32.const 0 br_if 0 end i32.sub"));
    CHECK(ok("i>i", NULL, "i32.const 1 i32.const 2 local.get 0 if type 0 else i32.add i32.const 3 end i32.mul"));
    CHECK(ok("i>i", NULL, "i32.const 1 i32.const 2 local.get 0 if type 0 end i32.add"));
    CHECK(bad(">i", NULL, "i32.const 1 block type 0 end", "type mismatch"));
}

TEST(validate_rejects) {
    CHECK(bad(">i", NULL, "i64.const 1", "type mismatch: expected i32, got i64"));
    CHECK(bad(">i", NULL, "i32.add", "stack is empty"));
    CHECK(bad(">", NULL, "i32.const 1 block i32.const 2 end", "values remaining"));
    CHECK(bad(">", NULL, "local.get 3", "unknown local 3"));
    CHECK(bad(">", NULL, "br 1", "unknown label 1"));
    CHECK(bad(">", NULL, "else", "else without matching if"));
    CHECK(bad(">", NULL, "i32.const 1 if nop else nop else nop end", "else without matching if"));
    CHECK(bad(">i", NULL, "i32.const 1 if i32 i32.const 2 end", "if without else"));
    CHECK(bad(">", NULL, "i64.const 1 global.set 1", "global is immutable"));
    CHECK(bad(">", NULL, "global.get 9 drop", "unknown global 9"));
    CHECK(bad(">i", NULL, "i32.const 0 i32.load align=3", "alignment must not be larger than natural"));
    CHECK(bad(">", NULL, "call 9", "unknown function 9"));
    CHECK(bad(">", NULL, "i32.const 0 call_indirect 9", "unknown type 9"));
    CHECK(bad(">i", NULL, "i32.const 1 i64.const 2 i32.const 0 select", "select operands"));
    CHECK(bad(">i", NULL, "i32.const 1 i32.const 2 i32.const 0 raw:0x1C raw:0x02 raw:0x7F raw:0x7F", "invalid result arity"));
    CHECK(bad(">i", NULL, "i32.const 1 i32.const 2 i32.const 0 raw:0x1C raw:0x01 raw:0x70", "unsupported select type"));
    CHECK(bad(">", NULL, "block i32 loop i32.const 0 br_table 0 1 end end", "inconsistent arity"));
    CHECK(bad(">", NULL, "raw:0xFF", "illegal opcode 0xff"));
    CHECK(bad(">", NULL, "raw:0x06", "illegal opcode 0x06"));
    CHECK(bad(">", NULL, "raw:0xFD raw:0x00", "SIMD"));
    CHECK(bad(">", NULL, "raw:0xD0 raw:0x70 drop", "reference types"));
    CHECK(bad(">", NULL, "raw:0xFC raw:0x0C", "unsupported instruction 0xfc 12"));
    CHECK(bad(">", NULL, "block raw:0x10", "unknown function 11"));
    CHECK(bad(">", NULL, "block raw:0x02 raw:0x50", "malformed block type"));
    CHECK(bad(">", NULL, "block type 9 end", "unknown type 9"));
    CHECK(bad(">i", NULL, "raw:0x3F raw:0x01", "zero byte expected"));
    CHECK(bad(">", NULL, "i32.const 0 i32.const 0 i32.const 1 memory.init 4", "unknown data segment 4"));
    CHECK(bad(">", NULL, "i32.const 0 i32.const 0 i32.const 0 i32.const 0 i32.const 0 i32.const 0 raw:0x0E raw:0x80 raw:0x80 raw:0x04", "unexpected end"));
}

TEST(validate_end_handling) {
    Module *m;
    /* missing final end: build the body by hand */
    WB *w = wb_new();
    uint8_t body[] = {OP_I32_CONST, 1, OP_DROP};
    wb_func_raw(w, ">", body, sizeof body);
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    /* wb_func_raw reserved room for an end byte that was never written; drop it */
    b[n - 1] = OP_NOP;
    m = module_load(b, n, err, sizeof err);
    free(b);
    CHECK(m == NULL);
    CHECK_CONTAINS(err, "END opcode expected");
    CHECK(bad(">", NULL, "end nop", "operators remaining after end of function"));
}

static Module *module_with(void (*setup)(WB *)) {
    WB *w = wb_new();
    setup(w);
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    err[0] = 0;
    Module *m = module_load(b, n, err, sizeof err);
    free(b);
    return m;
}

static void dup_export(WB *w) { uint32_t f = wb_func(w, ">", NULL, ""); wb_export(w, "a", EXT_FUNC, f); wb_export(w, "a", EXT_FUNC, f); }
static void bad_export(WB *w) { wb_export(w, "m", EXT_MEMORY, 0); }
static void bad_start(WB *w) { wb_start(w, wb_func(w, "i>", NULL, "")); }
static void unknown_start(WB *w) { wb_start(w, 4); }
static void big_memory(WB *w) { wb_memory(w, 70000, -1); }
static void inverted_memory(WB *w) { wb_memory(w, 3, 2); }
static void inverted_table(WB *w) { wb_table(w, 3, 2); }
static void no_memory_data(WB *w) { wb_data(w, 0, "x", 1); }
static void no_table_elem(WB *w) { wb_elem(w, 0, (uint32_t[]){0}, 1); }
static void elem_unknown_func(WB *w) { wb_table(w, 1, -1); wb_elem(w, 0, (uint32_t[]){5}, 1); }
static void global_type(WB *w) {
    wb_global(w, VT_I32, false, 0);
    wb_global(w, VT_I64, false, 0);
}

TEST(validate_module_level) {
    CHECK(module_with(dup_export) == NULL);
    CHECK_CONTAINS(err, "duplicate export name \"a\"");
    CHECK(module_with(bad_export) == NULL);
    CHECK_CONTAINS(err, "unknown memory 0");
    CHECK(module_with(bad_start) == NULL);
    CHECK_CONTAINS(err, "start function must have type [] -> []");
    CHECK(module_with(unknown_start) == NULL);
    CHECK_CONTAINS(err, "unknown function 4 (start)");
    CHECK(module_with(big_memory) == NULL);
    CHECK_CONTAINS(err, "at most 65536 pages");
    CHECK(module_with(inverted_memory) == NULL);
    CHECK_CONTAINS(err, "minimum must not be greater than maximum");
    CHECK(module_with(inverted_table) == NULL);
    CHECK_CONTAINS(err, "minimum must not be greater than maximum");
    CHECK(module_with(no_memory_data) == NULL);
    CHECK_CONTAINS(err, "data segment 0: unknown memory 0");
    CHECK(module_with(no_table_elem) == NULL);
    CHECK_CONTAINS(err, "element segment 0: unknown table 0");
    CHECK(module_with(elem_unknown_func) == NULL);
    CHECK_CONTAINS(err, "unknown function 5");
    Module *m = module_with(global_type);
    CHECK(m != NULL);
    CHECK(module_validate(m, err, sizeof err)); /* second call is a no-op */
    module_free(m);
}

#define HDR 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00
static Module *load_raw(const uint8_t *b, size_t n) { err[0] = 0; return module_load(b, n, err, sizeof err); }
#define RAW(...) load_raw((const uint8_t[]){__VA_ARGS__}, sizeof((const uint8_t[]){__VA_ARGS__}))

TEST(validate_const_exprs) {
    /* an imported immutable global may initialize another global */
    Module *m = RAW(HDR, 2, 8, 1, 1, 'a', 1, 'g', 3, 0x7F, 0, 6, 6, 1, 0x7F, 0, 0x23, 0, 0x0B);
    CHECK(m != NULL);
    module_free(m);
    /* but not a mutable one, nor a module-defined one */
    CHECK(RAW(HDR, 2, 8, 1, 1, 'a', 1, 'g', 3, 0x7F, 1, 6, 6, 1, 0x7F, 0, 0x23, 0, 0x0B) == NULL);
    CHECK_CONTAINS(err, "global 0 is mutable");
    CHECK(RAW(HDR, 6, 11, 2, 0x7F, 0, 0x41, 0, 0x0B, 0x7F, 0, 0x23, 0, 0x0B) == NULL);
    CHECK_CONTAINS(err, "only imported globals");
    CHECK(RAW(HDR, 6, 6, 1, 0x7F, 0, 0x42, 0, 0x0B) == NULL);
    CHECK_CONTAINS(err, "type mismatch: expected i32, got i64");
    /* ref.func of an unknown function in a funcref element expression */
    CHECK(RAW(HDR, 4, 4, 1, 0x70, 0, 1, 9, 9, 1, 4, 0x41, 0, 0x0B, 1, 0xD2, 5, 0x0B) == NULL);
    CHECK_CONTAINS(err, "unknown function 5");
    /* externref element segment into a funcref table */
    CHECK(RAW(HDR, 4, 4, 1, 0x70, 0, 1, 9, 11, 1, 6, 0, 0x41, 0, 0x0B, 0x6F, 1, 0xD0, 0x6F, 0x0B) == NULL);
    CHECK_CONTAINS(err, "type mismatch with the table");
}

static const Func *only_func(Module *m) { return &m->funcs[m->nfuncs - 1]; }

TEST(compile_branches) {
    /* br_if with exactly the label's values on the stack becomes JMP_IF */
    Module *m = build("i>i", NULL, "block i32 i32.const 1 local.get 0 br_if 0 drop i32.const 2 end");
    CHECK(m);
    const Func *f = only_func(m);
    CHECK_EQ(f->code[0].op, OP_I32_CONST);
    CHECK_EQ(f->code[2].op, OP_JMP_IF);
    CHECK_EQ(f->code[2].a, 5);  /* just past the block: the final return */
    CHECK_EQ(f->code[5].op, OP_RETURN);
    CHECK_EQ(f->code[5].n, 1);
    CHECK_EQ(f->max_height, 2);
    module_free(m);

    /* a loop's back edge targets its first instruction */
    m = build("i>", NULL, "loop local.get 0 i32.const 1 i32.sub local.tee 0 br_if 0 end");
    CHECK(m);
    f = only_func(m);
    CHECK_EQ(f->code[4].op, OP_JMP_IF);
    CHECK_EQ(f->code[4].a, 0);
    module_free(m);

    /* a branch that must move its result down past an extra value */
    m = build(">i", NULL, "block i32 i32.const 1 i32.const 2 br 0 end");
    CHECK(m);
    f = only_func(m);
    CHECK_EQ(f->code[2].op, OP_BR_ADJ);
    CHECK_EQ(f->code[2].n, 1);
    CHECK_EQ(f->code[2].b, 0);
    CHECK_EQ(f->code[2].a, 3);
    module_free(m);

    /* if/else: BR_UNLESS jumps to the else arm, else jumps over it */
    m = build("i>i", NULL, "local.get 0 if i32 i32.const 1 else i32.const 2 end");
    CHECK(m);
    f = only_func(m);
    CHECK_EQ(f->code[1].op, OP_BR_UNLESS);
    CHECK_EQ(f->code[1].a, 4);
    CHECK_EQ(f->code[3].op, OP_JMP);
    CHECK_EQ(f->code[3].a, 5);
    module_free(m);

    /* br_table: one entry per label plus the default, with heights */
    m = build("i>i", NULL, "block i32 block i32 i32.const 5 local.get 0 br_table 0 1 0 end i32.const 1 i32.add end");
    CHECK(m);
    f = only_func(m);
    CHECK_EQ(f->code[2].op, OP_BR_TABLE_ADJ);
    CHECK_EQ(f->code[2].b, 2);
    CHECK_EQ(f->nbrtab, 3);
    CHECK_EQ(f->brtab[0].pc, 3);
    CHECK_EQ(f->brtab[1].pc, 5);
    CHECK_EQ(f->brtab[2].pc, 3);
    CHECK_EQ(f->brtab[1].arity, 1);
    module_free(m);
}
