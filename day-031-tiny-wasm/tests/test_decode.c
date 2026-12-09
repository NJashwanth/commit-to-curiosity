#include <stdlib.h>

#include "../src/module.h"
#include "test.h"
#include "wb.h"

static char err[256];

static Module *decode_raw(const uint8_t *b, size_t n) {
    err[0] = 0;
    return module_decode(b, n, err, sizeof err);
}

#define RAW(...) decode_raw((const uint8_t[]){__VA_ARGS__}, sizeof((const uint8_t[]){__VA_ARGS__}))
#define HDR 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00

TEST(decode_empty_module) {
    Module *m = RAW(HDR);
    CHECK(m != NULL);
    CHECK_EQ(m->nfuncs, 0);
    CHECK_EQ(m->nsections, 0);
    module_free(m);
}

TEST(decode_header_errors) {
    CHECK(RAW(0x00, 0x61, 0x73) == NULL);
    CHECK_STR(err, "offset 0x0: magic header not detected");
    CHECK(RAW(0x00, 0x61, 0x73, 0x6E, 1, 0, 0, 0) == NULL);
    CHECK_STR(err, "offset 0x0: magic header not detected");
    CHECK(RAW(0x00, 0x61, 0x73, 0x6D, 2, 0, 0, 0) == NULL);
    CHECK_STR(err, "offset 0x4: unknown binary version");
    CHECK(RAW(0x00, 0x61, 0x73, 0x6D, 1, 0) == NULL);
    CHECK_CONTAINS(err, "unexpected end");
}

TEST(decode_section_errors) {
    CHECK(RAW(HDR, 13, 0) == NULL);
    CHECK_STR(err, "offset 0x8: malformed section id 13");
    CHECK(RAW(HDR, 1, 5, 0) == NULL);
    CHECK_CONTAINS(err, "section size out of bounds");
    CHECK(RAW(HDR, 1, 2, 0, 0) == NULL);
    CHECK_CONTAINS(err, "section size mismatch");
    /* type section after function section, and a duplicate type section */
    CHECK(RAW(HDR, 3, 1, 0, 1, 1, 0) == NULL);
    CHECK_CONTAINS(err, "type section out of order");
    CHECK(RAW(HDR, 1, 1, 0, 1, 1, 0) == NULL);
    CHECK_CONTAINS(err, "duplicate type section");
    /* a function with no code section */
    CHECK(RAW(HDR, 1, 4, 1, 0x60, 0, 0, 3, 2, 1, 0) == NULL);
    CHECK_CONTAINS(err, "function and code section have inconsistent lengths");
    /* a vector count larger than the bytes left */
    CHECK(RAW(HDR, 1, 2, 0xFF, 0x01) == NULL);
    CHECK_CONTAINS(err, "unexpected end");
    /* custom sections may appear anywhere, even between ordered ones */
    Module *m = RAW(HDR, 0, 3, 2, 'h', 'i', 1, 1, 0, 0, 2, 1, 'x');
    CHECK(m != NULL);
    CHECK_EQ(m->nsections, 3);
    CHECK_STR(m->sections[0].custom_name, "hi");
    module_free(m);
}

TEST(decode_type_errors) {
    CHECK(RAW(HDR, 1, 4, 1, 0x61, 0, 0) == NULL);
    CHECK_CONTAINS(err, "malformed function type 0x61");
    CHECK(RAW(HDR, 1, 5, 1, 0x60, 1, 0x7B, 0) == NULL);
    CHECK_CONTAINS(err, "unsupported value type v128");
    CHECK(RAW(HDR, 1, 5, 1, 0x60, 1, 0x70, 0) == NULL);
    CHECK_CONTAINS(err, "unsupported value type funcref");
    CHECK(RAW(HDR, 1, 5, 1, 0x60, 1, 0x55, 0) == NULL);
    CHECK_CONTAINS(err, "malformed value type 0x55");
    CHECK(RAW(HDR, 3, 2, 1, 0) == NULL);
    CHECK_CONTAINS(err, "unknown type 0");
}

TEST(decode_full_module) {
    WB *w = wb_new();
    uint32_t imp = wb_import_func(w, "env", "log", "i>");
    uint32_t add = wb_func(w, "ii>i", "I", "local.get 0 local.get 1 i32.add");
    uint32_t nop = wb_func(w, ">", NULL, "nop");
    wb_memory(w, 1, 4);
    wb_table(w, 2, -1);
    wb_global(w, VT_I64, true, 42);
    wb_export(w, "add", EXT_FUNC, add);
    wb_export(w, "mem", EXT_MEMORY, 0);
    wb_elem(w, 0, (uint32_t[]){add, nop}, 2);
    wb_data(w, 16, "hello", 5);
    wb_data_passive(w, "xy", 2);
    wb_datacount(w);
    wb_start(w, nop);
    wb_func_name(w, add, "add_two");
    size_t n;
    uint8_t *bytes = wb_finish(w, &n);
    Module *m = decode_raw(bytes, n);
    free(bytes);
    CHECK(m != NULL);
    CHECK_EQ(m->nfuncs, 3);
    CHECK_EQ(m->nfunc_imports, 1);
    CHECK(m->funcs[imp].imported);
    CHECK_STR(m->imports[0].module, "env");
    CHECK_STR(m->imports[0].name, "log");
    CHECK_EQ(m->funcs[add].nlocals, 3);
    CHECK_EQ(m->funcs[add].local_types[2], VT_I64);
    CHECK_STR(m->funcs[add].name, "add_two");
    CHECK(m->has_memory && m->mem_limits.min == 1 && m->mem_limits.max == 4 && m->mem_limits.has_max);
    CHECK(m->has_table && m->table_limits.min == 2 && !m->table_limits.has_max);
    CHECK_EQ(m->nglobals, 1);
    CHECK(m->globals[0].mut && m->globals[0].init.op == OP_I64_CONST && m->globals[0].init.val == 42);
    CHECK_EQ(module_find_export(m, "add", EXT_FUNC), add);
    CHECK_EQ(module_find_export(m, "add", EXT_MEMORY), -1);
    CHECK_EQ(module_find_export(m, "mem", EXT_MEMORY), 0);
    CHECK_EQ(m->nelems, 1);
    CHECK_EQ(m->elems[0].count, 2);
    CHECK_EQ(m->elems[0].funcs[1], nop);
    CHECK_EQ(m->ndatas, 2);
    CHECK_EQ(m->datas[0].offset.val, 16);
    CHECK(memcmp(m->datas[0].data, "hello", 5) == 0);
    CHECK_EQ(m->datas[1].mode, SEG_PASSIVE);
    CHECK(m->has_datacount && m->datacount == 2);
    CHECK(m->has_start && m->start == nop);
    /* types are canonicalized: "i>" and ">" differ, but a repeat shares */
    CHECK_EQ(m->types[m->funcs[nop].type].canon, m->funcs[nop].type);
    char buf[64];
    CHECK_STR(func_display_name(m, imp, buf, sizeof buf), "env.log");
    CHECK_STR(func_display_name(m, add, buf, sizeof buf), "add_two");
    CHECK_STR(func_display_name(m, nop, buf, sizeof buf), "func[2]");
    CHECK_STR(func_display_name(m, 99, buf, sizeof buf), "func[99]");
    CHECK_STR(section_name(12), "datacount");
    CHECK_STR(valtype_name(VT_F64), "f64");
    module_free(m);
}

TEST(decode_canonical_types) {
    WB *w = wb_new();
    wb_type(w, "ii>i");
    wb_type(w, "i>");
    wb_type(w, "ii>i");
    size_t n;
    uint8_t *bytes = wb_finish(w, &n);
    Module *m = decode_raw(bytes, n);
    free(bytes);
    CHECK(m);
    CHECK_EQ(m->types[2].canon, 0);
    CHECK_EQ(m->types[1].canon, 1);
    module_free(m);
}

TEST(decode_locals_limit) {
    /* one code entry declaring 60000 i32 locals */
    Module *m = RAW(HDR, 1, 4, 1, 0x60, 0, 0, 3, 2, 1, 0, 10, 7, 1, 5, 1, 0xE0, 0xD4, 0x03, 0x7F);
    CHECK(m == NULL);
    CHECK_CONTAINS(err, "too many locals");
}

TEST(decode_imports_kinds) {
    /* table, memory and global imports */
    Module *m = RAW(HDR, 2, 24, 3,
                    1, 'a', 1, 't', 1, 0x70, 0, 1,
                    1, 'a', 1, 'm', 2, 1, 1, 2,
                    1, 'a', 1, 'g', 3, 0x7F, 1);
    CHECK(m != NULL);
    CHECK(m->table_imported && m->memory_imported);
    CHECK_EQ(m->nglobal_imports, 1);
    CHECK(m->globals[0].imported && m->globals[0].mut);
    module_free(m);
    CHECK(RAW(HDR, 2, 7, 1, 1, 'a', 1, 'g', 3, 0x7F, 2) == NULL);
    CHECK_CONTAINS(err, "unexpected end");
    CHECK(RAW(HDR, 2, 8, 1, 1, 'a', 1, 'g', 3, 0x7F, 2) == NULL);
    CHECK_CONTAINS(err, "malformed mutability");
    CHECK(RAW(HDR, 2, 7, 1, 1, 'a', 1, 'g', 9, 0) == NULL);
    CHECK_CONTAINS(err, "malformed import kind");
    CHECK(RAW(HDR, 5, 3, 1, 3, 1) == NULL);
    CHECK_CONTAINS(err, "unsupported shared memory");
    CHECK(RAW(HDR, 5, 3, 1, 4, 1) == NULL);
    CHECK_CONTAINS(err, "unsupported 64-bit memory");
    CHECK(RAW(HDR, 4, 4, 1, 0x70, 7, 1) == NULL);
    CHECK_CONTAINS(err, "malformed limits flags");
    CHECK(RAW(HDR, 5, 5, 2, 0, 1, 0, 1) == NULL);
    CHECK_CONTAINS(err, "multiple memories");
    CHECK(RAW(HDR, 4, 7, 2, 0x70, 0, 1, 0x70, 0, 1) == NULL);
    CHECK_CONTAINS(err, "multiple tables");
    CHECK(RAW(HDR, 4, 4, 1, 0x40, 0, 1) == NULL);
    CHECK_CONTAINS(err, "malformed reference type");
}

TEST(decode_segments) {
    /* element segments in all eight encodings */
    Module *m = RAW(HDR, 9, 50, 8,
                    0, 0x41, 0, 0x0B, 1, 0,                       /* active, table 0 */
                    1, 0, 1, 0,                                   /* passive */
                    2, 0, 0x41, 1, 0x0B, 0, 1, 0,                  /* active, explicit table */
                    3, 0, 1, 0,                                   /* declarative */
                    4, 0x41, 0, 0x0B, 1, 0xD2, 0, 0x0B,            /* active, expressions */
                    5, 0x70, 1, 0xD0, 0x70, 0x0B,                  /* passive, ref.null */
                    6, 0, 0x41, 0, 0x0B, 0x70, 1, 0xD2, 0, 0x0B,   /* active, table, exprs */
                    7, 0x70, 0);                                  /* declarative, empty */
    CHECK(m != NULL);
    CHECK_EQ(m->nelems, 8);
    CHECK_EQ(m->elems[1].mode, SEG_PASSIVE);
    CHECK_EQ(m->elems[3].mode, SEG_DECLARATIVE);
    CHECK_EQ(m->elems[2].offset.val, 1);
    CHECK_EQ(m->elems[5].funcs[0], UINT32_MAX);
    CHECK_EQ(m->elems[6].funcs[0], 0);
    module_free(m);
    CHECK(RAW(HDR, 9, 2, 1, 8) == NULL);
    CHECK_CONTAINS(err, "malformed element segment flags");
    CHECK(RAW(HDR, 9, 4, 1, 1, 5, 0) == NULL);
    CHECK_CONTAINS(err, "malformed element kind");
    CHECK(RAW(HDR, 9, 7, 1, 5, 0x70, 1, 0x41, 0, 0x0B) == NULL);
    CHECK_CONTAINS(err, "unsupported element expression");
    /* constant expressions must be one instruction then end */
    CHECK(RAW(HDR, 6, 5, 1, 0x7F, 0, 0x6A, 0x0B) == NULL);
    CHECK_CONTAINS(err, "constant expression required");
    CHECK(RAW(HDR, 6, 6, 1, 0x7F, 0, 0x41, 0, 0x01) == NULL);
    CHECK_CONTAINS(err, "constant expression required");
    /* data segments: flags 0, 1, 2 */
    m = RAW(HDR, 11, 16, 3, 0, 0x41, 4, 0x0B, 1, 'a', 1, 1, 'b', 2, 0, 0x23, 0, 0x0B, 0);
    CHECK(m != NULL);
    CHECK_EQ(m->ndatas, 3);
    CHECK_EQ(m->datas[2].offset.op, OP_GLOBAL_GET);
    module_free(m);
    CHECK(RAW(HDR, 11, 2, 1, 3) == NULL);
    CHECK_CONTAINS(err, "malformed data segment flags");
    CHECK(RAW(HDR, 12, 1, 2, 11, 1, 0) == NULL);
    CHECK_CONTAINS(err, "data count and data section have inconsistent lengths");
    CHECK(RAW(HDR, 12, 1, 1) == NULL);
    CHECK_CONTAINS(err, "data count and data section have inconsistent lengths");
}

TEST(decode_exports_and_names) {
    CHECK(RAW(HDR, 7, 5, 1, 1, 'x', 4, 0) == NULL);
    CHECK_CONTAINS(err, "malformed export kind");
    CHECK(RAW(HDR, 0, 3, 2, 0xC0, 0x80) == NULL);
    CHECK_CONTAINS(err, "malformed UTF-8 encoding");
    /* a broken name section is ignored rather than rejected */
    Module *m = RAW(HDR, 0, 8, 4, 'n', 'a', 'm', 'e', 1, 9, 1);
    CHECK(m != NULL);
    module_free(m);
    /* module name subsection, and a function name for an index out of range */
    m = RAW(HDR, 0, 16, 4, 'n', 'a', 'm', 'e', 0, 3, 2, 'h', 'i', 1, 4, 1, 7, 1, 'z');
    CHECK(m != NULL);
    CHECK_STR(m->name, "hi");
    module_free(m);
}
