/* A decoded WebAssembly module. module_decode() parses the binary format into
 * these structs; module_validate() type-checks every function body and
 * translates it into the compact internal code that the interpreter runs. */
#ifndef TW_MODULE_H
#define TW_MODULE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "opcodes.h"

enum { VT_I32 = 0x7F, VT_I64 = 0x7E, VT_F32 = 0x7D, VT_F64 = 0x7C,
       VT_FUNCREF = 0x70, VT_EXTERNREF = 0x6F };
enum { EXT_FUNC = 0, EXT_TABLE = 1, EXT_MEMORY = 2, EXT_GLOBAL = 3 };
enum { SEG_ACTIVE = 0, SEG_PASSIVE = 1, SEG_DECLARATIVE = 2 };

#define TW_MAX_PAGES 65536u
#define TW_MAX_LOCALS 50000u

typedef struct {
    uint32_t nparams, nresults;
    uint8_t *params, *results;
    uint32_t canon; /* index of the first structurally equal type */
} FuncType;

typedef struct {
    uint32_t min, max;
    bool has_max;
} Limits;

/* A constant expression: one instruction followed by end. op is the opcode
 * (i32.const .. f64.const, global.get, ref.null or ref.func). */
typedef struct {
    uint8_t op;
    uint64_t val;
} ConstExpr;

typedef struct {
    uint8_t type;
    bool mut;
    ConstExpr init;
    bool imported;
} Global;

typedef struct {
    char *module, *name;
    uint8_t kind;
    uint32_t type;      /* EXT_FUNC: type index */
    Limits limits;      /* EXT_TABLE, EXT_MEMORY */
    uint8_t vtype;      /* EXT_GLOBAL value type, EXT_TABLE element type */
    bool mut;           /* EXT_GLOBAL */
} Import;

typedef struct {
    char *name;
    uint8_t kind;
    uint32_t index;
} Export;

/* One translated instruction. For jumps, a is the target pc, n the number of
 * values the branch carries and b the operand stack height (relative to the
 * frame's operand base) that those values land at. */
typedef struct {
    uint16_t op;
    uint16_t n;
    uint32_t a;
    uint64_t b;
} Ins;

typedef struct {
    uint32_t pc, height, arity;
} BrEntry;

typedef struct {
    uint32_t type;
    bool imported;
    uint32_t import_index;
    uint32_t nparams, nresults, nlocals; /* nlocals counts the params too */
    uint8_t *local_types;
    const uint8_t *body;  /* the code entry: local declarations then the expression */
    uint32_t body_len;
    size_t body_offset;   /* offset of body within the module bytes */
    const uint8_t *expr;  /* the expression itself */
    uint32_t expr_len;
    Ins *code;
    uint32_t ncode;
    BrEntry *brtab;
    uint32_t nbrtab;
    uint32_t max_height;  /* deepest operand stack the body can reach */
    char *name;           /* from the "name" custom section, if any */
} Func;

typedef struct {
    uint8_t mode;
    uint8_t reftype;
    uint32_t table;
    ConstExpr offset;
    uint32_t count;
    uint32_t *funcs; /* function indices, UINT32_MAX for ref.null */
} ElemSeg;

typedef struct {
    uint8_t mode;
    uint32_t mem;
    ConstExpr offset;
    const uint8_t *data;
    uint32_t len;
} DataSeg;

typedef struct {
    uint8_t id;
    size_t offset, size;
    char *custom_name;
} SectionInfo;

typedef struct {
    uint8_t *bytes;
    size_t len;

    FuncType *types;
    uint32_t ntypes;
    Import *imports;
    uint32_t nimports;
    Func *funcs;
    uint32_t nfuncs, nfunc_imports;

    bool has_table, table_imported;
    uint8_t table_type;
    Limits table_limits;

    bool has_memory, memory_imported;
    Limits mem_limits;

    Global *globals;
    uint32_t nglobals, nglobal_imports;
    Export *exports;
    uint32_t nexports;
    bool has_start;
    uint32_t start;
    ElemSeg *elems;
    uint32_t nelems;
    DataSeg *datas;
    uint32_t ndatas;
    bool has_datacount;
    uint32_t datacount;

    char *name;
    SectionInfo *sections;
    uint32_t nsections;
    bool validated;
} Module;

/* Both return NULL/false and write a message such as
 * "offset 0x1f: integer too large" into err on failure. */
Module *module_decode(const uint8_t *bytes, size_t len, char *err, size_t errlen);
bool module_validate(Module *m, char *err, size_t errlen);
Module *module_load(const uint8_t *bytes, size_t len, char *err, size_t errlen);
void module_free(Module *m);

int64_t module_find_export(const Module *m, const char *name, uint8_t kind);
const char *valtype_name(uint8_t t);
const char *section_name(uint8_t id);
const char *func_display_name(const Module *m, uint32_t idx, char *buf, size_t n);

#endif
