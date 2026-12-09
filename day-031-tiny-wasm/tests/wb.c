#include "wb.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/module.h"

void buf_byte(Buf *b, uint8_t v) { buf_bytes(b, &v, 1); }

void buf_bytes(Buf *b, const void *p, size_t n) {
    if (b->n + n > b->cap) {
        b->cap = (b->n + n) * 2 + 16;
        b->d = realloc(b->d, b->cap);
    }
    memcpy(b->d + b->n, p, n);
    b->n += n;
}

void buf_u32(Buf *b, uint32_t v) {
    do {
        uint8_t c = v & 0x7F;
        v >>= 7;
        buf_byte(b, c | (v ? 0x80 : 0));
    } while (v);
}

void buf_s64(Buf *b, int64_t v) {
    for (;;) {
        uint8_t c = v & 0x7F;
        v >>= 7;
        if ((v == 0 && !(c & 0x40)) || (v == -1 && (c & 0x40))) { buf_byte(b, c); return; }
        buf_byte(b, c | 0x80);
    }
}

void buf_name(Buf *b, const char *s) {
    buf_u32(b, (uint32_t)strlen(s));
    buf_bytes(b, s, strlen(s));
}

void buf_free(Buf *b) { free(b->d); memset(b, 0, sizeof *b); }

static uint8_t vt_of(char c) {
    switch (c) {
    case 'i': return VT_I32;
    case 'I': return VT_I64;
    case 'f': return VT_F32;
    case 'F': return VT_F64;
    default: return 0;
    }
}

static const char *vt_word(const char *s, uint8_t *t) {
    if (!strcmp(s, "i32")) *t = VT_I32;
    else if (!strcmp(s, "i64")) *t = VT_I64;
    else if (!strcmp(s, "f32")) *t = VT_F32;
    else if (!strcmp(s, "f64")) *t = VT_F64;
    else return NULL;
    return s;
}

static int find_op(const char *name) {
    for (int i = 0; i < OP_COUNT; i++)
        if (tw_ops[i].known && i < OP_JMP && !strcmp(tw_ops[i].name, name) && i != OP_SELECT_T) return i;
    return -1;
}

static void emit_op(Buf *b, int op) {
    if (op >= OP_FC_BASE) {
        buf_byte(b, 0xFC);
        buf_u32(b, (uint32_t)(op - OP_FC_BASE));
    } else {
        buf_byte(b, (uint8_t)op);
    }
}

bool asm_code(Buf *out, const char *src) {
    char *copy = strdup(src), *save = NULL, *toks[4096], empty[1] = "";
    size_t nt = 0, i = 0;
    for (char *t = strtok_r(copy, " \t\n", &save); t && nt < 4096; t = strtok_r(NULL, " \t\n", &save)) toks[nt++] = t;
#define PEEK() (i < nt ? toks[i] : NULL)
#define TAKE() (i < nt ? toks[i++] : empty)
    bool ok = true;
    while (ok && i < nt) {
        char *tok = TAKE(), *arg;
        if (!strcmp(tok, "select.t")) {
            uint8_t vt;
            buf_byte(out, OP_SELECT_T);
            buf_u32(out, 1);
            arg = TAKE();
            if (!*arg || !vt_word(arg, &vt)) { ok = false; break; }
            buf_byte(out, vt);
            continue;
        }
        if (!strncmp(tok, "raw:", 4)) { /* raw:0xNN emits one byte */
            buf_byte(out, (uint8_t)strtoul(tok + 4, NULL, 0));
            continue;
        }
        int op = find_op(tok);
        if (op < 0) { fprintf(stderr, "asm: unknown op %s\n", tok); ok = false; break; }
        emit_op(out, op);
        switch (tw_ops[op].imm) {
        case IM_NONE: break;
        case IM_BLOCK: {
            uint8_t vt;
            arg = PEEK();
            if (arg && vt_word(arg, &vt)) { buf_byte(out, vt); i++; }
            else if (arg && !strcmp(arg, "type")) { i++; buf_s64(out, atoi(TAKE())); }
            else buf_byte(out, 0x40);
            break;
        }
        case IM_LABEL: case IM_FUNC: case IM_LOCAL: case IM_GLOBAL: case IM_DATA:
            arg = TAKE();
            if (!*arg) { ok = false; break; }
            buf_u32(out, (uint32_t)strtoul(arg, NULL, 0));
            break;
        case IM_BRTABLE: {
            uint32_t labels[64], n = 0;
            while (PEEK() && isdigit((unsigned char)PEEK()[0]) && n < 64) labels[n++] = (uint32_t)atoi(TAKE());
            if (n == 0) { ok = false; break; }
            buf_u32(out, n - 1);
            for (uint32_t k = 0; k < n; k++) buf_u32(out, labels[k]);
            break;
        }
        case IM_CALLIND:
            buf_u32(out, (uint32_t)atoi(TAKE()));
            buf_byte(out, 0);
            break;
        case IM_MEM: {
            uint32_t align = tw_ops[op].align, offset = 0;
            for (const char *pk; (pk = PEEK()) != NULL; i++) {
                if (!strncmp(pk, "offset=", 7)) offset = (uint32_t)strtoul(pk + 7, NULL, 0);
                else if (!strncmp(pk, "align=", 6)) align = (uint32_t)strtoul(pk + 6, NULL, 0);
                else break;
            }
            buf_u32(out, align);
            buf_u32(out, offset);
            break;
        }
        case IM_MEM0: buf_byte(out, 0); break;
        case IM_MEMCOPY: buf_byte(out, 0); buf_byte(out, 0); break;
        case IM_MEMINIT:
            buf_u32(out, (uint32_t)atoi(TAKE()));
            buf_byte(out, 0);
            break;
        case IM_I32: case IM_I64:
            arg = TAKE();
            buf_s64(out, op == OP_I32_CONST ? (int64_t)(int32_t)strtoul(arg, NULL, 0) : (int64_t)strtoull(arg, NULL, 0));
            break;
        case IM_F32: {
            uint32_t bits;
            arg = TAKE();
            if (!strncmp(arg, "bits:", 5)) bits = (uint32_t)strtoul(arg + 5, NULL, 16);
            else { float f = strtof(arg, NULL); memcpy(&bits, &f, 4); }
            buf_bytes(out, &bits, 4);
            break;
        }
        case IM_F64: {
            uint64_t bits;
            arg = TAKE();
            if (!strncmp(arg, "bits:", 5)) bits = strtoull(arg + 5, NULL, 16);
            else { double d = strtod(arg, NULL); memcpy(&bits, &d, 8); }
            buf_bytes(out, &bits, 8);
            break;
        }
        default: ok = false;
        }
    }
#undef PEEK
#undef TAKE
    free(copy);
    return ok;
}

struct WB {
    Buf types, imports, funcs, tables, mems, globals, exports, elems, code, datas, customs, names;
    uint32_t ntypes, nimports, nfuncs, ndefined, ntables, nmems, nglobals, nexports, nelems, ndatas, nnames;
    bool has_start, datacount;
    uint32_t start;
};

WB *wb_new(void) { return calloc(1, sizeof(WB)); }

uint32_t wb_type(WB *w, const char *sig) {
    const char *gt = strchr(sig, '>');
    size_t np = gt ? (size_t)(gt - sig) : strlen(sig);
    const char *res = gt ? gt + 1 : "";
    buf_byte(&w->types, 0x60);
    buf_u32(&w->types, (uint32_t)np);
    for (size_t i = 0; i < np; i++) buf_byte(&w->types, vt_of(sig[i]));
    buf_u32(&w->types, (uint32_t)strlen(res));
    for (size_t i = 0; res[i]; i++) buf_byte(&w->types, vt_of(res[i]));
    return w->ntypes++;
}

uint32_t wb_import_func(WB *w, const char *mod, const char *name, const char *sig) {
    uint32_t t = wb_type(w, sig);
    buf_name(&w->imports, mod);
    buf_name(&w->imports, name);
    buf_byte(&w->imports, EXT_FUNC);
    buf_u32(&w->imports, t);
    w->nimports++;
    return w->nfuncs++;
}

uint32_t wb_func_raw(WB *w, const char *sig, const uint8_t *expr, size_t len) {
    uint32_t t = wb_type(w, sig);
    buf_u32(&w->funcs, t);
    buf_u32(&w->code, (uint32_t)(len + 1));
    buf_u32(&w->code, 0);
    buf_bytes(&w->code, expr, len);
    w->ndefined++;
    return w->nfuncs++;
}

uint32_t wb_func(WB *w, const char *sig, const char *locals, const char *body) {
    uint32_t t = wb_type(w, sig);
    Buf b = {0};
    size_t nl = locals ? strlen(locals) : 0;
    buf_u32(&b, (uint32_t)nl);
    for (size_t i = 0; i < nl; i++) { buf_u32(&b, 1); buf_byte(&b, vt_of(locals[i])); }
    if (!asm_code(&b, body)) fprintf(stderr, "asm failed: %s\n", body);
    buf_byte(&b, OP_END);
    buf_u32(&w->funcs, t);
    buf_u32(&w->code, (uint32_t)b.n);
    buf_bytes(&w->code, b.d, b.n);
    buf_free(&b);
    w->ndefined++;
    return w->nfuncs++;
}

void wb_export(WB *w, const char *name, uint8_t kind, uint32_t idx) {
    buf_name(&w->exports, name);
    buf_byte(&w->exports, kind);
    buf_u32(&w->exports, idx);
    w->nexports++;
}

static void limits(Buf *b, uint32_t min, int64_t max) {
    buf_byte(b, max >= 0 ? 1 : 0);
    buf_u32(b, min);
    if (max >= 0) buf_u32(b, (uint32_t)max);
}

void wb_memory(WB *w, uint32_t min, int64_t max) { limits(&w->mems, min, max); w->nmems++; }

void wb_table(WB *w, uint32_t min, int64_t max) {
    buf_byte(&w->tables, VT_FUNCREF);
    limits(&w->tables, min, max);
    w->ntables++;
}

uint32_t wb_global(WB *w, uint8_t type, bool mut, uint64_t init) {
    buf_byte(&w->globals, type);
    buf_byte(&w->globals, mut);
    switch (type) {
    case VT_I32: buf_byte(&w->globals, OP_I32_CONST); buf_s64(&w->globals, (int32_t)init); break;
    case VT_I64: buf_byte(&w->globals, OP_I64_CONST); buf_s64(&w->globals, (int64_t)init); break;
    case VT_F32: buf_byte(&w->globals, OP_F32_CONST); buf_bytes(&w->globals, &init, 4); break;
    default: buf_byte(&w->globals, OP_F64_CONST); buf_bytes(&w->globals, &init, 8); break;
    }
    buf_byte(&w->globals, OP_END);
    return w->nglobals++;
}

void wb_data(WB *w, uint32_t offset, const void *data, size_t len) {
    buf_u32(&w->datas, 0);
    buf_byte(&w->datas, OP_I32_CONST);
    buf_s64(&w->datas, (int32_t)offset);
    buf_byte(&w->datas, OP_END);
    buf_u32(&w->datas, (uint32_t)len);
    buf_bytes(&w->datas, data, len);
    w->ndatas++;
}

void wb_data_passive(WB *w, const void *data, size_t len) {
    buf_u32(&w->datas, 1);
    buf_u32(&w->datas, (uint32_t)len);
    buf_bytes(&w->datas, data, len);
    w->ndatas++;
}

void wb_elem(WB *w, uint32_t offset, const uint32_t *funcs, size_t n) {
    buf_u32(&w->elems, 0);
    buf_byte(&w->elems, OP_I32_CONST);
    buf_s64(&w->elems, (int32_t)offset);
    buf_byte(&w->elems, OP_END);
    buf_u32(&w->elems, (uint32_t)n);
    for (size_t i = 0; i < n; i++) buf_u32(&w->elems, funcs[i]);
    w->nelems++;
}

void wb_start(WB *w, uint32_t func) { w->has_start = true; w->start = func; }
void wb_datacount(WB *w) { w->datacount = true; }

void wb_custom(WB *w, const char *name, const void *data, size_t len) {
    Buf b = {0};
    buf_name(&b, name);
    buf_bytes(&b, data, len);
    buf_byte(&w->customs, 0);
    buf_u32(&w->customs, (uint32_t)b.n);
    buf_bytes(&w->customs, b.d, b.n);
    buf_free(&b);
}

void wb_func_name(WB *w, uint32_t idx, const char *name) {
    buf_u32(&w->names, idx);
    buf_name(&w->names, name);
    w->nnames++;
}

static void section(Buf *out, uint8_t id, uint32_t count, const Buf *body) {
    Buf b = {0};
    buf_u32(&b, count);
    buf_bytes(&b, body->d, body->n);
    buf_byte(out, id);
    buf_u32(out, (uint32_t)b.n);
    buf_bytes(out, b.d, b.n);
    buf_free(&b);
}

uint8_t *wb_finish(WB *w, size_t *len) {
    Buf out = {0};
    buf_bytes(&out, "\0asm\1\0\0\0", 8);
    if (w->ntypes) section(&out, 1, w->ntypes, &w->types);
    if (w->nimports) section(&out, 2, w->nimports, &w->imports);
    if (w->ndefined) section(&out, 3, w->ndefined, &w->funcs);
    if (w->ntables) section(&out, 4, w->ntables, &w->tables);
    if (w->nmems) section(&out, 5, w->nmems, &w->mems);
    if (w->nglobals) section(&out, 6, w->nglobals, &w->globals);
    if (w->nexports) section(&out, 7, w->nexports, &w->exports);
    if (w->has_start) {
        Buf b = {0};
        buf_u32(&b, w->start);
        buf_byte(&out, 8);
        buf_u32(&out, (uint32_t)b.n);
        buf_bytes(&out, b.d, b.n);
        buf_free(&b);
    }
    if (w->nelems) section(&out, 9, w->nelems, &w->elems);
    if (w->datacount) {
        Buf b = {0};
        buf_u32(&b, w->ndatas);
        buf_byte(&out, 12);
        buf_u32(&out, (uint32_t)b.n);
        buf_bytes(&out, b.d, b.n);
        buf_free(&b);
    }
    if (w->ndefined) section(&out, 10, w->ndefined, &w->code);
    if (w->ndatas) section(&out, 11, w->ndatas, &w->datas);
    if (w->nnames) {
        Buf sub = {0}, names = {0};
        buf_u32(&sub, w->nnames);
        buf_bytes(&sub, w->names.d, w->names.n);
        buf_byte(&names, 1);
        buf_u32(&names, (uint32_t)sub.n);
        buf_bytes(&names, sub.d, sub.n);
        wb_custom(w, "name", names.d, names.n);
        buf_free(&sub);
        buf_free(&names);
    }
    if (w->customs.n) buf_bytes(&out, w->customs.d, w->customs.n);
    Buf *all[] = {&w->types, &w->imports, &w->funcs, &w->tables, &w->mems, &w->globals,
                  &w->exports, &w->elems, &w->code, &w->datas, &w->customs, &w->names};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) buf_free(all[i]);
    free(w);
    *len = out.n;
    return out.d;
}
