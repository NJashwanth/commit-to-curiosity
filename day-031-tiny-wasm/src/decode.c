/* The binary decoder: sections, in order, into a Module. It checks the
 * structure (section order and sizes, vector lengths, LEB128 forms, UTF-8
 * names, index ranges that the format itself bounds) and leaves typing to
 * the validator. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "module.h"
#include "reader.h"

/* Section ids in the order the spec requires (the data count section, id 12,
 * sits between element and code). */
static int section_rank(uint8_t id) {
    static const int rank[13] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10};
    return id <= 12 ? rank[id] : -1;
}

const char *section_name(uint8_t id) {
    static const char *names[13] = {"custom", "type", "import", "function", "table",
                                    "memory", "global", "export", "start", "element",
                                    "code", "data", "datacount"};
    return id <= 12 ? names[id] : "unknown";
}

const char *valtype_name(uint8_t t) {
    switch (t) {
    case VT_I32: return "i32";
    case VT_I64: return "i64";
    case VT_F32: return "f32";
    case VT_F64: return "f64";
    case VT_FUNCREF: return "funcref";
    case VT_EXTERNREF: return "externref";
    default: return "?";
    }
}

static bool read_valtype(Reader *r, uint8_t *out) {
    uint8_t t;
    if (!rd_byte(r, &t)) return false;
    switch (t) {
    case VT_I32: case VT_I64: case VT_F32: case VT_F64:
        *out = t;
        return true;
    case 0x7B:
        return rd_fail(r, "unsupported value type v128 (SIMD)");
    case VT_FUNCREF: case VT_EXTERNREF:
        return rd_fail(r, "unsupported value type %s (reference types)", valtype_name(t));
    default:
        return rd_fail(r, "malformed value type 0x%02x", t);
    }
}

static bool read_reftype(Reader *r, uint8_t *out) {
    uint8_t t;
    if (!rd_byte(r, &t)) return false;
    if (t != VT_FUNCREF && t != VT_EXTERNREF) return rd_fail(r, "malformed reference type 0x%02x", t);
    *out = t;
    return true;
}

static bool read_limits(Reader *r, Limits *l, bool memory) {
    uint8_t flags;
    if (!rd_byte(r, &flags)) return false;
    if (flags > 1) {
        if (memory && (flags == 2 || flags == 3)) return rd_fail(r, "unsupported shared memory (threads)");
        if (memory && flags >= 4) return rd_fail(r, "unsupported 64-bit memory");
        return rd_fail(r, "malformed limits flags 0x%02x", flags);
    }
    l->has_max = flags == 1;
    if (!rd_u32(r, &l->min)) return false;
    if (l->has_max && !rd_u32(r, &l->max)) return false;
    return true;
}

/* A vector count is at most the bytes left, since every element takes one. */
static bool read_count(Reader *r, uint32_t *n) {
    if (!rd_u32(r, n)) return false;
    if (*n > (size_t)(r->end - r->p)) return rd_fail(r, "unexpected end");
    return true;
}

static bool read_const_expr(Reader *r, ConstExpr *e) {
    uint8_t op, end;
    if (!rd_byte(r, &op)) return false;
    e->op = op;
    switch (op) {
    case OP_I32_CONST: { int32_t v; if (!rd_s32(r, &v)) return false; e->val = (uint32_t)v; break; }
    case OP_I64_CONST: { int64_t v; if (!rd_s64(r, &v)) return false; e->val = (uint64_t)v; break; }
    case OP_F32_CONST: { uint32_t v; if (!rd_f32(r, &v)) return false; e->val = v; break; }
    case OP_F64_CONST: { if (!rd_f64(r, &e->val)) return false; break; }
    case OP_GLOBAL_GET: { uint32_t v; if (!rd_u32(r, &v)) return false; e->val = v; break; }
    case 0xD0: { uint8_t t = 0; if (!read_reftype(r, &t)) return false; e->val = t; break; }
    case 0xD2: { uint32_t v; if (!rd_u32(r, &v)) return false; e->val = v; break; }
    default:
        r->p--;
        return rd_fail(r, "constant expression required");
    }
    if (!rd_byte(r, &end)) return false;
    if (end != OP_END) {
        r->p--;
        return rd_fail(r, "constant expression required");
    }
    return true;
}

static Func *add_funcs(Module *m, uint32_t n) {
    Func *f = realloc(m->funcs, sizeof(Func) * ((size_t)m->nfuncs + n));
    if (!f) return NULL;
    m->funcs = f;
    memset(f + m->nfuncs, 0, sizeof(Func) * n);
    m->nfuncs += n;
    return f + m->nfuncs - n;
}

static bool decode_types(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    m->types = calloc(n ? n : 1, sizeof(FuncType));
    for (uint32_t i = 0; i < n; i++) {
        FuncType *t = &m->types[i];
        uint8_t form;
        m->ntypes = i + 1;
        if (!rd_byte(r, &form)) return false;
        if (form != 0x60) return rd_fail(r, "malformed function type 0x%02x", form);
        if (!read_count(r, &t->nparams)) return false;
        t->params = malloc(t->nparams + 1);
        for (uint32_t k = 0; k < t->nparams; k++)
            if (!read_valtype(r, &t->params[k])) return false;
        if (!read_count(r, &t->nresults)) return false;
        t->results = malloc(t->nresults + 1);
        for (uint32_t k = 0; k < t->nresults; k++)
            if (!read_valtype(r, &t->results[k])) return false;
        t->canon = i;
        for (uint32_t j = 0; j < i; j++) {
            FuncType *o = &m->types[j];
            if (o->nparams == t->nparams && o->nresults == t->nresults &&
                memcmp(o->params, t->params, t->nparams) == 0 &&
                memcmp(o->results, t->results, t->nresults) == 0) {
                t->canon = j;
                break;
            }
        }
    }
    return true;
}

static bool check_type(Reader *r, const Module *m, uint32_t idx) {
    if (idx >= m->ntypes) return rd_fail(r, "unknown type %u", idx);
    return true;
}

static bool decode_imports(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    m->imports = calloc(n ? n : 1, sizeof(Import));
    for (uint32_t i = 0; i < n; i++) {
        Import *im = &m->imports[i];
        m->nimports = i + 1;
        if (!rd_name(r, &im->module) || !rd_name(r, &im->name)) return false;
        if (!rd_byte(r, &im->kind)) return false;
        switch (im->kind) {
        case EXT_FUNC: {
            if (!rd_u32(r, &im->type) || !check_type(r, m, im->type)) return false;
            Func *f = add_funcs(m, 1);
            f->imported = true;
            f->import_index = i;
            f->type = im->type;
            f->nparams = m->types[im->type].nparams;
            f->nresults = m->types[im->type].nresults;
            m->nfunc_imports++;
            break;
        }
        case EXT_TABLE:
            if (m->has_table) return rd_fail(r, "multiple tables");
            if (!read_reftype(r, &im->vtype) || !read_limits(r, &im->limits, false)) return false;
            m->has_table = m->table_imported = true;
            m->table_type = im->vtype;
            m->table_limits = im->limits;
            break;
        case EXT_MEMORY:
            if (m->has_memory) return rd_fail(r, "multiple memories");
            if (!read_limits(r, &im->limits, true)) return false;
            m->has_memory = m->memory_imported = true;
            m->mem_limits = im->limits;
            break;
        case EXT_GLOBAL: {
            uint8_t mut;
            if (!read_valtype(r, &im->vtype) || !rd_byte(r, &mut)) return false;
            if (mut > 1) return rd_fail(r, "malformed mutability");
            im->mut = mut;
            Global *g = realloc(m->globals, sizeof(Global) * (m->nglobals + 1));
            m->globals = g;
            g[m->nglobals] = (Global){.type = im->vtype, .mut = mut, .imported = true};
            m->nglobals++;
            m->nglobal_imports++;
            break;
        }
        default:
            return rd_fail(r, "malformed import kind %u", im->kind);
        }
    }
    return true;
}

static bool decode_functions(Reader *r, Module *m, uint32_t *ndecl) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    Func *f = add_funcs(m, n);
    for (uint32_t i = 0; i < n; i++) {
        if (!rd_u32(r, &f[i].type) || !check_type(r, m, f[i].type)) return false;
    }
    *ndecl = n;
    return true;
}

static bool decode_tables(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (m->has_table) return rd_fail(r, "multiple tables");
        if (!read_reftype(r, &m->table_type) || !read_limits(r, &m->table_limits, false)) return false;
        m->has_table = true;
    }
    return true;
}

static bool decode_memories(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (m->has_memory) return rd_fail(r, "multiple memories");
        if (!read_limits(r, &m->mem_limits, true)) return false;
        m->has_memory = true;
    }
    return true;
}

static bool decode_globals(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    Global *g = realloc(m->globals, sizeof(Global) * ((size_t)m->nglobals + n + 1));
    m->globals = g;
    for (uint32_t i = 0; i < n; i++) {
        Global *gl = &g[m->nglobals];
        uint8_t mut;
        memset(gl, 0, sizeof *gl);
        if (!read_valtype(r, &gl->type) || !rd_byte(r, &mut)) return false;
        if (mut > 1) return rd_fail(r, "malformed mutability");
        gl->mut = mut;
        m->nglobals++;
        if (!read_const_expr(r, &gl->init)) return false;
    }
    return true;
}

static bool decode_exports(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    m->exports = calloc(n ? n : 1, sizeof(Export));
    for (uint32_t i = 0; i < n; i++) {
        Export *e = &m->exports[i];
        m->nexports = i + 1;
        if (!rd_name(r, &e->name) || !rd_byte(r, &e->kind) || !rd_u32(r, &e->index)) return false;
        if (e->kind > EXT_GLOBAL) return rd_fail(r, "malformed export kind %u", e->kind);
    }
    return true;
}

static bool decode_elems(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    m->elems = calloc(n ? n : 1, sizeof(ElemSeg));
    for (uint32_t i = 0; i < n; i++) {
        ElemSeg *s = &m->elems[i];
        uint32_t flags;
        m->nelems = i + 1;
        s->reftype = VT_FUNCREF;
        if (!rd_u32(r, &flags)) return false;
        if (flags > 7) return rd_fail(r, "malformed element segment flags %u", flags);
        /* bit 0: passive or declarative, bit 1: explicit table index (active)
         * or declarative (non-active), bit 2: elements are expressions. */
        s->mode = (flags & 1) ? ((flags & 2) ? SEG_DECLARATIVE : SEG_PASSIVE) : SEG_ACTIVE;
        if (s->mode == SEG_ACTIVE) {
            if ((flags & 2) && !rd_u32(r, &s->table)) return false;
            if (!read_const_expr(r, &s->offset)) return false;
        }
        bool exprs = flags & 4;
        if (flags & 3) {
            if (exprs) {
                if (!read_reftype(r, &s->reftype)) return false;
            } else {
                uint8_t kind;
                if (!rd_byte(r, &kind)) return false;
                if (kind != 0) return rd_fail(r, "malformed element kind %u", kind);
            }
        }
        if (!read_count(r, &s->count)) return false;
        s->funcs = malloc(sizeof(uint32_t) * (s->count + 1));
        for (uint32_t k = 0; k < s->count; k++) {
            if (!exprs) {
                if (!rd_u32(r, &s->funcs[k])) return false;
                continue;
            }
            ConstExpr e;
            if (!read_const_expr(r, &e)) return false;
            if (e.op == 0xD2) s->funcs[k] = (uint32_t)e.val;
            else if (e.op == 0xD0) s->funcs[k] = UINT32_MAX;
            else return rd_fail(r, "unsupported element expression 0x%02x", e.op);
        }
    }
    return true;
}

static bool decode_code(Reader *r, Module *m, uint32_t ndecl, uint32_t *ncode) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    if (n != ndecl) return rd_fail(r, "function and code section have inconsistent lengths");
    *ncode = n;
    for (uint32_t i = 0; i < n; i++) {
        Func *f = &m->funcs[m->nfunc_imports + i];
        uint32_t size, ngroups;
        const uint8_t *body;
        if (!rd_u32(r, &size)) return false;
        size_t at = rd_offset(r);
        if (!rd_bytes(r, size, &body)) return false;
        f->body = body;
        f->body_len = size;
        f->body_offset = (size_t)(body - m->bytes);
        Reader br;
        rd_init(&br, body, size);
        br.start = r->start; /* keep offsets module-relative in messages */
        (void)at;
        const FuncType *t = &m->types[f->type];
        if (!read_count(&br, &ngroups)) goto fail;
        uint64_t total = t->nparams;
        const uint8_t *groups = br.p;
        for (uint32_t g = 0; g < ngroups; g++) {
            uint32_t cnt;
            uint8_t vt;
            if (!rd_u32(&br, &cnt) || !read_valtype(&br, &vt)) goto fail;
            total += cnt;
            if (total > TW_MAX_LOCALS) { rd_fail(&br, "too many locals"); goto fail; }
        }
        f->nparams = t->nparams;
        f->nresults = t->nresults;
        f->nlocals = (uint32_t)total;
        f->local_types = malloc(total + 1);
        memcpy(f->local_types, t->params, t->nparams);
        Reader again;
        rd_init(&again, groups, (size_t)(br.p - groups));
        uint32_t at_local = t->nparams;
        for (uint32_t g = 0; g < ngroups; g++) {
            uint32_t cnt;
            uint8_t vt;
            rd_u32(&again, &cnt);
            read_valtype(&again, &vt);
            memset(f->local_types + at_local, vt, cnt);
            at_local += cnt;
        }
        f->expr = br.p;
        f->expr_len = (uint32_t)(br.end - br.p);
        continue;
    fail:
        r->failed = true;
        r->err_offset = br.err_offset;
        memcpy(r->err, br.err, sizeof r->err);
        return false;
    }
    return true;
}

static bool decode_datas(Reader *r, Module *m) {
    uint32_t n;
    if (!read_count(r, &n)) return false;
    if (m->has_datacount && n != m->datacount)
        return rd_fail(r, "data count and data section have inconsistent lengths");
    m->datas = calloc(n ? n : 1, sizeof(DataSeg));
    for (uint32_t i = 0; i < n; i++) {
        DataSeg *d = &m->datas[i];
        uint32_t flags;
        m->ndatas = i + 1;
        if (!rd_u32(r, &flags)) return false;
        if (flags > 2) return rd_fail(r, "malformed data segment flags %u", flags);
        d->mode = flags == 1 ? SEG_PASSIVE : SEG_ACTIVE;
        if (flags == 2 && !rd_u32(r, &d->mem)) return false;
        if (d->mode == SEG_ACTIVE && !read_const_expr(r, &d->offset)) return false;
        if (!rd_u32(r, &d->len) || !rd_bytes(r, d->len, &d->data)) return false;
    }
    return true;
}

/* The "name" custom section. Errors here are ignored, as the spec says
 * custom sections must not affect validity. */
static void decode_names(Reader *r, Module *m) {
    while (!rd_eof(r)) {
        uint8_t id;
        uint32_t size;
        const uint8_t *sub;
        if (!rd_byte(r, &id) || !rd_u32(r, &size) || !rd_bytes(r, size, &sub)) return;
        Reader s;
        rd_init(&s, sub, size);
        if (id == 0) {
            char *name;
            if (rd_name(&s, &name)) { free(m->name); m->name = name; }
        } else if (id == 1) {
            uint32_t n;
            if (!rd_u32(&s, &n)) continue;
            for (uint32_t i = 0; i < n; i++) {
                uint32_t idx;
                char *name;
                if (!rd_u32(&s, &idx) || !rd_name(&s, &name)) break;
                if (idx < m->nfuncs) { free(m->funcs[idx].name); m->funcs[idx].name = name; }
                else free(name);
            }
        }
    }
}

static bool fail_out(char *err, size_t errlen, size_t off, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "offset 0x%zx: %s", off, msg);
    return false;
}

Module *module_decode(const uint8_t *bytes, size_t len, char *err, size_t errlen) {
    Module *m = calloc(1, sizeof *m);
    m->bytes = malloc(len ? len : 1);
    memcpy(m->bytes, bytes, len);
    m->len = len;
    Reader r;
    rd_init(&r, m->bytes, len);
    const uint8_t *magic, *version;
    uint32_t ndecl = 0, ncode = 0;
    bool seen_code = false;
    int last_rank = 0;

    if (len < 4 || memcmp(m->bytes, "\0asm", 4) != 0) {
        rd_fail(&r, "magic header not detected");
        goto error;
    }
    rd_bytes(&r, 4, &magic);
    if (!rd_bytes(&r, 4, &version)) goto error;
    if (memcmp(version, "\1\0\0\0", 4) != 0) {
        r.p -= 4;
        rd_fail(&r, "unknown binary version");
        goto error;
    }
    while (!rd_eof(&r)) {
        uint8_t id;
        uint32_t size;
        const uint8_t *body;
        size_t at = rd_offset(&r);
        if (!rd_byte(&r, &id)) goto error;
        int rank = section_rank(id);
        if (rank < 0) { r.p--; rd_fail(&r, "malformed section id %u", id); goto error; }
        if (!rd_u32(&r, &size)) goto error;
        if (size > (size_t)(r.end - r.p)) { rd_fail(&r, "section size out of bounds"); goto error; }
        rd_bytes(&r, size, &body);
        if (id != 0) {
            if (rank <= last_rank) {
                r.p = body - 1;
                rd_fail(&r, rank == last_rank ? "duplicate %s section" : "%s section out of order",
                        section_name(id));
                goto error;
            }
            last_rank = rank;
        }
        SectionInfo *si = realloc(m->sections, sizeof(SectionInfo) * (m->nsections + 1));
        m->sections = si;
        si[m->nsections] = (SectionInfo){.id = id, .offset = at, .size = size};
        m->nsections++;

        Reader s;
        rd_init(&s, body, size);
        s.start = m->bytes;
        bool ok = true;
        switch (id) {
        case 0: {
            char *name;
            ok = rd_name(&s, &name);
            if (!ok) break;
            si[m->nsections - 1].custom_name = name;
            if (strcmp(name, "name") == 0) decode_names(&s, m);
            s.p = s.end;
            break;
        }
        case 1: ok = decode_types(&s, m); break;
        case 2: ok = decode_imports(&s, m); break;
        case 3: ok = decode_functions(&s, m, &ndecl); break;
        case 4: ok = decode_tables(&s, m); break;
        case 5: ok = decode_memories(&s, m); break;
        case 6: ok = decode_globals(&s, m); break;
        case 7: ok = decode_exports(&s, m); break;
        case 8: ok = rd_u32(&s, &m->start); m->has_start = true; break;
        case 9: ok = decode_elems(&s, m); break;
        case 10: ok = decode_code(&s, m, ndecl, &ncode); seen_code = true; break;
        case 11: ok = decode_datas(&s, m); break;
        case 12: ok = rd_u32(&s, &m->datacount); m->has_datacount = true; break;
        }
        if (!ok) {
            r = s;
            goto error;
        }
        if (s.p != s.end) {
            rd_fail(&s, "section size mismatch");
            r = s;
            goto error;
        }
    }
    if (!seen_code && ndecl != 0) {
        rd_fail(&r, "function and code section have inconsistent lengths");
        goto error;
    }
    if (m->has_datacount && m->datacount != m->ndatas) {
        rd_fail(&r, "data count and data section have inconsistent lengths");
        goto error;
    }
    return m;

error:
    fail_out(err, errlen, r.err_offset, r.err);
    module_free(m);
    return NULL;
}

int64_t module_find_export(const Module *m, const char *name, uint8_t kind) {
    for (uint32_t i = 0; i < m->nexports; i++)
        if (m->exports[i].kind == kind && strcmp(m->exports[i].name, name) == 0)
            return m->exports[i].index;
    return -1;
}

const char *func_display_name(const Module *m, uint32_t idx, char *buf, size_t n) {
    if (idx < m->nfuncs && m->funcs[idx].name) return m->funcs[idx].name;
    if (idx < m->nfuncs && m->funcs[idx].imported) {
        const Import *im = &m->imports[m->funcs[idx].import_index];
        snprintf(buf, n, "%s.%s", im->module, im->name);
        return buf;
    }
    for (uint32_t i = 0; i < m->nexports; i++)
        if (m->exports[i].kind == EXT_FUNC && m->exports[i].index == idx) return m->exports[i].name;
    snprintf(buf, n, "func[%u]", idx);
    return buf;
}

void module_free(Module *m) {
    if (!m) return;
    for (uint32_t i = 0; i < m->ntypes; i++) { free(m->types[i].params); free(m->types[i].results); }
    free(m->types);
    for (uint32_t i = 0; i < m->nimports; i++) { free(m->imports[i].module); free(m->imports[i].name); }
    free(m->imports);
    for (uint32_t i = 0; i < m->nfuncs; i++) {
        free(m->funcs[i].local_types);
        free(m->funcs[i].code);
        free(m->funcs[i].brtab);
        free(m->funcs[i].name);
    }
    free(m->funcs);
    free(m->globals);
    for (uint32_t i = 0; i < m->nexports; i++) free(m->exports[i].name);
    free(m->exports);
    for (uint32_t i = 0; i < m->nelems; i++) free(m->elems[i].funcs);
    free(m->elems);
    free(m->datas);
    for (uint32_t i = 0; i < m->nsections; i++) free(m->sections[i].custom_name);
    free(m->sections);
    free(m->name);
    free(m->bytes);
    free(m);
}
