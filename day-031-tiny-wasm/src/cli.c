/* The twasm command line: dump, disasm, validate, run and batch.
 * Everything goes through cli_main() with explicit output streams so the
 * tests can drive it without spawning processes. */
#include "cli.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "reader.h"
#include "runtime.h"

/* ---- host functions offered to every module as "env" ---- */

static TrapKind h_print_i32(Instance *I, Val *s, void *ctx) {
    (void)I;
    fprintf(ctx, "%" PRId32, (int32_t)(uint32_t)s[0]);
    return TRAP_NONE;
}
static TrapKind h_print_i64(Instance *I, Val *s, void *ctx) {
    (void)I;
    fprintf(ctx, "%" PRId64, (int64_t)s[0]);
    return TRAP_NONE;
}
static TrapKind h_putchar(Instance *I, Val *s, void *ctx) {
    (void)I;
    fputc((int)(s[0] & 0xFF), ctx);
    return TRAP_NONE;
}
static TrapKind h_print_str(Instance *I, Val *s, void *ctx) {
    uint64_t p = (uint32_t)s[0], n = (uint32_t)s[1];
    if (p + n > I->mem_size) return TRAP_OOB_MEMORY;
    fwrite(I->mem + p, 1, (size_t)n, ctx);
    return TRAP_NONE;
}
static TrapKind h_exit(Instance *I, Val *s, void *ctx) {
    (void)ctx;
    I->exit_code = (int32_t)(uint32_t)s[0];
    return TRAP_EXIT;
}

static size_t env_hosts(HostFunc *h, FILE *out) {
    HostFunc all[] = {
        {"env", "print_i32", "i>", h_print_i32, out},
        {"env", "print_i64", "I>", h_print_i64, out},
        {"env", "putchar", "i>", h_putchar, out},
        {"env", "print_str", "ii>", h_print_str, out},
        {"env", "exit", "i>", h_exit, out},
    };
    memcpy(h, all, sizeof all);
    return sizeof all / sizeof all[0];
}

/* ---- small helpers ---- */

static uint8_t *read_file(const char *path, size_t *len, FILE *err) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(err, "twasm: cannot open %s\n", path); return NULL; }
    size_t cap = 1 << 16, n = 0;
    uint8_t *buf = malloc(cap);
    size_t got;
    while ((got = fread(buf + n, 1, cap - n, f)) > 0) {
        n += got;
        if (n == cap) buf = realloc(buf, cap *= 2);
    }
    fclose(f);
    *len = n;
    return buf;
}

static Module *load(const char *path, FILE *err) {
    size_t len;
    uint8_t *b = read_file(path, &len, err);
    if (!b) return NULL;
    char msg[256];
    Module *m = module_load(b, len, msg, sizeof msg);
    free(b);
    if (!m) fprintf(err, "%s: %s\n", path, msg);
    return m;
}

static void print_types(FILE *out, uint32_t n, const uint8_t *t) {
    fputc('(', out);
    for (uint32_t i = 0; i < n; i++) fprintf(out, i ? " %s" : "%s", valtype_name(t[i]));
    fputc(')', out);
}

static void print_functype(FILE *out, const FuncType *t) {
    print_types(out, t->nparams, t->params);
    fputs(" -> ", out);
    print_types(out, t->nresults, t->results);
}

static void print_const(FILE *out, const ConstExpr *c) {
    switch (c->op) {
    case OP_I32_CONST: fprintf(out, "i32.const %" PRId32, (int32_t)(uint32_t)c->val); break;
    case OP_I64_CONST: fprintf(out, "i64.const %" PRId64, (int64_t)c->val); break;
    case OP_F32_CONST: { float f; uint32_t u = (uint32_t)c->val; memcpy(&f, &u, 4); fprintf(out, "f32.const %.9g", f); break; }
    case OP_F64_CONST: { double d; memcpy(&d, &c->val, 8); fprintf(out, "f64.const %.17g", d); break; }
    case OP_GLOBAL_GET: fprintf(out, "global.get %" PRIu64, c->val); break;
    case 0xD0: fputs("ref.null", out); break;
    case 0xD2: fprintf(out, "ref.func %" PRIu64, c->val); break;
    default: fprintf(out, "op 0x%02x", c->op); break;
    }
}

static const char *kind_name(uint8_t k) {
    static const char *names[] = {"func", "table", "memory", "global"};
    return k < 4 ? names[k] : "?";
}

/* ---- dump ---- */

static int cmd_dump(Module *m, FILE *out) {
    char name[128];
    if (m->name) fprintf(out, "module %s\n", m->name);
    fprintf(out, "%zu bytes, %u sections\n", m->len, m->nsections);
    for (uint32_t i = 0; i < m->nsections; i++) {
        const SectionInfo *s = &m->sections[i];
        fprintf(out, "  %-10s offset 0x%06zx  size %zu", section_name(s->id), s->offset, s->size);
        if (s->custom_name) fprintf(out, "  \"%s\"", s->custom_name);
        fputc('\n', out);
    }
    if (m->ntypes) fprintf(out, "types:\n");
    for (uint32_t i = 0; i < m->ntypes; i++) {
        fprintf(out, "  [%u] ", i);
        print_functype(out, &m->types[i]);
        fputc('\n', out);
    }
    if (m->nimports) fprintf(out, "imports:\n");
    for (uint32_t i = 0; i < m->nimports; i++) {
        const Import *im = &m->imports[i];
        fprintf(out, "  %s.%s %s", im->module, im->name, kind_name(im->kind));
        if (im->kind == EXT_FUNC) { fputc(' ', out); print_functype(out, &m->types[im->type]); }
        fputc('\n', out);
    }
    if (m->nfuncs > m->nfunc_imports) fprintf(out, "functions:\n");
    for (uint32_t i = m->nfunc_imports; i < m->nfuncs; i++) {
        const Func *f = &m->funcs[i];
        fprintf(out, "  [%u] %s ", i, func_display_name(m, i, name, sizeof name));
        print_functype(out, &m->types[f->type]);
        fprintf(out, "  locals %u, %u bytes -> %u ops, stack %u\n", f->nlocals - f->nparams, f->body_len,
                f->ncode, f->max_height);
    }
    if (m->has_table)
        fprintf(out, "table: %s min %u%s%.0u\n", valtype_name(m->table_type), m->table_limits.min,
                m->table_limits.has_max ? " max " : "", m->table_limits.has_max ? m->table_limits.max : 0);
    if (m->has_memory) {
        fprintf(out, "memory: min %u pages", m->mem_limits.min);
        if (m->mem_limits.has_max) fprintf(out, ", max %u", m->mem_limits.max);
        fputc('\n', out);
    }
    if (m->nglobals) fprintf(out, "globals:\n");
    for (uint32_t i = 0; i < m->nglobals; i++) {
        const Global *g = &m->globals[i];
        fprintf(out, "  [%u] %s%s", i, g->mut ? "mut " : "", valtype_name(g->type));
        if (g->imported) fputs(" (imported)", out);
        else { fputs(" = ", out); print_const(out, &g->init); }
        fputc('\n', out);
    }
    if (m->nexports) fprintf(out, "exports:\n");
    for (uint32_t i = 0; i < m->nexports; i++)
        fprintf(out, "  \"%s\" %s %u\n", m->exports[i].name, kind_name(m->exports[i].kind), m->exports[i].index);
    if (m->has_start) fprintf(out, "start: %s\n", func_display_name(m, m->start, name, sizeof name));
    for (uint32_t i = 0; i < m->nelems; i++) {
        static const char *modes[] = {"active", "passive", "declarative"};
        fprintf(out, "elem[%u] %s, %u entries", i, modes[m->elems[i].mode], m->elems[i].count);
        if (m->elems[i].mode == SEG_ACTIVE) { fputs(" at ", out); print_const(out, &m->elems[i].offset); }
        fputc('\n', out);
    }
    for (uint32_t i = 0; i < m->ndatas; i++) {
        fprintf(out, "data[%u] %s, %u bytes", i, m->datas[i].mode == SEG_ACTIVE ? "active" : "passive", m->datas[i].len);
        if (m->datas[i].mode == SEG_ACTIVE) { fputs(" at ", out); print_const(out, &m->datas[i].offset); }
        fputc('\n', out);
    }
    return 0;
}

/* ---- disasm ---- */

static void disasm_source(const Module *m, uint32_t fi, FILE *out) {
    const Func *f = &m->funcs[fi];
    char name[128];
    Reader r;
    rd_init(&r, f->expr, f->expr_len);
    int depth = 1;
    while (!rd_eof(&r)) {
        size_t at = f->body_offset + (size_t)(f->expr - f->body) + rd_offset(&r);
        uint8_t b;
        rd_byte(&r, &b);
        unsigned op = b;
        if (b == 0xFC) { uint32_t sub; rd_u32(&r, &sub); op = OP_FC_BASE + sub; }
        if (op == OP_END || op == OP_ELSE) depth--;
        if (op == OP_END && rd_eof(&r)) break; /* the function's own end */
        fprintf(out, "  %06zx  %*s%s", at, depth * 2, "", tw_ops[op].name);
        uint32_t u, u2;
        switch (tw_ops[op].imm) {
        case IM_BLOCK: {
            int64_t t;
            rd_s33(&r, &t);
            if (t >= 0) fprintf(out, " (type %" PRId64 ")", t);
            else if (t != -64) fprintf(out, " (result %s)", valtype_name((uint8_t)(t & 0x7F)));
            break;
        }
        case IM_LABEL: case IM_LOCAL: case IM_GLOBAL: case IM_DATA:
            rd_u32(&r, &u);
            fprintf(out, " %u", u);
            break;
        case IM_BRTABLE:
            rd_u32(&r, &u);
            for (uint32_t i = 0; i <= u; i++) { rd_u32(&r, &u2); fprintf(out, " %u", u2); }
            break;
        case IM_FUNC:
            rd_u32(&r, &u);
            fprintf(out, " %u <%s>", u, func_display_name(m, u, name, sizeof name));
            break;
        case IM_CALLIND:
            rd_u32(&r, &u);
            rd_byte(&r, &b);
            fprintf(out, " (type %u) ", u);
            print_functype(out, &m->types[u]);
            break;
        case IM_MEM:
            rd_u32(&r, &u);
            rd_u32(&r, &u2);
            if (u2) fprintf(out, " offset=%u", u2);
            if (u != tw_ops[op].align) fprintf(out, " align=%u", 1u << u);
            break;
        case IM_MEM0: rd_byte(&r, &b); break;
        case IM_MEMINIT: rd_u32(&r, &u); rd_byte(&r, &b); fprintf(out, " %u", u); break;
        case IM_MEMCOPY: rd_byte(&r, &b); rd_byte(&r, &b); break;
        case IM_I32: { int32_t x; rd_s32(&r, &x); fprintf(out, " %" PRId32, x); break; }
        case IM_I64: { int64_t x; rd_s64(&r, &x); fprintf(out, " %" PRId64, x); break; }
        case IM_F32: { uint32_t x; float v; rd_f32(&r, &x); memcpy(&v, &x, 4); fprintf(out, " %.9g", v); break; }
        case IM_F64: { uint64_t x; double v; rd_f64(&r, &x); memcpy(&v, &x, 8); fprintf(out, " %.17g", v); break; }
        case IM_SELT:
            rd_u32(&r, &u);
            for (uint32_t i = 0; i < u; i++) { rd_byte(&r, &b); fprintf(out, " %s", valtype_name(b)); }
            break;
        }
        fputc('\n', out);
        if (op == OP_BLOCK || op == OP_LOOP || op == OP_IF || op == OP_ELSE) depth++;
    }
}

static void disasm_compiled(const Module *m, uint32_t fi, FILE *out) {
    const Func *f = &m->funcs[fi];
    char name[128];
    for (uint32_t pc = 0; pc < f->ncode; pc++) {
        const Ins *in = &f->code[pc];
        fprintf(out, "  %04u  %-20s", pc, tw_ops[in->op].name);
        switch (in->op) {
        case OP_JMP: case OP_JMP_IF: case OP_BR_UNLESS:
            fprintf(out, " -> %u", in->a);
            break;
        case OP_BR_ADJ: case OP_BR_IF_ADJ:
            fprintf(out, " -> %u  keep %u at height %" PRIu64, in->a, in->n, in->b);
            break;
        case OP_BR_TABLE_ADJ:
            for (uint64_t i = 0; i < in->b; i++) {
                const BrEntry *e = &f->brtab[in->a + i];
                fprintf(out, " %u/%u/%u", e->pc, e->arity, e->height);
            }
            fputs("  (pc/keep/height)", out);
            break;
        case OP_RETURN: fprintf(out, " %u values", in->n); break;
        case OP_CALL: fprintf(out, " %u <%s>", in->a, func_display_name(m, in->a, name, sizeof name)); break;
        case OP_CALL_INDIRECT: fprintf(out, " (type %u)", in->a); break;
        case OP_I32_CONST: fprintf(out, " %" PRId32, (int32_t)(uint32_t)in->b); break;
        case OP_I64_CONST: fprintf(out, " %" PRId64, (int64_t)in->b); break;
        case OP_F32_CONST: case OP_F64_CONST: fprintf(out, " bits 0x%" PRIx64, in->b); break;
        case OP_LOCAL_GET: case OP_LOCAL_SET: case OP_LOCAL_TEE: case OP_GLOBAL_GET: case OP_GLOBAL_SET:
        case OP_MEMORY_INIT: case OP_DATA_DROP:
            fprintf(out, " %u", in->a);
            break;
        default:
            if (tw_ops[in->op].imm == IM_MEM && in->b) fprintf(out, " offset=%" PRIu64, in->b);
            break;
        }
        fputc('\n', out);
    }
}

static int cmd_disasm(Module *m, const char *only, bool compiled, FILE *out, FILE *err) {
    char name[128];
    bool any = false;
    for (uint32_t i = m->nfunc_imports; i < m->nfuncs; i++) {
        const char *nm = func_display_name(m, i, name, sizeof name);
        if (only && strcmp(only, nm) != 0) continue;
        any = true;
        const Func *f = &m->funcs[i];
        fprintf(out, "func[%u] %s ", i, nm);
        print_functype(out, &m->types[f->type]);
        fputc('\n', out);
        if (f->nlocals > f->nparams) {
            fputs("  locals", out);
            for (uint32_t k = f->nparams; k < f->nlocals; k++) fprintf(out, " %s", valtype_name(f->local_types[k]));
            fputc('\n', out);
        }
        if (compiled) disasm_compiled(m, i, out);
        else disasm_source(m, i, out);
    }
    if (only && !any) { fprintf(err, "twasm: no function named %s\n", only); return 2; }
    return 0;
}

/* ---- values ---- */

static bool parse_value(const char *s, uint8_t type, Val *out) {
    char *end;
    switch (type) {
    case VT_I32: case VT_I64: {
        Val v = s[0] == '-' ? (Val)strtoll(s, &end, 0) : (Val)strtoull(s, &end, 0);
        if (type == VT_I32) v = (uint32_t)v;
        *out = v;
        break;
    }
    case VT_F32: { float f = strtof(s, &end); uint32_t u; memcpy(&u, &f, 4); *out = u; break; }
    case VT_F64: { double d = strtod(s, &end); memcpy(out, &d, 8); break; }
    default: return false;
    }
    return *s && !*end;
}

static void print_value(FILE *out, uint8_t type, Val v) {
    switch (type) {
    case VT_I32: fprintf(out, "%" PRId32, (int32_t)(uint32_t)v); break;
    case VT_I64: fprintf(out, "%" PRId64, (int64_t)v); break;
    case VT_F32: { float f; uint32_t u = (uint32_t)v; memcpy(&f, &u, 4); fprintf(out, "%.9g", f); break; }
    case VT_F64: { double d; memcpy(&d, &v, 8); fprintf(out, "%.17g", d); break; }
    }
}

/* Raw bit patterns for the oracle comparison. A NaN prints as "nan" because
 * engines are free to pick the payload of an arithmetic NaN. */
static void print_bits(FILE *out, uint8_t type, Val v) {
    if (type == VT_F32 && (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu)) { fputs("nan", out); return; }
    if (type == VT_F64 && (v & 0x7FF0000000000000ull) == 0x7FF0000000000000ull && (v & 0xFFFFFFFFFFFFFull)) {
        fputs("nan", out);
        return;
    }
    fprintf(out, "%" PRIu64, type == VT_I32 || type == VT_F32 ? (uint32_t)v : v);
}

const char *trap_short_name(TrapKind k) {
    static const char *names[TRAP_COUNT] = {
        [TRAP_NONE] = "none", [TRAP_UNREACHABLE] = "unreachable", [TRAP_DIV_ZERO] = "div_zero",
        [TRAP_INT_OVERFLOW] = "int_overflow", [TRAP_INVALID_CONV] = "invalid_conv",
        [TRAP_OOB_MEMORY] = "oob_memory", [TRAP_OOB_TABLE] = "oob_table",
        [TRAP_UNDEFINED_ELEMENT] = "undefined_element", [TRAP_UNINIT_ELEMENT] = "uninit_element",
        [TRAP_INDIRECT_MISMATCH] = "indirect_mismatch", [TRAP_STACK_EXHAUSTED] = "stack",
        [TRAP_HOST] = "host", [TRAP_EXIT] = "exit",
    };
    return k < TRAP_COUNT ? names[k] : "unknown";
}

/* ---- run ---- */

typedef struct {
    const char *invoke;
    Dispatch dispatch;
    bool trace, profile, stats;
    uint32_t stack_slots, max_frames;
} RunOpts;

static void print_profile(const Instance *I, FILE *out) {
    const Module *m = I->m;
    uint32_t *idx = malloc(sizeof(uint32_t) * (m->nfuncs + 1));
    uint32_t n = 0;
    for (uint32_t i = 0; i < m->nfuncs; i++) if (I->fn_steps[i] || I->fn_calls[i]) idx[n++] = i;
    /* insertion sort by instruction count, busiest first */
    for (uint32_t a = 1; a < n; a++) {
        uint32_t x = idx[a], b = a;
        for (; b > 0 && I->fn_steps[idx[b - 1]] < I->fn_steps[x]; b--) idx[b] = idx[b - 1];
        idx[b] = x;
    }
    char name[128];
    fprintf(out, "profile: %" PRIu64 " instructions\n", I->steps);
    fprintf(out, "  %14s %6s %12s  function\n", "instructions", "share", "calls");
    for (uint32_t k = 0; k < n && k < 20; k++) {
        uint32_t i = idx[k];
        fprintf(out, "  %14" PRIu64 " %5.1f%% %12" PRIu64 "  %s\n", I->fn_steps[i],
                I->steps ? 100.0 * (double)I->fn_steps[i] / (double)I->steps : 0.0, I->fn_calls[i],
                func_display_name(m, i, name, sizeof name));
    }
    free(idx);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int cmd_run(Module *m, const RunOpts *o, int argc, char **argv, FILE *out, FILE *err) {
    const char *fname = o->invoke ? o->invoke : "_start";
    int64_t fi = module_find_export(m, fname, EXT_FUNC);
    if (fi < 0 && !o->invoke) {
        /* a module with only a start function is fine: instantiating runs it */
        if (!m->has_start) { fprintf(err, "twasm: no _start export (use --invoke NAME)\n"); return 2; }
    } else if (fi < 0) {
        fprintf(err, "twasm: no exported function %s\n", fname);
        return 2;
    }
    const FuncType *t = fi >= 0 ? &m->types[m->funcs[fi].type] : NULL;
    if (t && (uint32_t)argc != t->nparams) {
        fprintf(err, "twasm: %s takes %u arguments, got %d\n", fname, t->nparams, argc);
        return 2;
    }
    Val *args = calloc((t ? t->nparams : 0) + 1, sizeof(Val));
    for (int i = 0; i < argc; i++) {
        if (!parse_value(argv[i], t->params[i], &args[i])) {
            fprintf(err, "twasm: bad %s argument: %s\n", valtype_name(t->params[i]), argv[i]);
            free(args);
            return 2;
        }
    }
    HostFunc hosts[8];
    size_t nh = env_hosts(hosts, out);
    RunConfig cfg = {.dispatch = o->dispatch, .stack_slots = o->stack_slots, .max_frames = o->max_frames};
    if (o->trace || o->profile) cfg.dispatch = DISPATCH_TRACE;
    if (o->trace) cfg.trace = err;
    char msg[256];
    double t0 = now_ms();
    Instance *I = instance_new(m, hosts, nh, &cfg, msg, sizeof msg);
    if (!I) {
        free(args);
        fflush(out);
        /* exit() inside the start function is a normal way to finish */
        if (strstr(msg, "start function trapped: exit")) return 0;
        fprintf(err, "twasm: %s\n", msg);
        return 1;
    }
    TrapKind trap = TRAP_NONE;
    Val results[16] = {0};
    Val *res = t && t->nresults > 16 ? calloc(t->nresults, sizeof(Val)) : results;
    if (fi >= 0) trap = instance_call(I, (uint32_t)fi, args, res);
    double t1 = now_ms();
    fflush(out);
    int rc = 0;
    if (trap == TRAP_EXIT) {
        rc = I->exit_code;
    } else if (trap) {
        char bt[4096];
        format_backtrace(I, bt, sizeof bt);
        fprintf(err, "trap: %s\n%s", trap_message(trap), bt);
        rc = 1;
    } else if (t) {
        for (uint32_t i = 0; i < t->nresults; i++) {
            print_value(out, t->results[i], res[i]);
            fputc(i + 1 < t->nresults ? ' ' : '\n', out);
        }
    }
    if (o->profile) print_profile(I, err);
    if (o->stats) {
        fprintf(err, "time: %.1f ms", t1 - t0);
        if (cfg.dispatch == DISPATCH_TRACE)
            fprintf(err, ", %" PRIu64 " instructions, %.1f M/s", I->steps,
                    t1 > t0 ? (double)I->steps / ((t1 - t0) * 1e3) : 0.0);
        fprintf(err, ", memory %u pages\n", I->mem_pages);
    }
    if (res != results) free(res);
    free(args);
    instance_free(I);
    return rc;
}

/* ---- batch: one call per stdin line, for the oracle ---- */

static int cmd_batch(Module *m, FILE *in, FILE *out, FILE *err) {
    HostFunc hosts[8];
    size_t nh = env_hosts(hosts, err);
    RunConfig cfg = {.max_frames = 10000};
    char msg[256];
    Instance *I = instance_new(m, hosts, nh, &cfg, msg, sizeof msg);
    if (!I) { fprintf(err, "twasm: %s\n", msg); return 1; }
    char line[4096];
    int rc = 0;
    while (fgets(line, sizeof line, in)) {
        char *save = NULL, *tok = strtok_r(line, " \t\r\n", &save);
        if (!tok) continue;
        int64_t fi = module_find_export(m, tok, EXT_FUNC);
        if (fi < 0) { fprintf(out, "error no export %s\n", tok); rc = 1; continue; }
        const FuncType *t = &m->types[m->funcs[fi].type];
        Val args[64] = {0}, res[64] = {0};
        uint32_t n = 0;
        bool ok = t->nparams <= 64 && t->nresults <= 64;
        while (ok && (tok = strtok_r(NULL, " \t\r\n", &save))) {
            char *end;
            if (n >= t->nparams) { ok = false; break; }
            args[n++] = tok[0] == '-' ? (Val)strtoll(tok, &end, 0) : (Val)strtoull(tok, &end, 0);
            if (*end) ok = false;
        }
        if (!ok || n != t->nparams) { fprintf(out, "error bad arguments\n"); rc = 1; continue; }
        for (uint32_t i = 0; i < n; i++)
            if (t->params[i] == VT_I32 || t->params[i] == VT_F32) args[i] = (uint32_t)args[i];
        TrapKind trap = instance_call(I, (uint32_t)fi, args, res);
        if (trap) {
            fprintf(out, "trap %s\n", trap_short_name(trap));
            continue;
        }
        fputs("ok", out);
        for (uint32_t i = 0; i < t->nresults; i++) { fputc(' ', out); print_bits(out, t->results[i], res[i]); }
        fputc('\n', out);
    }
    instance_free(I);
    return rc;
}

/* ---- entry point ---- */

static int usage(FILE *err) {
    fputs("usage: twasm dump FILE\n"
          "       twasm disasm [--compiled] [--func NAME] FILE\n"
          "       twasm validate FILE\n"
          "       twasm run [--invoke NAME] [--dispatch goto|switch] [--trace] [--profile]\n"
          "                 [--stats] [--stack SLOTS] [--frames N] FILE [ARGS...]\n"
          "       twasm batch FILE < calls.txt\n",
          err);
    return 2;
}

int cli_main(int argc, char **argv, FILE *in, FILE *out, FILE *err) {
    if (argc < 3) return usage(err);
    const char *cmd = argv[1];
    RunOpts ro = {0};
    const char *only = NULL;
    bool compiled = false;
    int i = 2;
    for (; i < argc && argv[i][0] == '-' && argv[i][1] == '-'; i++) {
        const char *a = argv[i];
        bool has_val = i + 1 < argc;
        if (!strcmp(a, "--compiled")) compiled = true;
        else if (!strcmp(a, "--trace")) ro.trace = true;
        else if (!strcmp(a, "--profile")) ro.profile = true;
        else if (!strcmp(a, "--stats")) ro.stats = true;
        else if (!strcmp(a, "--func") && has_val) only = argv[++i];
        else if (!strcmp(a, "--invoke") && has_val) ro.invoke = argv[++i];
        else if (!strcmp(a, "--stack") && has_val) ro.stack_slots = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(a, "--frames") && has_val) ro.max_frames = (uint32_t)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(a, "--dispatch") && has_val) {
            const char *d = argv[++i];
            if (!strcmp(d, "goto")) ro.dispatch = DISPATCH_GOTO;
            else if (!strcmp(d, "switch")) ro.dispatch = DISPATCH_SWITCH;
            else if (!strcmp(d, "trace")) ro.dispatch = DISPATCH_TRACE;
            else return usage(err);
        } else return usage(err);
    }
    if (i >= argc) return usage(err);
    const char *path = argv[i++];
    bool known = !strcmp(cmd, "dump") || !strcmp(cmd, "disasm") || !strcmp(cmd, "validate") ||
                 !strcmp(cmd, "run") || !strcmp(cmd, "batch");
    if (!known) return usage(err);
    Module *m = load(path, err);
    if (!m) return 1;
    int rc;
    if (!strcmp(cmd, "dump")) rc = cmd_dump(m, out);
    else if (!strcmp(cmd, "disasm")) rc = cmd_disasm(m, only, compiled, out, err);
    else if (!strcmp(cmd, "validate")) { fprintf(out, "%s: valid, %u functions\n", path, m->nfuncs); rc = 0; }
    else if (!strcmp(cmd, "run")) rc = cmd_run(m, &ro, argc - i, argv + i, out, err);
    else rc = cmd_batch(m, in, out, err);
    module_free(m);
    return rc;
}
