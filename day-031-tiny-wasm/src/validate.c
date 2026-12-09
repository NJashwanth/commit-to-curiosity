/* The validator, which is also the compiler. It follows the algorithm in the
 * spec's appendix: a stack of operand types and a stack of control frames,
 * where code after an unconditional branch is "unreachable" and pops of an
 * empty frame yield an unknown type. While checking, it emits the internal
 * code the interpreter runs:
 *
 *   - block, loop, end and nop disappear;
 *   - every branch becomes a jump to an absolute pc, with the number of
 *     values it carries and the operand stack height those values land at,
 *     both known statically, so the interpreter never searches for an end;
 *   - a branch that leaves nothing extra on the stack becomes a plain JMP or
 *     JMP_IF instead of a BR_ADJ that moves values down;
 *   - if becomes BR_UNLESS to the else arm (or the end), and else becomes a
 *     JMP over it.
 *
 * Forward targets (the end of a block or if) are unknown when the branch is
 * emitted, so each one is recorded as a fixup and patched when its end is
 * reached. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "module.h"
#include "reader.h"

#define UNKNOWN 0

typedef struct {
    uint8_t op; /* OP_BLOCK, OP_LOOP, OP_IF, or 0 for the function body */
    uint32_t nparams, nresults;
    const uint8_t *params, *results;
    uint32_t height;
    bool unreachable, has_else;
    uint32_t start_pc, if_pc, fixup_start;
} Ctrl;

typedef struct {
    uint32_t ctrl, pos;
    bool brtab;
} Fixup;

typedef struct {
    Module *m;
    Func *f;
    Reader r;
    uint8_t *vals;
    uint32_t nvals, capvals;
    Ctrl *ctrls;
    uint32_t nctrls, capctrls;
    Ins *code;
    uint32_t ncode, capcode;
    BrEntry *brtab;
    uint32_t nbrtab, capbrtab;
    Fixup *fix;
    uint32_t nfix, capfix;
    uint32_t max_height;
} V;

static const uint8_t ONE_TYPE[4] = {VT_I32, VT_I64, VT_F32, VT_F64};

#define GROW(arr, n, cap)                                                   \
    do {                                                                    \
        if ((n) >= (cap)) {                                                 \
            (cap) = (cap) ? (cap) * 2 : 64;                                 \
            (arr) = realloc((arr), sizeof(*(arr)) * (cap));                 \
        }                                                                   \
    } while (0)

static bool vfail(V *v, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static bool vfail(V *v, const char *fmt, ...) {
    char msg[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    return rd_fail(&v->r, "%s", msg);
}

static const char *tname(uint8_t t) { return t == UNKNOWN ? "unknown" : valtype_name(t); }

static void push(V *v, uint8_t t) {
    GROW(v->vals, v->nvals, v->capvals);
    v->vals[v->nvals++] = t;
    if (v->nvals > v->max_height) v->max_height = v->nvals;
}

static bool pop_any(V *v, uint8_t *out) {
    *out = UNKNOWN;
    Ctrl *c = &v->ctrls[v->nctrls - 1];
    if (v->nvals == c->height) {
        if (c->unreachable) { *out = UNKNOWN; return true; }
        return vfail(v, "type mismatch: expected a value, but the stack is empty");
    }
    *out = v->vals[--v->nvals];
    return true;
}

static bool pop_expect(V *v, uint8_t expect, uint8_t *got) {
    uint8_t t;
    if (!pop_any(v, &t)) return false;
    if (t != expect && t != UNKNOWN && expect != UNKNOWN)
        return vfail(v, "type mismatch: expected %s, got %s", tname(expect), tname(t));
    if (got) *got = t;
    return true;
}

/* Pops the given types (last one first); the actual types popped are left in
 * out so that a caller can push them back. */
static bool pop_types(V *v, uint32_t n, const uint8_t *types, uint8_t *out) {
    for (uint32_t i = n; i-- > 0;)
        if (!pop_expect(v, types[i], out ? &out[i] : NULL)) return false;
    return true;
}

static void push_types(V *v, uint32_t n, const uint8_t *types) {
    for (uint32_t i = 0; i < n; i++) push(v, types[i]);
}

static uint32_t emit(V *v, uint16_t op, uint16_t n, uint32_t a, uint64_t b) {
    GROW(v->code, v->ncode, v->capcode);
    v->code[v->ncode] = (Ins){op, n, a, b};
    return v->ncode++;
}

static void add_fixup(V *v, uint32_t ctrl, uint32_t pos, bool brtab) {
    GROW(v->fix, v->nfix, v->capfix);
    v->fix[v->nfix++] = (Fixup){ctrl, pos, brtab};
}

static void push_ctrl(V *v, uint8_t op, uint32_t np, const uint8_t *p, uint32_t nr, const uint8_t *r) {
    GROW(v->ctrls, v->nctrls, v->capctrls);
    v->ctrls[v->nctrls++] = (Ctrl){
        .op = op, .nparams = np, .nresults = nr, .params = p, .results = r,
        .height = v->nvals, .start_pc = v->ncode, .if_pc = UINT32_MAX, .fixup_start = v->nfix,
    };
    push_types(v, np, p);
}

static void set_unreachable(V *v) {
    Ctrl *c = &v->ctrls[v->nctrls - 1];
    v->nvals = c->height;
    c->unreachable = true;
}

/* Patches every pending branch to the control frame at index k. */
static void patch_fixups(V *v, uint32_t k, uint32_t pc) {
    uint32_t w = v->ctrls[k].fixup_start;
    for (uint32_t i = v->ctrls[k].fixup_start; i < v->nfix; i++) {
        Fixup fx = v->fix[i];
        if (fx.ctrl != k) { v->fix[w++] = fx; continue; }
        if (fx.brtab) v->brtab[fx.pos].pc = pc;
        else v->code[fx.pos].a = pc;
    }
    v->nfix = w;
}

static void label_types(const Ctrl *c, uint32_t *n, const uint8_t **types) {
    if (c->op == OP_LOOP) { *n = c->nparams; *types = c->params; }
    else { *n = c->nresults; *types = c->results; }
}

static bool read_blocktype(V *v, uint32_t *np, const uint8_t **p, uint32_t *nr, const uint8_t **r) {
    int64_t bt;
    if (!rd_s33(&v->r, &bt)) return false;
    *np = 0;
    *p = NULL;
    if (bt == -64) { *nr = 0; *r = NULL; return true; }
    if (bt >= -4 && bt <= -1) { *nr = 1; *r = &ONE_TYPE[-bt - 1]; return true; }
    if (bt < 0) return vfail(v, "malformed block type");
    if ((uint64_t)bt >= v->m->ntypes) return vfail(v, "unknown type %u", (uint32_t)bt);
    const FuncType *t = &v->m->types[bt];
    *np = t->nparams; *p = t->params;
    *nr = t->nresults; *r = t->results;
    return true;
}

static bool read_label(V *v, uint32_t *l) {
    if (!rd_u32(&v->r, l)) return false;
    if (*l >= v->nctrls) return vfail(v, "unknown label %u", *l);
    return true;
}

/* Target pc of a branch to label l: known for a loop, else a fixup. */
static uint32_t branch_target(V *v, uint32_t l, uint32_t pos, bool brtab) {
    uint32_t k = v->nctrls - 1 - l;
    if (v->ctrls[k].op == OP_LOOP) return v->ctrls[k].start_pc;
    add_fixup(v, k, pos, brtab);
    return 0;
}

static bool read_zero(V *v) {
    uint8_t z;
    if (!rd_byte(&v->r, &z)) return false;
    if (z != 0) return vfail(v, "zero byte expected");
    return true;
}

static bool need_memory(V *v) {
    if (!v->m->has_memory) return vfail(v, "unknown memory 0");
    return true;
}

static bool apply_sig(V *v, const char *sig) {
    const char *gt = strchr(sig, '>');
    for (const char *c = gt - 1; c >= sig; c--) {
        uint8_t t = *c == 'i' ? VT_I32 : *c == 'I' ? VT_I64 : *c == 'f' ? VT_F32 : VT_F64;
        if (!pop_expect(v, t, NULL)) return false;
    }
    for (const char *c = gt + 1; *c; c++)
        push(v, *c == 'i' ? VT_I32 : *c == 'I' ? VT_I64 : *c == 'f' ? VT_F32 : VT_F64);
    return true;
}

static bool check_end(V *v, Ctrl *c) {
    if (!pop_types(v, c->nresults, c->results, NULL)) return false;
    if (v->nvals != c->height) return vfail(v, "type mismatch: values remaining on the stack at end of block");
    return true;
}

static bool validate_body(V *v) {
    Module *m = v->m;
    Func *f = v->f;
    const FuncType *ft = &m->types[f->type];
    push_ctrl(v, 0, 0, NULL, ft->nresults, ft->results);

    for (;;) {
        uint8_t byte;
        uint32_t op, idx;
        if (rd_eof(&v->r)) return vfail(v, "END opcode expected");
        rd_byte(&v->r, &byte);
        op = byte;
        if (byte == 0xFC) {
            uint32_t sub;
            if (!rd_u32(&v->r, &sub)) return false;
            if (sub > 11) return vfail(v, "unsupported instruction 0xfc %u", sub);
            op = OP_FC_BASE + sub;
        } else if (byte == 0xFD) {
            return vfail(v, "unsupported instruction 0xfd (SIMD)");
        } else if (byte >= 0xD0 && byte <= 0xD2) {
            return vfail(v, "unsupported instruction 0x%02x (reference types)", byte);
        } else if (byte >= OP_FC_BASE || !tw_ops[byte].known) {
            return vfail(v, "illegal opcode 0x%02x", byte);
        }
        Ctrl *top = &v->ctrls[v->nctrls - 1];

        switch (op) {
        case OP_UNREACHABLE:
            emit(v, OP_UNREACHABLE, 0, 0, 0);
            set_unreachable(v);
            break;
        case OP_NOP:
            break;
        case OP_BLOCK: case OP_LOOP: case OP_IF: {
            uint32_t np = 0, nr = 0;
            const uint8_t *p = NULL, *r = NULL;
            if (!read_blocktype(v, &np, &p, &nr, &r)) return false;
            if (op == OP_IF && !pop_expect(v, VT_I32, NULL)) return false;
            if (!pop_types(v, np, p, NULL)) return false;
            push_ctrl(v, (uint8_t)op, np, p, nr, r);
            if (op == OP_IF) v->ctrls[v->nctrls - 1].if_pc = emit(v, OP_BR_UNLESS, 0, 0, 0);
            break;
        }
        case OP_ELSE: {
            if (top->op != OP_IF || top->has_else) return vfail(v, "else without matching if");
            if (!check_end(v, top)) return false;
            uint32_t j = emit(v, OP_JMP, 0, 0, 0);
            add_fixup(v, v->nctrls - 1, j, false);
            v->code[top->if_pc].a = v->ncode;
            top->has_else = true;
            top->unreachable = false;
            v->nvals = top->height;
            push_types(v, top->nparams, top->params);
            break;
        }
        case OP_END: {
            if (!check_end(v, top)) return false;
            if (top->op == OP_IF && !top->has_else) {
                if (top->nparams != top->nresults || (top->nparams && memcmp(top->params, top->results, top->nparams) != 0))
                    return vfail(v, "type mismatch: if without else must leave its parameters unchanged");
                v->code[top->if_pc].a = v->ncode;
            }
            patch_fixups(v, v->nctrls - 1, v->ncode);
            if (top->op == 0) {
                emit(v, OP_RETURN, (uint16_t)top->nresults, 0, 0);
                v->nctrls--;
                if (!rd_eof(&v->r)) return vfail(v, "operators remaining after end of function");
                return true;
            }
            uint32_t nr = top->nresults;
            const uint8_t *r = top->results;
            v->nctrls--;
            push_types(v, nr, r);
            break;
        }
        case OP_BR: case OP_BR_IF: {
            uint32_t l, n;
            const uint8_t *types;
            if (!read_label(v, &l)) return false;
            if (op == OP_BR_IF && !pop_expect(v, VT_I32, NULL)) return false;
            Ctrl *target = &v->ctrls[v->nctrls - 1 - l];
            label_types(target, &n, &types);
            bool exact = !top->unreachable && v->nvals == target->height + n;
            uint16_t iop = op == OP_BR ? (exact ? OP_JMP : OP_BR_ADJ) : (exact ? OP_JMP_IF : OP_BR_IF_ADJ);
            uint32_t pos = emit(v, iop, (uint16_t)n, 0, target->height);
            v->code[pos].a = branch_target(v, l, pos, false);
            uint8_t got[64];
            uint8_t *buf = n <= 64 ? got : malloc(n);
            if (!pop_types(v, n, types, buf)) { if (buf != got) free(buf); return false; }
            if (op == OP_BR) set_unreachable(v);
            else push_types(v, n, buf);
            if (buf != got) free(buf);
            break;
        }
        case OP_BR_TABLE: {
            uint32_t count, n0, n;
            const uint8_t *dtypes, *types;
            if (!rd_u32(&v->r, &count)) return false;
            if (count > (size_t)(v->r.end - v->r.p)) return vfail(v, "unexpected end");
            uint32_t *labels = malloc(sizeof(uint32_t) * ((size_t)count + 1));
            bool ok = true;
            for (uint32_t i = 0; ok && i <= count; i++) ok = read_label(v, &labels[i]);
            ok = ok && pop_expect(v, VT_I32, NULL);
            if (!ok) { free(labels); return false; }
            label_types(&v->ctrls[v->nctrls - 1 - labels[count]], &n0, &dtypes);
            uint8_t *buf = malloc(n0 + 1);
            /* Every label must take the same number of values, and the
             * stack must match each label's types. */
            for (uint32_t i = 0; ok && i < count; i++) {
                label_types(&v->ctrls[v->nctrls - 1 - labels[i]], &n, &types);
                if (n != n0) ok = vfail(v, "type mismatch: br_table labels have inconsistent arity");
                else if ((ok = pop_types(v, n, types, buf))) push_types(v, n, buf);
            }
            ok = ok && pop_types(v, n0, dtypes, NULL);
            free(buf);
            if (!ok) { free(labels); return false; }
            emit(v, OP_BR_TABLE_ADJ, 0, v->nbrtab, count);
            for (uint32_t i = 0; i <= count; i++) {
                const Ctrl *t = &v->ctrls[v->nctrls - 1 - labels[i]];
                GROW(v->brtab, v->nbrtab, v->capbrtab);
                v->brtab[v->nbrtab] = (BrEntry){0, t->height, n0};
                v->brtab[v->nbrtab].pc = branch_target(v, labels[i], v->nbrtab, true);
                v->nbrtab++;
            }
            free(labels);
            set_unreachable(v);
            break;
        }
        case OP_RETURN: {
            if (!pop_types(v, ft->nresults, ft->results, NULL)) return false;
            emit(v, OP_RETURN, (uint16_t)ft->nresults, 0, 0);
            set_unreachable(v);
            break;
        }
        case OP_CALL: {
            if (!rd_u32(&v->r, &idx)) return false;
            if (idx >= m->nfuncs) return vfail(v, "unknown function %u", idx);
            const FuncType *t = &m->types[m->funcs[idx].type];
            if (!pop_types(v, t->nparams, t->params, NULL)) return false;
            push_types(v, t->nresults, t->results);
            emit(v, OP_CALL, 0, idx, 0);
            break;
        }
        case OP_CALL_INDIRECT: {
            uint32_t table;
            if (!rd_u32(&v->r, &idx) || !rd_u32(&v->r, &table)) return false;
            if (idx >= m->ntypes) return vfail(v, "unknown type %u", idx);
            if (table != 0 || !m->has_table) return vfail(v, "unknown table %u", table);
            const FuncType *t = &m->types[idx];
            if (!pop_expect(v, VT_I32, NULL)) return false;
            if (!pop_types(v, t->nparams, t->params, NULL)) return false;
            push_types(v, t->nresults, t->results);
            emit(v, OP_CALL_INDIRECT, 0, idx, 0);
            break;
        }
        case OP_DROP: {
            uint8_t t;
            if (!pop_any(v, &t)) return false;
            emit(v, OP_DROP, 0, 0, 0);
            break;
        }
        case OP_SELECT: case OP_SELECT_T: {
            uint8_t want = UNKNOWN, t1, t2;
            if (op == OP_SELECT_T) {
                uint32_t n;
                if (!rd_u32(&v->r, &n)) return false;
                if (n != 1) return vfail(v, "invalid result arity");
                if (!rd_byte(&v->r, &want)) return false;
                if (want != VT_I32 && want != VT_I64 && want != VT_F32 && want != VT_F64)
                    return vfail(v, "unsupported select type 0x%02x", want);
            }
            if (!pop_expect(v, VT_I32, NULL)) return false;
            if (!pop_expect(v, want, &t1) || !pop_expect(v, want, &t2)) return false;
            if (t1 != t2 && t1 != UNKNOWN && t2 != UNKNOWN)
                return vfail(v, "type mismatch: select operands are %s and %s", tname(t2), tname(t1));
            push(v, want != UNKNOWN ? want : t1 != UNKNOWN ? t1 : t2);
            emit(v, OP_SELECT, 0, 0, 0);
            break;
        }
        case OP_LOCAL_GET: case OP_LOCAL_SET: case OP_LOCAL_TEE: {
            if (!rd_u32(&v->r, &idx)) return false;
            if (idx >= f->nlocals) return vfail(v, "unknown local %u", idx);
            uint8_t t = f->local_types[idx];
            if (op != OP_LOCAL_GET && !pop_expect(v, t, NULL)) return false;
            if (op != OP_LOCAL_SET) push(v, t);
            emit(v, (uint16_t)op, 0, idx, 0);
            break;
        }
        case OP_GLOBAL_GET: case OP_GLOBAL_SET: {
            if (!rd_u32(&v->r, &idx)) return false;
            if (idx >= m->nglobals) return vfail(v, "unknown global %u", idx);
            const Global *g = &m->globals[idx];
            if (op == OP_GLOBAL_SET) {
                if (!g->mut) return vfail(v, "global is immutable");
                if (!pop_expect(v, g->type, NULL)) return false;
            } else {
                push(v, g->type);
            }
            emit(v, (uint16_t)op, 0, idx, 0);
            break;
        }
        case OP_I32_CONST: { int32_t x; if (!rd_s32(&v->r, &x)) return false; push(v, VT_I32); emit(v, OP_I32_CONST, 0, 0, (uint32_t)x); break; }
        case OP_I64_CONST: { int64_t x; if (!rd_s64(&v->r, &x)) return false; push(v, VT_I64); emit(v, OP_I64_CONST, 0, 0, (uint64_t)x); break; }
        case OP_F32_CONST: { uint32_t x; if (!rd_f32(&v->r, &x)) return false; push(v, VT_F32); emit(v, OP_F32_CONST, 0, 0, x); break; }
        case OP_F64_CONST: { uint64_t x; if (!rd_f64(&v->r, &x)) return false; push(v, VT_F64); emit(v, OP_F64_CONST, 0, 0, x); break; }
        case OP_MEMORY_SIZE: case OP_MEMORY_GROW: case OP_MEMORY_FILL:
            if (!read_zero(v) || !need_memory(v) || !apply_sig(v, tw_ops[op].sig)) return false;
            emit(v, (uint16_t)op, 0, 0, 0);
            break;
        case OP_MEMORY_COPY:
            if (!read_zero(v) || !read_zero(v) || !need_memory(v) || !apply_sig(v, tw_ops[op].sig)) return false;
            emit(v, OP_MEMORY_COPY, 0, 0, 0);
            break;
        case OP_MEMORY_INIT: case OP_DATA_DROP:
            if (!rd_u32(&v->r, &idx)) return false;
            if (op == OP_MEMORY_INIT && (!read_zero(v) || !need_memory(v))) return false;
            if (!m->has_datacount) return vfail(v, "data count section required");
            if (idx >= m->datacount) return vfail(v, "unknown data segment %u", idx);
            if (op == OP_MEMORY_INIT && !apply_sig(v, tw_ops[op].sig)) return false;
            emit(v, (uint16_t)op, 0, idx, 0);
            break;
        default:
            if (tw_ops[op].imm == IM_MEM) {
                uint32_t align, offset;
                if (!rd_u32(&v->r, &align) || !rd_u32(&v->r, &offset)) return false;
                if (!need_memory(v)) return false;
                if (align > tw_ops[op].align) return vfail(v, "alignment must not be larger than natural");
                if (!apply_sig(v, tw_ops[op].sig)) return false;
                emit(v, (uint16_t)op, 0, align, offset);
            } else {
                if (!apply_sig(v, tw_ops[op].sig)) return false;
                emit(v, (uint16_t)op, 0, 0, 0);
            }
            break;
        }
    }
}

static bool validate_func(Module *m, uint32_t idx, char *err, size_t errlen) {
    Func *f = &m->funcs[idx];
    V v = {.m = m, .f = f};
    rd_init(&v.r, f->expr, f->expr_len);
    v.r.start = m->bytes;
    const FuncType *ft = &m->types[f->type];
    bool ok = ft->nresults <= 1000 || vfail(&v, "unsupported: more than 1000 results");
    ok = ok && validate_body(&v);
    if (ok) {
        f->code = v.code;
        f->ncode = v.ncode;
        f->brtab = v.brtab;
        f->nbrtab = v.nbrtab;
        f->max_height = v.max_height;
    } else {
        char buf[64];
        snprintf(err, errlen, "offset 0x%zx: %s (in %s)", v.r.err_offset, v.r.err,
                 func_display_name(m, idx, buf, sizeof buf));
        free(v.code);
        free(v.brtab);
    }
    free(v.vals);
    free(v.ctrls);
    free(v.fix);
    return ok;
}

static bool fail(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static bool fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

static uint8_t const_type(const ConstExpr *e, const Module *m) {
    switch (e->op) {
    case OP_I32_CONST: return VT_I32;
    case OP_I64_CONST: return VT_I64;
    case OP_F32_CONST: return VT_F32;
    case OP_F64_CONST: return VT_F64;
    case OP_GLOBAL_GET: return e->val < m->nglobals ? m->globals[e->val].type : 0;
    default: return VT_FUNCREF;
    }
}

/* Constant expressions may only read imported, immutable globals. */
static bool check_const(const Module *m, const ConstExpr *e, uint8_t want, const char *what,
                        char *err, size_t errlen) {
    if (e->op == OP_GLOBAL_GET) {
        if (e->val >= m->nglobal_imports)
            return fail(err, errlen, "%s: unknown global %u (only imported globals are allowed)", what, (uint32_t)e->val);
        if (m->globals[e->val].mut)
            return fail(err, errlen, "%s: constant expression required (global %u is mutable)", what, (uint32_t)e->val);
    }
    if (e->op == 0xD2 && e->val >= m->nfuncs)
        return fail(err, errlen, "%s: unknown function %u", what, (uint32_t)e->val);
    uint8_t t = const_type(e, m);
    if (t != want)
        return fail(err, errlen, "%s: type mismatch: expected %s, got %s", what, valtype_name(want), valtype_name(t));
    return true;
}

static bool check_limits(const Limits *l, uint32_t cap, const char *what, char *err, size_t errlen) {
    if (l->min > cap || (l->has_max && l->max > cap)) {
        if (cap == TW_MAX_PAGES) return fail(err, errlen, "memory size must be at most 65536 pages (4GiB)");
        return fail(err, errlen, "%s size is too large", what);
    }
    if (l->has_max && l->min > l->max) return fail(err, errlen, "size minimum must not be greater than maximum");
    return true;
}

bool module_validate(Module *m, char *err, size_t errlen) {
    char what[64];
    if (m->validated) return true;
    if (m->has_memory && !check_limits(&m->mem_limits, TW_MAX_PAGES, "memory", err, errlen)) return false;
    if (m->has_table && !check_limits(&m->table_limits, UINT32_MAX, "table", err, errlen)) return false;
    for (uint32_t i = m->nglobal_imports; i < m->nglobals; i++) {
        snprintf(what, sizeof what, "global %u", i);
        if (!check_const(m, &m->globals[i].init, m->globals[i].type, what, err, errlen)) return false;
    }
    for (uint32_t i = 0; i < m->nexports; i++) {
        const Export *e = &m->exports[i];
        uint32_t limit = e->kind == EXT_FUNC ? m->nfuncs : e->kind == EXT_TABLE ? m->has_table
                       : e->kind == EXT_MEMORY ? m->has_memory : m->nglobals;
        static const char *kinds[] = {"function", "table", "memory", "global"};
        if (e->index >= limit) return fail(err, errlen, "export \"%s\": unknown %s %u", e->name, kinds[e->kind], e->index);
        for (uint32_t j = 0; j < i; j++)
            if (strcmp(m->exports[j].name, e->name) == 0) return fail(err, errlen, "duplicate export name \"%s\"", e->name);
    }
    if (m->has_start) {
        if (m->start >= m->nfuncs) return fail(err, errlen, "unknown function %u (start)", m->start);
        const FuncType *t = &m->types[m->funcs[m->start].type];
        if (t->nparams || t->nresults) return fail(err, errlen, "start function must have type [] -> []");
    }
    for (uint32_t i = 0; i < m->nelems; i++) {
        const ElemSeg *s = &m->elems[i];
        snprintf(what, sizeof what, "element segment %u", i);
        if (s->mode == SEG_ACTIVE) {
            if (s->table != 0 || !m->has_table) return fail(err, errlen, "%s: unknown table %u", what, s->table);
            if (!check_const(m, &s->offset, VT_I32, what, err, errlen)) return false;
            if (s->reftype != m->table_type) return fail(err, errlen, "%s: type mismatch with the table", what);
        }
        for (uint32_t k = 0; k < s->count; k++)
            if (s->funcs[k] != UINT32_MAX && s->funcs[k] >= m->nfuncs)
                return fail(err, errlen, "%s: unknown function %u", what, s->funcs[k]);
    }
    for (uint32_t i = 0; i < m->ndatas; i++) {
        const DataSeg *d = &m->datas[i];
        snprintf(what, sizeof what, "data segment %u", i);
        if (d->mode != SEG_ACTIVE) continue;
        if (d->mem != 0 || !m->has_memory) return fail(err, errlen, "%s: unknown memory %u", what, d->mem);
        if (!check_const(m, &d->offset, VT_I32, what, err, errlen)) return false;
    }
    for (uint32_t i = m->nfunc_imports; i < m->nfuncs; i++)
        if (!validate_func(m, i, err, errlen)) return false;
    m->validated = true;
    return true;
}

Module *module_load(const uint8_t *bytes, size_t len, char *err, size_t errlen) {
    Module *m = module_decode(bytes, len, err, errlen);
    if (m && !module_validate(m, err, errlen)) {
        module_free(m);
        return NULL;
    }
    return m;
}
