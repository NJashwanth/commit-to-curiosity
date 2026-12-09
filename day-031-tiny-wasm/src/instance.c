/* Instantiation: link imports, allocate memory, table and globals, apply the
 * active element and data segments (trapping on out-of-bounds ones, as in
 * WebAssembly 2.0), then run the start function. */
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "runtime.h"

#define PAGE 65536u

const char *trap_message(TrapKind k) {
    static const char *msgs[TRAP_COUNT] = {
        [TRAP_NONE] = "no trap",
        [TRAP_UNREACHABLE] = "unreachable",
        [TRAP_DIV_ZERO] = "integer divide by zero",
        [TRAP_INT_OVERFLOW] = "integer overflow",
        [TRAP_INVALID_CONV] = "invalid conversion to integer",
        [TRAP_OOB_MEMORY] = "out of bounds memory access",
        [TRAP_OOB_TABLE] = "out of bounds table access",
        [TRAP_UNDEFINED_ELEMENT] = "undefined element",
        [TRAP_UNINIT_ELEMENT] = "uninitialized element",
        [TRAP_INDIRECT_MISMATCH] = "indirect call type mismatch",
        [TRAP_STACK_EXHAUSTED] = "call stack exhausted",
        [TRAP_HOST] = "host function failed",
        [TRAP_EXIT] = "exit",
    };
    return k < TRAP_COUNT ? msgs[k] : "unknown trap";
}

static uint8_t sig_type(char c) {
    return c == 'i' ? VT_I32 : c == 'I' ? VT_I64 : c == 'f' ? VT_F32 : c == 'F' ? VT_F64 : 0;
}

bool sig_matches(const char *sig, const FuncType *t) {
    const char *gt = strchr(sig, '>');
    if (!gt) return false;
    size_t np = (size_t)(gt - sig), nr = strlen(gt + 1);
    if (np != t->nparams || nr != t->nresults) return false;
    for (size_t i = 0; i < np; i++) if (sig_type(sig[i]) != t->params[i]) return false;
    for (size_t i = 0; i < nr; i++) if (sig_type(gt[1 + i]) != t->results[i]) return false;
    return true;
}

static bool fail(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static bool fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

int64_t memory_grow(Instance *I, uint32_t delta) {
    uint32_t old = I->mem_pages;
    if (delta == 0) return old;
    if ((uint64_t)old + delta > I->mem_max) return -1;
    uint64_t size = (uint64_t)(old + delta) * PAGE;
    uint8_t *mem = realloc(I->mem, size);
    if (!mem) return -1;
    memset(mem + I->mem_size, 0, size - I->mem_size);
    I->mem = mem;
    I->mem_size = size;
    I->mem_pages = old + delta;
    return old;
}

static Val eval_const(const Instance *I, const ConstExpr *e) {
    if (e->op == OP_GLOBAL_GET) return I->globals[e->val];
    return e->val;
}

void instance_free(Instance *I) {
    if (!I) return;
    free(I->mem);
    free(I->table);
    free(I->globals);
    free(I->host);
    free(I->stack);
    free(I->frames);
    free(I->data_dropped);
    free(I->fn_steps);
    free(I->fn_calls);
    free(I);
}

Instance *instance_new(Module *m, const HostFunc *hosts, size_t nhosts, const RunConfig *cfg,
                       char *err, size_t errlen) {
    static const char *kinds[] = {"function", "table", "memory", "global"};
    if (!module_validate(m, err, errlen)) return NULL;
    Instance *I = calloc(1, sizeof *I);
    I->m = m;
    if (cfg) I->cfg = *cfg;
    if (!I->cfg.stack_slots) I->cfg.stack_slots = 1u << 20;
    if (!I->cfg.max_frames) I->cfg.max_frames = 20000;

    I->host = calloc(m->nfuncs + 1, sizeof *I->host);
    for (uint32_t i = 0; i < m->nimports; i++) {
        const Import *im = &m->imports[i];
        if (im->kind != EXT_FUNC) {
            fail(err, errlen, "unsupported import %s.%s: only functions can be imported (this is a %s)",
                 im->module, im->name, kinds[im->kind]);
            goto error;
        }
    }
    for (uint32_t f = 0; f < m->nfunc_imports; f++) {
        const Import *im = &m->imports[m->funcs[f].import_index];
        const HostFunc *found = NULL;
        for (size_t h = 0; h < nhosts; h++)
            if (!strcmp(hosts[h].module, im->module) && !strcmp(hosts[h].name, im->name)) found = &hosts[h];
        if (!found) { fail(err, errlen, "unknown import %s.%s", im->module, im->name); goto error; }
        if (!sig_matches(found->sig, &m->types[m->funcs[f].type])) {
            fail(err, errlen, "incompatible import type for %s.%s", im->module, im->name);
            goto error;
        }
        I->host[f] = found;
    }

    if (m->has_memory) {
        I->mem_pages = m->mem_limits.min;
        I->mem_max = m->mem_limits.has_max ? m->mem_limits.max : TW_MAX_PAGES;
        I->mem_size = (uint64_t)I->mem_pages * PAGE;
        I->mem = calloc(I->mem_size ? I->mem_size : 1, 1);
        if (!I->mem) { fail(err, errlen, "cannot allocate %u pages of memory", I->mem_pages); goto error; }
    }
    if (m->has_table) {
        if (m->table_limits.min > 10000000) { fail(err, errlen, "table too large"); goto error; }
        I->table_size = m->table_limits.min;
        I->table = malloc(sizeof(uint32_t) * (I->table_size + 1));
        for (uint32_t i = 0; i < I->table_size; i++) I->table[i] = UINT32_MAX;
    }
    I->globals = calloc(m->nglobals + 1, sizeof(Val));
    for (uint32_t i = 0; i < m->nglobals; i++) I->globals[i] = eval_const(I, &m->globals[i].init);
    I->stack = malloc(sizeof(Val) * I->cfg.stack_slots);
    I->stack_end = I->stack + I->cfg.stack_slots;
    I->frames = malloc(sizeof(Frame) * I->cfg.max_frames);
    I->data_dropped = calloc(m->ndatas + 1, sizeof(bool));
    I->fn_steps = calloc(m->nfuncs + 1, sizeof(uint64_t));
    I->fn_calls = calloc(m->nfuncs + 1, sizeof(uint64_t));

    for (uint32_t i = 0; i < m->nelems; i++) {
        const ElemSeg *s = &m->elems[i];
        if (s->mode != SEG_ACTIVE) continue;
        uint64_t off = (uint32_t)eval_const(I, &s->offset);
        if (off + s->count > I->table_size) {
            fail(err, errlen, "element segment %u: %s", i, trap_message(TRAP_OOB_TABLE));
            goto error;
        }
        memcpy(I->table + off, s->funcs, sizeof(uint32_t) * s->count);
    }
    for (uint32_t i = 0; i < m->ndatas; i++) {
        const DataSeg *d = &m->datas[i];
        if (d->mode != SEG_ACTIVE) continue;
        uint64_t off = (uint32_t)eval_const(I, &d->offset);
        if (off + d->len > I->mem_size) {
            fail(err, errlen, "data segment %u: %s", i, trap_message(TRAP_OOB_MEMORY));
            goto error;
        }
        memcpy(I->mem + off, d->data, d->len);
        I->data_dropped[i] = true; /* active segments are dropped once applied */
    }
    if (m->has_start) {
        TrapKind t = instance_call(I, m->start, NULL, NULL);
        if (t) { fail(err, errlen, "start function trapped: %s", trap_message(t)); goto error; }
    }
    return I;

error:
    instance_free(I);
    return NULL;
}

void format_backtrace(const Instance *I, char *buf, size_t n) {
    size_t at = 0;
    buf[0] = 0;
    for (uint32_t i = 0; i < I->nbt && at < n; i++) {
        char name[64];
        at += (size_t)snprintf(buf + at, n - at, "  #%u %s\n", i, func_display_name(I->m, I->bt[i], name, sizeof name));
    }
    if (I->bt_depth > I->nbt && at < n)
        snprintf(buf + at, n - at, "  ... %u more frames\n", I->bt_depth - I->nbt);
}
