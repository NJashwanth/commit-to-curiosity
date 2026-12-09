/* Builds the three interpreters from interp_core.h and the entry point that
 * picks one. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "runtime.h"

static inline float f32_of(Val v) { uint32_t u = (uint32_t)v; float f; memcpy(&f, &u, 4); return f; }
static inline double f64_of(Val v) { double d; memcpy(&d, &v, 8); return d; }
static inline Val val_f32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline Val val_f64(double d) { Val v; memcpy(&v, &d, 8); return v; }

/* WebAssembly min/max: NaN if either operand is NaN, and -0 < +0. */
static inline float wasm_fminf(float a, float b) {
    if (a != a || b != b) return a + b;
    if (a == 0 && b == 0) return signbit(a) ? a : b;
    return a < b ? a : b;
}
static inline float wasm_fmaxf(float a, float b) {
    if (a != a || b != b) return a + b;
    if (a == 0 && b == 0) return signbit(a) ? b : a;
    return a > b ? a : b;
}
static inline double wasm_fmin(double a, double b) {
    if (a != a || b != b) return a + b;
    if (a == 0 && b == 0) return signbit(a) ? a : b;
    return a < b ? a : b;
}
static inline double wasm_fmax(double a, double b) {
    if (a != a || b != b) return a + b;
    if (a == 0 && b == 0) return signbit(a) ? b : a;
    return a > b ? a : b;
}

#define TW_EXEC_OPS(E) \
    E(UNREACHABLE) E(JMP) E(JMP_IF) E(BR_UNLESS) E(BR_ADJ) E(BR_IF_ADJ) E(BR_TABLE_ADJ) \
    E(RETURN) E(CALL) E(CALL_INDIRECT) E(DROP) E(SELECT) E(LOCAL_GET) E(LOCAL_SET) E(LOCAL_TEE) \
    E(GLOBAL_GET) E(GLOBAL_SET) E(I32_LOAD) E(I64_LOAD) E(F32_LOAD) E(F64_LOAD) E(I32_LOAD8_S) \
    E(I32_LOAD8_U) E(I32_LOAD16_S) E(I32_LOAD16_U) E(I64_LOAD8_S) E(I64_LOAD8_U) \
    E(I64_LOAD16_S) E(I64_LOAD16_U) E(I64_LOAD32_S) E(I64_LOAD32_U) E(I32_STORE) E(I64_STORE) \
    E(F32_STORE) E(F64_STORE) E(I32_STORE8) E(I32_STORE16) E(I64_STORE8) E(I64_STORE16) \
    E(I64_STORE32) E(MEMORY_SIZE) E(MEMORY_GROW) E(MEMORY_FILL) E(MEMORY_COPY) E(MEMORY_INIT) \
    E(DATA_DROP) E(I32_CONST) E(I64_CONST) E(F32_CONST) E(F64_CONST) E(I32_EQZ) E(I32_EQ) \
    E(I32_NE) E(I32_LT_S) E(I32_LT_U) E(I32_GT_S) E(I32_GT_U) E(I32_LE_S) E(I32_LE_U) \
    E(I32_GE_S) E(I32_GE_U) E(I64_EQZ) E(I64_EQ) E(I64_NE) E(I64_LT_S) E(I64_LT_U) E(I64_GT_S) \
    E(I64_GT_U) E(I64_LE_S) E(I64_LE_U) E(I64_GE_S) E(I64_GE_U) E(F32_EQ) E(F32_NE) E(F32_LT) \
    E(F32_GT) E(F32_LE) E(F32_GE) E(F64_EQ) E(F64_NE) E(F64_LT) E(F64_GT) E(F64_LE) E(F64_GE) \
    E(I32_CLZ) E(I32_CTZ) E(I32_POPCNT) E(I32_ADD) E(I32_SUB) E(I32_MUL) E(I32_DIV_S) \
    E(I32_DIV_U) E(I32_REM_S) E(I32_REM_U) E(I32_AND) E(I32_OR) E(I32_XOR) E(I32_SHL) \
    E(I32_SHR_S) E(I32_SHR_U) E(I32_ROTL) E(I32_ROTR) E(I64_CLZ) E(I64_CTZ) E(I64_POPCNT) \
    E(I64_ADD) E(I64_SUB) E(I64_MUL) E(I64_DIV_S) E(I64_DIV_U) E(I64_REM_S) E(I64_REM_U) \
    E(I64_AND) E(I64_OR) E(I64_XOR) E(I64_SHL) E(I64_SHR_S) E(I64_SHR_U) E(I64_ROTL) \
    E(I64_ROTR) E(F32_ABS) E(F32_NEG) E(F32_CEIL) E(F32_FLOOR) E(F32_TRUNC) E(F32_NEAREST) \
    E(F32_SQRT) E(F32_ADD) E(F32_SUB) E(F32_MUL) E(F32_DIV) E(F32_MIN) E(F32_MAX) \
    E(F32_COPYSIGN) E(F64_ABS) E(F64_NEG) E(F64_CEIL) E(F64_FLOOR) E(F64_TRUNC) E(F64_NEAREST) \
    E(F64_SQRT) E(F64_ADD) E(F64_SUB) E(F64_MUL) E(F64_DIV) E(F64_MIN) E(F64_MAX) \
    E(F64_COPYSIGN) E(I32_WRAP_I64) E(I32_TRUNC_F32_S) E(I32_TRUNC_F32_U) E(I32_TRUNC_F64_S) \
    E(I32_TRUNC_F64_U) E(I64_EXTEND_I32_S) E(I64_EXTEND_I32_U) E(I64_TRUNC_F32_S) \
    E(I64_TRUNC_F32_U) E(I64_TRUNC_F64_S) E(I64_TRUNC_F64_U) E(F32_CONVERT_I32_S) \
    E(F32_CONVERT_I32_U) E(F32_CONVERT_I64_S) E(F32_CONVERT_I64_U) E(F32_DEMOTE_F64) \
    E(F64_CONVERT_I32_S) E(F64_CONVERT_I32_U) E(F64_CONVERT_I64_S) E(F64_CONVERT_I64_U) \
    E(F64_PROMOTE_F32) E(I32_REINTERPRET_F32) E(I64_REINTERPRET_F64) E(F32_REINTERPRET_I32) \
    E(F64_REINTERPRET_I64) E(I32_EXTEND8_S) E(I32_EXTEND16_S) E(I64_EXTEND8_S) \
    E(I64_EXTEND16_S) E(I64_EXTEND32_S) E(I32_TRUNC_SAT_F32_S) E(I32_TRUNC_SAT_F32_U) \
    E(I32_TRUNC_SAT_F64_S) E(I32_TRUNC_SAT_F64_U) E(I64_TRUNC_SAT_F32_S) E(I64_TRUNC_SAT_F32_U) \
    E(I64_TRUNC_SAT_F64_S) E(I64_TRUNC_SAT_F64_U)

static void trace_hook(Instance *I, const Func *F, const Ins *ins, const Val *sp, const Val *base) {
    uint32_t fi = (uint32_t)(F - I->m->funcs);
    I->steps++;
    I->fn_steps[fi]++;
    if (!I->cfg.trace) return;
    char name[64];
    fprintf(I->cfg.trace, "%-16.16s %5u  %-20s", func_display_name(I->m, fi, name, sizeof name),
            (uint32_t)(ins - F->code), tw_ops[ins->op].name);
    long n = (long)(sp - base);
    fprintf(I->cfg.trace, " [");
    for (long k = n > 4 ? n - 4 : 0; k < n; k++) fprintf(I->cfg.trace, k ? " %#llx" : "%#llx", (unsigned long long)base[k]);
    fprintf(I->cfg.trace, "%s]\n", n > 4 ? " (top 4)" : "");
}

#define TW_MODE 1
#define TW_NAME run_threaded
#include "interp_core.h"
#undef TW_MODE
#undef TW_NAME

#define TW_MODE 2
#define TW_NAME run_switch
#include "interp_core.h"
#undef TW_MODE
#undef TW_NAME

#define TW_MODE 3
#define TW_NAME run_traced
#include "interp_core.h"
#undef TW_MODE
#undef TW_NAME

TrapKind instance_call(Instance *I, uint32_t idx, const Val *args, Val *results) {
    const Func *F = &I->m->funcs[idx];
    TrapKind t;
    I->trap = TRAP_NONE;
    I->nbt = I->bt_depth = 0;
    if (F->nparams) memcpy(I->stack, args, sizeof(Val) * F->nparams);
    if (F->imported) {
        const HostFunc *h = I->host[idx];
        t = h->fn(I, I->stack, h->ctx);
        if (t) { I->nbt = 1; I->bt[0] = idx; I->bt_depth = 1; }
    } else {
        switch (I->cfg.dispatch) {
        case DISPATCH_SWITCH: t = run_switch(I, idx); break;
        case DISPATCH_TRACE: t = run_traced(I, idx); break;
        default: t = run_threaded(I, idx); break;
        }
    }
    I->trap = t;
    if (!t && results && F->nresults) memcpy(results, I->stack, sizeof(Val) * F->nresults);
    return t;
}
