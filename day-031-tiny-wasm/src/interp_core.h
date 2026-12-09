/* The interpreter loop. interp.c includes this file three times to build
 * three interpreters from one body:
 *   TW_MODE 1  threaded code: computed goto through a label table (GCC/Clang)
 *   TW_MODE 2  a plain switch in a loop, for comparison
 *   TW_MODE 3  the switch plus a hook before every instruction that counts
 *              steps per function and can print a trace
 * Registers: ip (next instruction), sp (one past the operand stack top), fp
 * (the frame's first local), base (fp + nlocals, where operands start). */

static TrapKind TW_NAME(Instance *I, uint32_t entry) {
#if TW_MODE == 1
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Woverride-init"
#define E(x) [OP_##x] = &&L_##x,
    static const void *const labels[OP_COUNT] = {[0 ... OP_COUNT - 1] = &&L_ILLEGAL, TW_EXEC_OPS(E)};
#undef E
#pragma GCC diagnostic pop
#define CASE(x) L_##x:
#define NEXT() do { ins = ip++; goto *labels[ins->op]; } while (0)
#else
#define CASE(x) case OP_##x:
#define NEXT() goto dispatch
#endif
#define TRAP(k) do { trap = (k); goto trapped; } while (0)

    Module *const M = I->m;
    Func *const funcs = M->funcs;
    const FuncType *const types = M->types;
    Frame *const frames = I->frames;
    Val *const globals = I->globals;
    const uint32_t max_frames = I->cfg.max_frames;
    uint32_t depth = 0, callee;
    const Func *F = &funcs[entry];
    const Ins *code = F->code, *ip = code, *ins;
    Val *fp = I->stack, *sp, *base;
    uint8_t *mem = I->mem;
    uint64_t memsize = I->mem_size;
    TrapKind trap = TRAP_NONE;

    if (fp + F->nlocals + F->max_height > I->stack_end) TRAP(TRAP_STACK_EXHAUSTED);
    memset(fp + F->nparams, 0, sizeof(Val) * (F->nlocals - F->nparams));
    base = fp + F->nlocals;
    sp = base;
#if TW_MODE == 3
    I->fn_calls[entry]++;
#endif

#if TW_MODE == 1
    NEXT();
#else
dispatch:
    ins = ip++;
#if TW_MODE == 3
    trace_hook(I, F, ins, sp, base);
#endif
    switch (ins->op) {
#endif

    /* ---- control ---- */
    CASE(UNREACHABLE) TRAP(TRAP_UNREACHABLE);
    CASE(JMP) ip = code + ins->a; NEXT();
    CASE(JMP_IF) if ((uint32_t)*--sp) ip = code + ins->a; NEXT();
    CASE(BR_UNLESS) if (!(uint32_t)*--sp) ip = code + ins->a; NEXT();
    CASE(BR_ADJ) {
        Val *dst = base + ins->b;
        uint32_t n = ins->n;
        if (dst != sp - n) memmove(dst, sp - n, sizeof(Val) * n);
        sp = dst + n;
        ip = code + ins->a;
        NEXT();
    }
    CASE(BR_IF_ADJ) {
        if ((uint32_t)*--sp) {
            Val *dst = base + ins->b;
            uint32_t n = ins->n;
            if (dst != sp - n) memmove(dst, sp - n, sizeof(Val) * n);
            sp = dst + n;
            ip = code + ins->a;
        }
        NEXT();
    }
    CASE(BR_TABLE_ADJ) {
        uint32_t i = (uint32_t)*--sp;
        if (i > ins->b) i = (uint32_t)ins->b;
        const BrEntry *e = &F->brtab[ins->a + i];
        Val *dst = base + e->height;
        if (dst != sp - e->arity) memmove(dst, sp - e->arity, sizeof(Val) * e->arity);
        sp = dst + e->arity;
        ip = code + e->pc;
        NEXT();
    }
    CASE(RETURN) {
        uint32_t n = ins->n;
        if (fp != sp - n) memmove(fp, sp - n, sizeof(Val) * n);
        sp = fp + n;
        if (depth == 0) goto done;
        const Frame *fr = &frames[--depth];
        ip = fr->ip;
        fp = fr->fp;
        F = fr->F;
        code = F->code;
        base = fp + F->nlocals;
        NEXT();
    }
    CASE(CALL) callee = ins->a; goto do_call;
    CASE(CALL_INDIRECT) {
        uint32_t i = (uint32_t)*--sp;
        if (i >= I->table_size) TRAP(TRAP_UNDEFINED_ELEMENT);
        callee = I->table[i];
        if (callee == UINT32_MAX) TRAP(TRAP_UNINIT_ELEMENT);
        if (types[funcs[callee].type].canon != types[ins->a].canon) TRAP(TRAP_INDIRECT_MISMATCH);
        goto do_call;
    }

    /* ---- parametric, variables ---- */
    CASE(DROP) sp--; NEXT();
    CASE(SELECT) {
        uint32_t c = (uint32_t)*--sp;
        sp--;
        if (!c) sp[-1] = sp[0];
        NEXT();
    }
    CASE(LOCAL_GET) *sp++ = fp[ins->a]; NEXT();
    CASE(LOCAL_SET) fp[ins->a] = *--sp; NEXT();
    CASE(LOCAL_TEE) fp[ins->a] = sp[-1]; NEXT();
    CASE(GLOBAL_GET) *sp++ = globals[ins->a]; NEXT();
    CASE(GLOBAL_SET) globals[ins->a] = *--sp; NEXT();

    /* ---- memory ---- */
#define LOAD(NAME, T, EXPR)                                                  \
    CASE(NAME) {                                                             \
        uint64_t ea = (uint64_t)(uint32_t)sp[-1] + ins->b;                   \
        T x;                                                                 \
        if (ea + sizeof(T) > memsize) TRAP(TRAP_OOB_MEMORY);                 \
        memcpy(&x, mem + ea, sizeof x);                                      \
        sp[-1] = (Val)(EXPR);                                                \
        NEXT();                                                              \
    }
#define STORE(NAME, T)                                                       \
    CASE(NAME) {                                                             \
        T x = (T)sp[-1];                                                     \
        uint64_t ea = (uint64_t)(uint32_t)sp[-2] + ins->b;                   \
        sp -= 2;                                                             \
        if (ea + sizeof(T) > memsize) TRAP(TRAP_OOB_MEMORY);                 \
        memcpy(mem + ea, &x, sizeof x);                                      \
        NEXT();                                                              \
    }
    LOAD(I32_LOAD, uint32_t, x)
    LOAD(I64_LOAD, uint64_t, x)
    LOAD(F32_LOAD, uint32_t, x)
    LOAD(F64_LOAD, uint64_t, x)
    LOAD(I32_LOAD8_S, int8_t, (uint32_t)(int32_t)x)
    LOAD(I32_LOAD8_U, uint8_t, x)
    LOAD(I32_LOAD16_S, int16_t, (uint32_t)(int32_t)x)
    LOAD(I32_LOAD16_U, uint16_t, x)
    LOAD(I64_LOAD8_S, int8_t, (int64_t)x)
    LOAD(I64_LOAD8_U, uint8_t, x)
    LOAD(I64_LOAD16_S, int16_t, (int64_t)x)
    LOAD(I64_LOAD16_U, uint16_t, x)
    LOAD(I64_LOAD32_S, int32_t, (int64_t)x)
    LOAD(I64_LOAD32_U, uint32_t, x)
    STORE(I32_STORE, uint32_t)
    STORE(I64_STORE, uint64_t)
    STORE(F32_STORE, uint32_t)
    STORE(F64_STORE, uint64_t)
    STORE(I32_STORE8, uint8_t)
    STORE(I32_STORE16, uint16_t)
    STORE(I64_STORE8, uint8_t)
    STORE(I64_STORE16, uint16_t)
    STORE(I64_STORE32, uint32_t)
#undef LOAD
#undef STORE
    CASE(MEMORY_SIZE) *sp++ = I->mem_pages; NEXT();
    CASE(MEMORY_GROW) {
        sp[-1] = (uint32_t)(int32_t)memory_grow(I, (uint32_t)sp[-1]);
        mem = I->mem;
        memsize = I->mem_size;
        NEXT();
    }
    CASE(MEMORY_FILL) {
        uint32_t n = (uint32_t)sp[-1], val = (uint32_t)sp[-2], d = (uint32_t)sp[-3];
        sp -= 3;
        if ((uint64_t)d + n > memsize) TRAP(TRAP_OOB_MEMORY);
        memset(mem + d, (int)(val & 0xFF), n);
        NEXT();
    }
    CASE(MEMORY_COPY) {
        uint32_t n = (uint32_t)sp[-1], s = (uint32_t)sp[-2], d = (uint32_t)sp[-3];
        sp -= 3;
        if ((uint64_t)s + n > memsize || (uint64_t)d + n > memsize) TRAP(TRAP_OOB_MEMORY);
        memmove(mem + d, mem + s, n);
        NEXT();
    }
    CASE(MEMORY_INIT) {
        uint32_t n = (uint32_t)sp[-1], s = (uint32_t)sp[-2], d = (uint32_t)sp[-3];
        const DataSeg *seg = &M->datas[ins->a];
        uint64_t seglen = I->data_dropped[ins->a] ? 0 : seg->len;
        sp -= 3;
        if ((uint64_t)s + n > seglen || (uint64_t)d + n > memsize) TRAP(TRAP_OOB_MEMORY);
        if (n) memcpy(mem + d, seg->data + s, n);
        NEXT();
    }
    CASE(DATA_DROP) I->data_dropped[ins->a] = true; NEXT();

    /* ---- constants ---- */
    CASE(I32_CONST) *sp++ = ins->b; NEXT();
    CASE(I64_CONST) *sp++ = ins->b; NEXT();
    CASE(F32_CONST) *sp++ = ins->b; NEXT();
    CASE(F64_CONST) *sp++ = ins->b; NEXT();

    /* ---- numeric ---- */
#define UN(NAME, T, OF, TO, EXPR) CASE(NAME) { T x = OF(sp[-1]); sp[-1] = TO(EXPR); NEXT(); }
#define BIN(NAME, T, OF, TO, EXPR) CASE(NAME) { T y = OF(sp[-1]), x = OF(sp[-2]); sp--; sp[-1] = TO(EXPR); NEXT(); }
#define CMP(NAME, T, OF, EXPR) CASE(NAME) { T y = OF(sp[-1]), x = OF(sp[-2]); sp--; sp[-1] = (EXPR) ? 1 : 0; NEXT(); }
#define U32(v) ((uint32_t)(v))
#define U64(v) ((uint64_t)(v))
#define I32V(v) ((Val)(uint32_t)(v))
#define I64V(v) ((Val)(uint64_t)(v))
    UN(I32_EQZ, uint32_t, U32, I32V, x == 0)
    CMP(I32_EQ, uint32_t, U32, x == y)
    CMP(I32_NE, uint32_t, U32, x != y)
    CMP(I32_LT_S, uint32_t, U32, (int32_t)x < (int32_t)y)
    CMP(I32_LT_U, uint32_t, U32, x < y)
    CMP(I32_GT_S, uint32_t, U32, (int32_t)x > (int32_t)y)
    CMP(I32_GT_U, uint32_t, U32, x > y)
    CMP(I32_LE_S, uint32_t, U32, (int32_t)x <= (int32_t)y)
    CMP(I32_LE_U, uint32_t, U32, x <= y)
    CMP(I32_GE_S, uint32_t, U32, (int32_t)x >= (int32_t)y)
    CMP(I32_GE_U, uint32_t, U32, x >= y)
    UN(I64_EQZ, uint64_t, U64, I32V, x == 0)
    CMP(I64_EQ, uint64_t, U64, x == y)
    CMP(I64_NE, uint64_t, U64, x != y)
    CMP(I64_LT_S, uint64_t, U64, (int64_t)x < (int64_t)y)
    CMP(I64_LT_U, uint64_t, U64, x < y)
    CMP(I64_GT_S, uint64_t, U64, (int64_t)x > (int64_t)y)
    CMP(I64_GT_U, uint64_t, U64, x > y)
    CMP(I64_LE_S, uint64_t, U64, (int64_t)x <= (int64_t)y)
    CMP(I64_LE_U, uint64_t, U64, x <= y)
    CMP(I64_GE_S, uint64_t, U64, (int64_t)x >= (int64_t)y)
    CMP(I64_GE_U, uint64_t, U64, x >= y)
    CMP(F32_EQ, float, f32_of, x == y)
    CMP(F32_NE, float, f32_of, x != y)
    CMP(F32_LT, float, f32_of, x < y)
    CMP(F32_GT, float, f32_of, x > y)
    CMP(F32_LE, float, f32_of, x <= y)
    CMP(F32_GE, float, f32_of, x >= y)
    CMP(F64_EQ, double, f64_of, x == y)
    CMP(F64_NE, double, f64_of, x != y)
    CMP(F64_LT, double, f64_of, x < y)
    CMP(F64_GT, double, f64_of, x > y)
    CMP(F64_LE, double, f64_of, x <= y)
    CMP(F64_GE, double, f64_of, x >= y)

    UN(I32_CLZ, uint32_t, U32, I32V, x ? __builtin_clz(x) : 32)
    UN(I32_CTZ, uint32_t, U32, I32V, x ? __builtin_ctz(x) : 32)
    UN(I32_POPCNT, uint32_t, U32, I32V, __builtin_popcount(x))
    BIN(I32_ADD, uint32_t, U32, I32V, x + y)
    BIN(I32_SUB, uint32_t, U32, I32V, x - y)
    BIN(I32_MUL, uint32_t, U32, I32V, x * y)
    CASE(I32_DIV_S) {
        int32_t y = (int32_t)sp[-1], x = (int32_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        if (x == INT32_MIN && y == -1) TRAP(TRAP_INT_OVERFLOW);
        sp--;
        sp[-1] = (uint32_t)(x / y);
        NEXT();
    }
    CASE(I32_DIV_U) {
        uint32_t y = (uint32_t)sp[-1], x = (uint32_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = x / y;
        NEXT();
    }
    CASE(I32_REM_S) {
        int32_t y = (int32_t)sp[-1], x = (int32_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = y == -1 ? 0 : (uint32_t)(x % y);
        NEXT();
    }
    CASE(I32_REM_U) {
        uint32_t y = (uint32_t)sp[-1], x = (uint32_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = x % y;
        NEXT();
    }
    BIN(I32_AND, uint32_t, U32, I32V, x & y)
    BIN(I32_OR, uint32_t, U32, I32V, x | y)
    BIN(I32_XOR, uint32_t, U32, I32V, x ^ y)
    BIN(I32_SHL, uint32_t, U32, I32V, x << (y & 31))
    BIN(I32_SHR_S, uint32_t, U32, I32V, (int32_t)x >> (y & 31))
    BIN(I32_SHR_U, uint32_t, U32, I32V, x >> (y & 31))
    BIN(I32_ROTL, uint32_t, U32, I32V, (x << (y & 31)) | (x >> ((32 - (y & 31)) & 31)))
    BIN(I32_ROTR, uint32_t, U32, I32V, (x >> (y & 31)) | (x << ((32 - (y & 31)) & 31)))

    UN(I64_CLZ, uint64_t, U64, I64V, x ? __builtin_clzll(x) : 64)
    UN(I64_CTZ, uint64_t, U64, I64V, x ? __builtin_ctzll(x) : 64)
    UN(I64_POPCNT, uint64_t, U64, I64V, __builtin_popcountll(x))
    BIN(I64_ADD, uint64_t, U64, I64V, x + y)
    BIN(I64_SUB, uint64_t, U64, I64V, x - y)
    BIN(I64_MUL, uint64_t, U64, I64V, x * y)
    CASE(I64_DIV_S) {
        int64_t y = (int64_t)sp[-1], x = (int64_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        if (x == INT64_MIN && y == -1) TRAP(TRAP_INT_OVERFLOW);
        sp--;
        sp[-1] = (uint64_t)(x / y);
        NEXT();
    }
    CASE(I64_DIV_U) {
        uint64_t y = sp[-1], x = sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = x / y;
        NEXT();
    }
    CASE(I64_REM_S) {
        int64_t y = (int64_t)sp[-1], x = (int64_t)sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = y == -1 ? 0 : (uint64_t)(x % y);
        NEXT();
    }
    CASE(I64_REM_U) {
        uint64_t y = sp[-1], x = sp[-2];
        if (y == 0) TRAP(TRAP_DIV_ZERO);
        sp--;
        sp[-1] = x % y;
        NEXT();
    }
    BIN(I64_AND, uint64_t, U64, I64V, x & y)
    BIN(I64_OR, uint64_t, U64, I64V, x | y)
    BIN(I64_XOR, uint64_t, U64, I64V, x ^ y)
    BIN(I64_SHL, uint64_t, U64, I64V, x << (y & 63))
    BIN(I64_SHR_S, uint64_t, U64, I64V, (int64_t)x >> (y & 63))
    BIN(I64_SHR_U, uint64_t, U64, I64V, x >> (y & 63))
    BIN(I64_ROTL, uint64_t, U64, I64V, (x << (y & 63)) | (x >> ((64 - (y & 63)) & 63)))
    BIN(I64_ROTR, uint64_t, U64, I64V, (x >> (y & 63)) | (x << ((64 - (y & 63)) & 63)))

    /* abs, neg and copysign work on the bits, so NaN payloads survive */
    UN(F32_ABS, uint32_t, U32, I32V, x & 0x7FFFFFFFu)
    UN(F32_NEG, uint32_t, U32, I32V, x ^ 0x80000000u)
    UN(F32_CEIL, float, f32_of, val_f32, ceilf(x))
    UN(F32_FLOOR, float, f32_of, val_f32, floorf(x))
    UN(F32_TRUNC, float, f32_of, val_f32, truncf(x))
    UN(F32_NEAREST, float, f32_of, val_f32, nearbyintf(x))
    UN(F32_SQRT, float, f32_of, val_f32, sqrtf(x))
    BIN(F32_ADD, float, f32_of, val_f32, x + y)
    BIN(F32_SUB, float, f32_of, val_f32, x - y)
    BIN(F32_MUL, float, f32_of, val_f32, x * y)
    BIN(F32_DIV, float, f32_of, val_f32, x / y)
    BIN(F32_MIN, float, f32_of, val_f32, wasm_fminf(x, y))
    BIN(F32_MAX, float, f32_of, val_f32, wasm_fmaxf(x, y))
    BIN(F32_COPYSIGN, uint32_t, U32, I32V, (x & 0x7FFFFFFFu) | (y & 0x80000000u))
    UN(F64_ABS, uint64_t, U64, I64V, x & 0x7FFFFFFFFFFFFFFFull)
    UN(F64_NEG, uint64_t, U64, I64V, x ^ 0x8000000000000000ull)
    UN(F64_CEIL, double, f64_of, val_f64, ceil(x))
    UN(F64_FLOOR, double, f64_of, val_f64, floor(x))
    UN(F64_TRUNC, double, f64_of, val_f64, trunc(x))
    UN(F64_NEAREST, double, f64_of, val_f64, nearbyint(x))
    UN(F64_SQRT, double, f64_of, val_f64, sqrt(x))
    BIN(F64_ADD, double, f64_of, val_f64, x + y)
    BIN(F64_SUB, double, f64_of, val_f64, x - y)
    BIN(F64_MUL, double, f64_of, val_f64, x * y)
    BIN(F64_DIV, double, f64_of, val_f64, x / y)
    BIN(F64_MIN, double, f64_of, val_f64, wasm_fmin(x, y))
    BIN(F64_MAX, double, f64_of, val_f64, wasm_fmax(x, y))
    BIN(F64_COPYSIGN, uint64_t, U64, I64V, (x & 0x7FFFFFFFFFFFFFFFull) | (y & 0x8000000000000000ull))

    /* ---- conversions ---- */
#define TRUNC(NAME, T, OF, LO_OK, HI_OK, CAST)                               \
    CASE(NAME) {                                                             \
        T x = OF(sp[-1]);                                                    \
        if (x != x) TRAP(TRAP_INVALID_CONV);                                 \
        if (!(LO_OK && HI_OK)) TRAP(TRAP_INT_OVERFLOW);                      \
        sp[-1] = CAST;                                                       \
        NEXT();                                                              \
    }
#define SAT(NAME, T, OF, LO_OK, HI_OK, LO, HI, CAST)                         \
    CASE(NAME) {                                                             \
        T x = OF(sp[-1]);                                                    \
        sp[-1] = x != x ? 0 : !(LO_OK) ? (LO) : !(HI_OK) ? (HI) : CAST;      \
        NEXT();                                                              \
    }
    UN(I32_WRAP_I64, uint64_t, U64, I32V, x)
    TRUNC(I32_TRUNC_F32_S, float, f32_of, x >= -2147483648.0f, x < 2147483648.0f, (uint32_t)(int32_t)x)
    TRUNC(I32_TRUNC_F32_U, float, f32_of, x > -1.0f, x < 4294967296.0f, (uint32_t)x)
    TRUNC(I32_TRUNC_F64_S, double, f64_of, x > -2147483649.0, x < 2147483648.0, (uint32_t)(int32_t)x)
    TRUNC(I32_TRUNC_F64_U, double, f64_of, x > -1.0, x < 4294967296.0, (uint32_t)x)
    UN(I64_EXTEND_I32_S, uint32_t, U32, I64V, (int64_t)(int32_t)x)
    UN(I64_EXTEND_I32_U, uint32_t, U32, I64V, x)
    TRUNC(I64_TRUNC_F32_S, float, f32_of, x >= -9223372036854775808.0f, x < 9223372036854775808.0f, (uint64_t)(int64_t)x)
    TRUNC(I64_TRUNC_F32_U, float, f32_of, x > -1.0f, x < 18446744073709551616.0f, (uint64_t)x)
    TRUNC(I64_TRUNC_F64_S, double, f64_of, x >= -9223372036854775808.0, x < 9223372036854775808.0, (uint64_t)(int64_t)x)
    TRUNC(I64_TRUNC_F64_U, double, f64_of, x > -1.0, x < 18446744073709551616.0, (uint64_t)x)
    UN(F32_CONVERT_I32_S, uint32_t, U32, val_f32, (float)(int32_t)x)
    UN(F32_CONVERT_I32_U, uint32_t, U32, val_f32, (float)x)
    UN(F32_CONVERT_I64_S, uint64_t, U64, val_f32, (float)(int64_t)x)
    UN(F32_CONVERT_I64_U, uint64_t, U64, val_f32, (float)x)
    UN(F32_DEMOTE_F64, double, f64_of, val_f32, (float)x)
    UN(F64_CONVERT_I32_S, uint32_t, U32, val_f64, (double)(int32_t)x)
    UN(F64_CONVERT_I32_U, uint32_t, U32, val_f64, (double)x)
    UN(F64_CONVERT_I64_S, uint64_t, U64, val_f64, (double)(int64_t)x)
    UN(F64_CONVERT_I64_U, uint64_t, U64, val_f64, (double)x)
    UN(F64_PROMOTE_F32, float, f32_of, val_f64, (double)x)
    /* reinterpretations change nothing: every value is already raw bits */
    CASE(I32_REINTERPRET_F32) NEXT();
    CASE(I64_REINTERPRET_F64) NEXT();
    CASE(F32_REINTERPRET_I32) NEXT();
    CASE(F64_REINTERPRET_I64) NEXT();
    UN(I32_EXTEND8_S, uint32_t, U32, I32V, (int32_t)(int8_t)x)
    UN(I32_EXTEND16_S, uint32_t, U32, I32V, (int32_t)(int16_t)x)
    UN(I64_EXTEND8_S, uint64_t, U64, I64V, (int64_t)(int8_t)x)
    UN(I64_EXTEND16_S, uint64_t, U64, I64V, (int64_t)(int16_t)x)
    UN(I64_EXTEND32_S, uint64_t, U64, I64V, (int64_t)(int32_t)x)
    SAT(I32_TRUNC_SAT_F32_S, float, f32_of, x >= -2147483648.0f, x < 2147483648.0f, (uint32_t)INT32_MIN, (uint32_t)INT32_MAX, (uint32_t)(int32_t)x)
    SAT(I32_TRUNC_SAT_F32_U, float, f32_of, x > -1.0f, x < 4294967296.0f, 0, UINT32_MAX, (uint32_t)x)
    SAT(I32_TRUNC_SAT_F64_S, double, f64_of, x > -2147483649.0, x < 2147483648.0, (uint32_t)INT32_MIN, (uint32_t)INT32_MAX, (uint32_t)(int32_t)x)
    SAT(I32_TRUNC_SAT_F64_U, double, f64_of, x > -1.0, x < 4294967296.0, 0, UINT32_MAX, (uint32_t)x)
    SAT(I64_TRUNC_SAT_F32_S, float, f32_of, x >= -9223372036854775808.0f, x < 9223372036854775808.0f, (uint64_t)INT64_MIN, (uint64_t)INT64_MAX, (uint64_t)(int64_t)x)
    SAT(I64_TRUNC_SAT_F32_U, float, f32_of, x > -1.0f, x < 18446744073709551616.0f, 0, UINT64_MAX, (uint64_t)x)
    SAT(I64_TRUNC_SAT_F64_S, double, f64_of, x >= -9223372036854775808.0, x < 9223372036854775808.0, (uint64_t)INT64_MIN, (uint64_t)INT64_MAX, (uint64_t)(int64_t)x)
    SAT(I64_TRUNC_SAT_F64_U, double, f64_of, x > -1.0, x < 18446744073709551616.0, 0, UINT64_MAX, (uint64_t)x)
#undef TRUNC
#undef SAT
#undef UN
#undef BIN
#undef CMP
#undef U32
#undef U64
#undef I32V
#undef I64V

#if TW_MODE == 1
L_ILLEGAL:
#else
    default:
        break;
    }
#endif
    /* The validator never emits anything else. */
    TRAP(TRAP_UNREACHABLE);

do_call: {
    const Func *C = &funcs[callee];
    if (C->imported) {
        const HostFunc *h = I->host[callee];
        Val *args = sp - C->nparams;
        TrapKind t = h->fn(I, args, h->ctx);
        if (t) TRAP(t);
        sp = args + C->nresults;
        mem = I->mem; /* a host function may have grown memory */
        memsize = I->mem_size;
        NEXT();
    }
    Val *nfp = sp - C->nparams;
    if (depth >= max_frames || nfp + C->nlocals + C->max_height > I->stack_end) TRAP(TRAP_STACK_EXHAUSTED);
    frames[depth++] = (Frame){ip, fp, F};
    fp = nfp;
    memset(fp + C->nparams, 0, sizeof(Val) * (C->nlocals - C->nparams));
    F = C;
    code = C->code;
    ip = code;
    base = fp + C->nlocals;
    sp = base;
#if TW_MODE == 3
    I->fn_calls[callee]++;
#endif
    NEXT();
}

trapped:
    I->nbt = 0;
    I->bt_depth = depth + 1;
    I->bt[I->nbt++] = (uint32_t)(F - funcs);
    for (uint32_t d = depth; d-- > 0 && I->nbt < 32;) I->bt[I->nbt++] = (uint32_t)(frames[d].F - funcs);
    return trap;

done:
    return TRAP_NONE;

#undef CASE
#undef NEXT
#undef TRAP
}
