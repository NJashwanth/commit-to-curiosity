/* Instances and execution: linking imports to host functions, linear memory,
 * the function table, globals, and the interpreter entry point. */
#ifndef TW_RUNTIME_H
#define TW_RUNTIME_H

#include <stdio.h>

#include "module.h"

/* Every value is one 64-bit slot: i32 and f32 live in the low 32 bits. */
typedef uint64_t Val;

typedef enum {
    TRAP_NONE = 0,
    TRAP_UNREACHABLE,
    TRAP_DIV_ZERO,
    TRAP_INT_OVERFLOW,
    TRAP_INVALID_CONV,
    TRAP_OOB_MEMORY,
    TRAP_OOB_TABLE,
    TRAP_UNDEFINED_ELEMENT,
    TRAP_UNINIT_ELEMENT,
    TRAP_INDIRECT_MISMATCH,
    TRAP_STACK_EXHAUSTED,
    TRAP_HOST,
    TRAP_EXIT,
    TRAP_COUNT,
} TrapKind;

typedef struct Instance Instance;

/* A host function reads its arguments from stack[0..nparams) and writes its
 * results to stack[0..nresults). */
typedef TrapKind (*HostFn)(Instance *inst, Val *stack, void *ctx);

typedef struct {
    const char *module, *name;
    const char *sig; /* "ii>i": i=i32 I=i64 f=f32 F=f64 */
    HostFn fn;
    void *ctx;
} HostFunc;

typedef enum { DISPATCH_GOTO, DISPATCH_SWITCH, DISPATCH_TRACE } Dispatch;

typedef struct {
    size_t stack_slots;  /* value stack size, default 1M slots (8 MiB) */
    uint32_t max_frames; /* call depth limit, default 20000 */
    Dispatch dispatch;
    FILE *trace;         /* DISPATCH_TRACE: print every instruction here if set */
} RunConfig;

typedef struct {
    const Ins *ip;
    Val *fp;
    const Func *F;
} Frame;

struct Instance {
    Module *m;
    uint8_t *mem;
    uint64_t mem_size;
    uint32_t mem_pages, mem_max;
    uint32_t *table;
    uint32_t table_size;
    Val *globals;
    const HostFunc **host; /* by function index, for imported functions */
    Val *stack, *stack_end;
    Frame *frames;
    bool *data_dropped;
    RunConfig cfg;

    TrapKind trap;
    uint32_t bt[32]; /* function indices at the trap, innermost first */
    uint32_t nbt, bt_depth;

    /* counted only under DISPATCH_TRACE */
    uint64_t steps;
    uint64_t *fn_steps, *fn_calls;

    int exit_code;
    void *user;
};

Instance *instance_new(Module *m, const HostFunc *hosts, size_t nhosts, const RunConfig *cfg,
                       char *err, size_t errlen);
void instance_free(Instance *inst);
/* Runs function idx. args holds its parameters; results receives its results. */
TrapKind instance_call(Instance *inst, uint32_t idx, const Val *args, Val *results);
int64_t memory_grow(Instance *inst, uint32_t delta);
const char *trap_message(TrapKind k);
bool sig_matches(const char *sig, const FuncType *t);
void format_backtrace(const Instance *inst, char *buf, size_t n);

#endif
