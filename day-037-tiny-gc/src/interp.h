/* A small Scheme on top of the heap: a compiler from s-expressions to a
 * tree of C nodes with lexical addresses, and a CEK machine whose
 * environments and continuations are heap objects. Every call allocates a
 * frame, every pending subexpression allocates a continuation frame, so the
 * interpreter is a steady, realistic source of short-lived garbage. Proper
 * tail calls and call/cc fall out of keeping the continuation on the heap. */
#ifndef TGC_INTERP_H
#define TGC_INTERP_H

#include "rt.h"

typedef enum {
    N_CONST, N_LOCAL, N_GLOBAL, N_SETLOCAL, N_SETGLOBAL, N_DEFINE,
    N_IF, N_LAMBDA, N_SEQ, N_CALL, N_AND, N_OR,
} NodeKind;

typedef struct Node {
    NodeKind kind;
    int id;
    Value value;            /* CONST: an immediate */
    int cidx;               /* CONST: index into the constant pool, or -1 */
    int depth, index;       /* LOCAL, SETLOCAL */
    int gidx;               /* GLOBAL, SETGLOBAL, DEFINE */
    struct Node **kids;
    int nkids;
    /* LAMBDA */
    int lid, nparams, rest, nslots;
    struct Node *body;
    char *name;
} Node;

void vm_init(void);         /* after gc_init and rt_init */
void vm_shutdown(void);

/* Read, compile and run every form in src. Output goes to vm_out. Returns 0,
 * or 1 with the message in rt_errmsg. */
int vm_run(const char *src);
extern Buf vm_out;
extern FILE *vm_flush_to;   /* if set, output is written there as it grows */
void vm_flush(void);
extern uint64_t vm_steps;

/* Turns heap exhaustion into an ordinary error; install as gc_oom_handler. */
void vm_oom_to_error(const char *msg);

/* For tests and the CLI. */
Value vm_global(const char *name);
int vm_nglobals(void);

/* compile.c, used by vm.c */
Node *compile_toplevel(Value form);
void compile_init(void);
void compile_shutdown(void);
int global_index(Value sym);   /* creates the global if needed */
extern Value *g_vals, *g_syms, *consts;
extern size_t g_count, g_cap, const_count;
extern Node **lambdas;
extern int nlambdas;
extern Node **nodes;
extern int nnodes;

#endif
