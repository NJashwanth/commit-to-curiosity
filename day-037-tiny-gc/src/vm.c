/* The CEK machine and the primitives.
 *
 * Machine state lives in rooted registers: env, kont, val, args (the
 * evaluated operator and operands of the call in progress, newest first)
 * and a few scratch registers. Any C local that holds a heap pointer across
 * an allocation is a bug, and stress mode with a moving collector finds it.
 *
 * Continuation frames are immutable: a step that needs a changed frame
 * allocates a new one. That keeps re-entered continuations correct and
 * makes the interpreter allocate the way real functional programs do. */
#include <stdlib.h>
#include <string.h>

#include "interp.h"

Buf vm_out;
uint64_t vm_steps;
FILE *vm_flush_to;

void vm_flush(void) {
    if (!vm_flush_to || !vm_out.n) return;
    fwrite(vm_out.s, 1, vm_out.n, vm_flush_to);
    vm_out.n = 0;
    vm_out.s[0] = 0;
}

static void maybe_flush(void) {
    if (vm_out.n > 65536) vm_flush();
}

static Value r_env, r_kont, r_val, r_args, r_fn, r_t1, r_t2, r_t3, r_form;
static Value *argv_;
static size_t argc_, argcap_;

enum { K_IF, K_SET, K_SEQ, K_ARG, K_AND, K_OR };

typedef Value (*PrimFn)(Value *a, int n);
typedef struct { const char *name; PrimFn fn; int min, max; } Prim;
static const Prim prims[];
static int nprims;
enum { P_APPLY = 0, P_CALLCC, P_CALLCC2 };

static Value push_k(int kind, Node *n, size_t extra) {
    Value k = gc_alloc(T_CONT, 3 + extra);
    FIELD(k, 0) = MAKE_FIX(((int64_t)n->id << 8) | kind);
    FIELD(k, 1) = r_kont;
    FIELD(k, 2) = r_env;
    return k;
}

static Value list_reverse(Value lst) {
    r_t1 = lst;
    r_t2 = V_NIL;
    while (is_type(r_t1, T_PAIR)) {
        r_t2 = cons(CAR(r_t1), r_t2);
        r_t1 = CDR(r_t1);
    }
    Value r = r_t2;
    r_t1 = r_t2 = V_NIL;
    return r;
}

static void apply_closure(int nargs, Node **node) {
    Node *L = lambdas[FIX(FIELD(r_fn, 0))];
    int fixed = L->nparams - L->rest;
    if (L->rest ? nargs < fixed : nargs != fixed)
        rt_error("%s: expected %s%d argument%s, got %d", L->name ? L->name : "lambda",
                 L->rest ? "at least " : "", fixed, fixed == 1 ? "" : "s", nargs);
    r_t3 = V_NIL;   /* the rest list */
    if (L->rest) {
        r_t1 = r_args;
        for (int j = 0; j < nargs - fixed; j++) {
            r_t3 = cons(CAR(r_t1), r_t3);
            r_t1 = CDR(r_t1);
        }
        r_t1 = V_NIL;
    }
    Value frame = gc_alloc(T_FRAME, 1 + (size_t)L->nslots);
    FIELD(frame, 0) = FIELD(r_fn, 1);
    Value p = r_args;
    if (L->rest) {
        FIELD(frame, 1 + fixed) = r_t3;
        for (int j = 0; j < nargs - fixed; j++) p = CDR(p);
    }
    for (int i = fixed - 1; i >= 0; i--, p = CDR(p)) FIELD(frame, 1 + i) = CAR(p);
    for (int i = L->nparams; i < L->nslots; i++) FIELD(frame, 1 + i) = V_UNBOUND;
    r_t3 = V_NIL;
    r_env = frame;
    *node = L->body;
}

/* Calls r_fn with the nargs arguments in r_args (newest first). Returns 1
 * if the machine should evaluate *node next, 0 if it should return r_val. */
static int apply(int nargs, Node **node) {
    for (;;) {
        Value f = r_fn;
        if (is_type(f, T_CLOSURE)) {
            apply_closure(nargs, node);
            return 1;
        }
        if (is_type(f, T_KONT)) {
            if (nargs > 1) rt_error("continuation: expected 0 or 1 arguments, got %d", nargs);
            r_val = nargs ? CAR(r_args) : V_UNSPEC;
            r_kont = FIELD(f, 0);
            return 0;
        }
        if (!IS_PRIM(f)) {
            char *s = value_to_cstr(f, 1);
            char msg[200];
            snprintf(msg, sizeof msg, "not a procedure: %.100s", s);
            free(s);
            rt_error("%s", msg);
        }
        int pi = PRIM_INDEX(f);
        const Prim *P = &prims[pi];
        if (nargs < P->min || (P->max >= 0 && nargs > P->max))
            rt_error("%s: wrong number of arguments (%d)", P->name, nargs);
        if (pi == P_CALLCC || pi == P_CALLCC2) {
            r_fn = CAR(r_args);
            Value k = gc_alloc(T_KONT, 1);
            FIELD(k, 0) = r_kont;
            r_args = cons(k, V_NIL);
            nargs = 1;
            continue;
        }
        if (pi == P_APPLY) {
            /* r_args is (lst ak ... a1 f); the call becomes f with
             * (lst_m ... lst_1 ak ... a1), newest first. */
            if (!is_list(CAR(r_args))) rt_error("apply: the last argument must be a list");
            int k = nargs - 2;
            Value p = r_args;
            for (int i = 0; i < nargs - 1; i++) p = CDR(p);
            r_fn = CAR(p);
            r_t1 = CDR(r_args);
            r_t2 = V_NIL;
            for (int i = 0; i < k; i++) {          /* a1 ... ak */
                r_t2 = cons(CAR(r_t1), r_t2);
                r_t1 = CDR(r_t1);
            }
            r_t3 = V_NIL;
            for (r_t1 = r_t2; r_t1 != V_NIL; r_t1 = CDR(r_t1))   /* ak ... a1 */
                r_t3 = cons(CAR(r_t1), r_t3);
            int n = k;
            for (r_t1 = CAR(r_args); r_t1 != V_NIL; r_t1 = CDR(r_t1), n++)
                r_t3 = cons(CAR(r_t1), r_t3);
            r_args = r_t3;
            r_t1 = r_t2 = r_t3 = V_NIL;
            nargs = n;
            continue;
        }
        if ((size_t)nargs > argcap_) {
            argcap_ = (size_t)nargs * 2;
            argv_ = realloc(argv_, argcap_ * sizeof *argv_);
        }
        Value p = r_args;
        for (int i = nargs - 1; i >= 0; i--, p = CDR(p)) argv_[i] = CAR(p);
        argc_ = (size_t)nargs;
        r_val = P->fn(argv_, nargs);
        argc_ = 0;
        return 0;
    }
}

static void run(Node *node) {
    int eval = 1;
    for (;;) {
        vm_steps++;
        if (eval) {
            switch (node->kind) {
            case N_CONST:
                r_val = node->cidx >= 0 ? consts[node->cidx] : node->value;
                eval = 0;
                break;
            case N_LOCAL: {
                Value e = r_env;
                for (int d = node->depth; d; d--) e = FIELD(e, 0);
                Value v = FIELD(e, 1 + node->index);
                if (v == V_UNBOUND) rt_error("variable used before its definition");
                r_val = v;
                eval = 0;
                break;
            }
            case N_GLOBAL: {
                Value v = g_vals[node->gidx];
                if (v == V_UNBOUND) rt_error("unbound variable: %s", sym_name(g_syms[node->gidx]));
                r_val = v;
                eval = 0;
                break;
            }
            case N_SETLOCAL:
            case N_SETGLOBAL:
            case N_DEFINE:
                r_kont = push_k(K_SET, node, 0);
                node = node->kids[0];
                break;
            case N_IF:
                r_kont = push_k(K_IF, node, 0);
                node = node->kids[0];
                break;
            case N_LAMBDA: {
                Value c = gc_alloc(T_CLOSURE, 2);
                FIELD(c, 0) = MAKE_FIX(node->lid);
                FIELD(c, 1) = r_env;
                r_val = c;
                eval = 0;
                break;
            }
            case N_SEQ:
            case N_AND:
            case N_OR: {
                Value k = push_k(node->kind == N_SEQ ? K_SEQ : node->kind == N_AND ? K_AND : K_OR,
                                 node, 1);
                FIELD(k, 3) = MAKE_FIX(1);
                r_kont = k;
                node = node->kids[0];
                break;
            }
            case N_CALL: {
                r_args = V_NIL;
                Value k = push_k(K_ARG, node, 2);
                FIELD(k, 3) = V_NIL;
                FIELD(k, 4) = MAKE_FIX(0);
                r_kont = k;
                node = node->kids[0];
                break;
            }
            }
            continue;
        }
        if (r_kont == V_NIL) return;
        Value k = r_kont;
        int64_t tag = FIX(FIELD(k, 0));
        Node *n = nodes[tag >> 8];
        r_env = FIELD(k, 2);
        r_kont = FIELD(k, 1);
        switch ((int)(tag & 0xff)) {
        case K_IF:
            node = n->kids[r_val != V_FALSE ? 1 : 2];
            eval = 1;
            break;
        case K_SET:
            if (n->kind == N_SETLOCAL) {
                Value e = r_env;
                for (int d = n->depth; d; d--) e = FIELD(e, 0);
                gc_write(e, 1 + (size_t)n->index, r_val);
            } else {
                if (n->kind == N_SETGLOBAL && g_vals[n->gidx] == V_UNBOUND)
                    rt_error("set!: unbound variable: %s", sym_name(g_syms[n->gidx]));
                g_vals[n->gidx] = r_val;
            }
            r_val = V_UNSPEC;
            break;
        case K_SEQ:
        case K_AND:
        case K_OR: {
            int kind = (int)(tag & 0xff);
            if (kind == K_AND && r_val == V_FALSE) break;
            if (kind == K_OR && r_val != V_FALSE) break;
            int i = (int)FIX(FIELD(k, 3));
            if (i + 1 < n->nkids) {
                Value nk = push_k(kind, n, 1);
                FIELD(nk, 3) = MAKE_FIX(i + 1);
                r_kont = nk;
            }
            node = n->kids[i];
            eval = 1;
            break;
        }
        case K_ARG: {
            int i = (int)FIX(FIELD(k, 4));
            r_args = cons(r_val, FIELD(k, 3));
            if (i + 1 < n->nkids) {
                Value nk = push_k(K_ARG, n, 2);
                FIELD(nk, 3) = r_args;
                FIELD(nk, 4) = MAKE_FIX(i + 1);
                r_kont = nk;
                node = n->kids[i + 1];
                eval = 1;
                break;
            }
            int nargs = n->nkids - 1;
            Value p = r_args;
            for (int j = 0; j < nargs; j++) p = CDR(p);
            r_fn = CAR(p);
            eval = apply(nargs, &node);
            r_args = r_fn = V_NIL;
            break;
        }
        }
    }
}

/* ---- primitives ---- */

static _Noreturn void type_error(const char *who, const char *want, Value got) {
    char *s = value_to_cstr(got, 1);
    char msg[200];
    snprintf(msg, sizeof msg, "%s: expected %s, got %.80s", who, want, s);
    free(s);
    rt_error("%s", msg);
}

static int64_t int_arg(const char *who, Value v) {
    if (!IS_FIXNUM(v)) type_error(who, "an integer", v);
    return FIX(v);
}

static Value fix_or_error(const char *who, int64_t n, int overflow) {
    if (overflow || n > FIX_MAX || n < FIX_MIN) rt_error("%s: integer overflow", who);
    return MAKE_FIX(n);
}

static Value p_add(Value *a, int n) {
    int64_t s = 0;
    for (int i = 0; i < n; i++)
        if (__builtin_add_overflow(s, int_arg("+", a[i]), &s) || s > FIX_MAX || s < FIX_MIN)
            rt_error("+: integer overflow");
    return MAKE_FIX(s);
}

static Value p_mul(Value *a, int n) {
    int64_t s = 1;
    for (int i = 0; i < n; i++)
        if (__builtin_mul_overflow(s, int_arg("*", a[i]), &s) || s > FIX_MAX || s < FIX_MIN)
            rt_error("*: integer overflow");
    return MAKE_FIX(s);
}

static Value p_sub(Value *a, int n) {
    int64_t s = int_arg("-", a[0]);
    if (n == 1) return fix_or_error("-", -s, 0);
    for (int i = 1; i < n; i++)
        if (__builtin_sub_overflow(s, int_arg("-", a[i]), &s) || s > FIX_MAX || s < FIX_MIN)
            rt_error("-: integer overflow");
    return MAKE_FIX(s);
}

static Value divide(const char *who, Value *a, int op) {
    int64_t x = int_arg(who, a[0]), y = int_arg(who, a[1]);
    if (y == 0) rt_error("%s: division by zero", who);
    if (op == 0) return fix_or_error(who, x / y, 0);
    int64_t r = x % y;
    if (op == 2 && r != 0 && ((r < 0) != (y < 0))) r += y;
    return MAKE_FIX(r);
}
static Value p_quotient(Value *a, int n) { (void)n; return divide("quotient", a, 0); }
static Value p_remainder(Value *a, int n) { (void)n; return divide("remainder", a, 1); }
static Value p_modulo(Value *a, int n) { (void)n; return divide("modulo", a, 2); }

#define COMPARE(fname, sname, op)                                         \
    static Value fname(Value *a, int n) {                                 \
        for (int i = 0; i < n; i++) int_arg(sname, a[i]);                 \
        for (int i = 0; i + 1 < n; i++)                                   \
            if (!(FIX(a[i]) op FIX(a[i + 1]))) return V_FALSE;           \
        return V_TRUE;                                                    \
    }
COMPARE(p_numeq, "=", ==)
COMPARE(p_lt, "<", <)
COMPARE(p_gt, ">", >)
COMPARE(p_le, "<=", <=)
COMPARE(p_ge, ">=", >=)

static Value p_abs(Value *a, int n) {
    (void)n;
    int64_t x = int_arg("abs", a[0]);
    return MAKE_FIX(x < 0 ? -x : x);
}
static Value p_min(Value *a, int n) {
    int64_t m = int_arg("min", a[0]);
    for (int i = 1; i < n; i++) if (int_arg("min", a[i]) < m) m = FIX(a[i]);
    return MAKE_FIX(m);
}
static Value p_max(Value *a, int n) {
    int64_t m = int_arg("max", a[0]);
    for (int i = 1; i < n; i++) if (int_arg("max", a[i]) > m) m = FIX(a[i]);
    return MAKE_FIX(m);
}
static Value p_zero(Value *a, int n) { (void)n; return BOOL(int_arg("zero?", a[0]) == 0); }
static Value p_even(Value *a, int n) { (void)n; return BOOL(int_arg("even?", a[0]) % 2 == 0); }
static Value p_odd(Value *a, int n) { (void)n; return BOOL(int_arg("odd?", a[0]) % 2 != 0); }
static Value p_not(Value *a, int n) { (void)n; return BOOL(a[0] == V_FALSE); }
static Value p_eq(Value *a, int n) { (void)n; return BOOL(a[0] == a[1]); }

static int equal(Value x, Value y) {
    for (;;) {
        if (x == y) return 1;
        if (!IS_PTR(x) || !IS_PTR(y) || TYPE_OF(x) != TYPE_OF(y)) return 0;
        switch (TYPE_OF(x)) {
        case T_PAIR:
            if (!equal(CAR(x), CAR(y))) return 0;
            x = CDR(x);
            y = CDR(y);
            continue;
        case T_STRING:
            return str_len(x) == str_len(y) && memcmp(str_chars(x), str_chars(y), str_len(x)) == 0;
        case T_VECTOR:
            if (vec_len(x) != vec_len(y)) return 0;
            for (size_t i = 0; i < vec_len(x); i++)
                if (!equal(VREF(x, i), VREF(y, i))) return 0;
            return 1;
        default:
            return 0;
        }
    }
}
static Value p_equal(Value *a, int n) { (void)n; return BOOL(equal(a[0], a[1])); }

static Value p_null(Value *a, int n) { (void)n; return BOOL(a[0] == V_NIL); }
static Value p_pairp(Value *a, int n) { (void)n; return BOOL(is_type(a[0], T_PAIR)); }
static Value p_listp(Value *a, int n) { (void)n; return BOOL(is_list(a[0])); }
static Value p_numberp(Value *a, int n) { (void)n; return BOOL(IS_FIXNUM(a[0])); }
static Value p_symbolp(Value *a, int n) { (void)n; return BOOL(is_type(a[0], T_SYMBOL)); }
static Value p_stringp(Value *a, int n) { (void)n; return BOOL(is_type(a[0], T_STRING)); }
static Value p_vectorp(Value *a, int n) { (void)n; return BOOL(is_type(a[0], T_VECTOR)); }
static Value p_boolp(Value *a, int n) { (void)n; return BOOL(a[0] == V_TRUE || a[0] == V_FALSE); }
static Value p_procp(Value *a, int n) {
    (void)n;
    return BOOL(IS_PRIM(a[0]) || is_type(a[0], T_CLOSURE) || is_type(a[0], T_KONT));
}

static Value p_cons(Value *a, int n) { (void)n; return cons(a[0], a[1]); }
static Value pair_arg(const char *who, Value v) {
    if (!is_type(v, T_PAIR)) type_error(who, "a pair", v);
    return v;
}
static Value p_car(Value *a, int n) { (void)n; return CAR(pair_arg("car", a[0])); }
static Value p_cdr(Value *a, int n) { (void)n; return CDR(pair_arg("cdr", a[0])); }
static Value p_cadr(Value *a, int n) { (void)n; return CAR(pair_arg("cadr", CDR(pair_arg("cadr", a[0])))); }
static Value p_cddr(Value *a, int n) { (void)n; return CDR(pair_arg("cddr", CDR(pair_arg("cddr", a[0])))); }
static Value p_caar(Value *a, int n) { (void)n; return CAR(pair_arg("caar", CAR(pair_arg("caar", a[0])))); }
static Value p_cdar(Value *a, int n) { (void)n; return CDR(pair_arg("cdar", CAR(pair_arg("cdar", a[0])))); }
static Value p_caddr(Value *a, int n) {
    (void)n;
    return CAR(pair_arg("caddr", CDR(pair_arg("caddr", CDR(pair_arg("caddr", a[0]))))));
}
static Value p_setcar(Value *a, int n) {
    (void)n;
    gc_write(pair_arg("set-car!", a[0]), 0, a[1]);
    return V_UNSPEC;
}
static Value p_setcdr(Value *a, int n) {
    (void)n;
    gc_write(pair_arg("set-cdr!", a[0]), 1, a[1]);
    return V_UNSPEC;
}

static Value p_list(Value *a, int n) {
    r_t3 = V_NIL;
    for (int i = n - 1; i >= 0; i--) r_t3 = cons(a[i], r_t3);
    Value r = r_t3;
    r_t3 = V_NIL;
    return r;
}

static Value p_length(Value *a, int n) {
    (void)n;
    if (!is_list(a[0])) type_error("length", "a list", a[0]);
    return MAKE_FIX((int64_t)list_length(a[0]));
}

static Value p_reverse(Value *a, int n) {
    (void)n;
    if (!is_list(a[0])) type_error("reverse", "a list", a[0]);
    return list_reverse(a[0]);
}

static Value p_append(Value *a, int n) {
    if (n == 0) return V_NIL;
    r_t3 = a[n - 1];
    for (int i = n - 2; i >= 0; i--) {
        if (!is_list(a[i])) type_error("append", "a list", a[i]);
        Value rev = list_reverse(a[i]);
        r_t1 = rev;
        while (is_type(r_t1, T_PAIR)) {
            r_t3 = cons(CAR(r_t1), r_t3);
            r_t1 = CDR(r_t1);
        }
    }
    Value r = r_t3;
    r_t1 = r_t3 = V_NIL;
    return r;
}

static Value p_memq(Value *a, int n) {
    (void)n;
    for (Value p = a[1]; is_type(p, T_PAIR); p = CDR(p))
        if (CAR(p) == a[0]) return p;
    return V_FALSE;
}
static Value p_member(Value *a, int n) {
    (void)n;
    for (Value p = a[1]; is_type(p, T_PAIR); p = CDR(p))
        if (equal(CAR(p), a[0])) return p;
    return V_FALSE;
}
static Value p_assq(Value *a, int n) {
    (void)n;
    for (Value p = a[1]; is_type(p, T_PAIR); p = CDR(p))
        if (is_type(CAR(p), T_PAIR) && CAR(CAR(p)) == a[0]) return CAR(p);
    return V_FALSE;
}
static Value p_assoc(Value *a, int n) {
    (void)n;
    for (Value p = a[1]; is_type(p, T_PAIR); p = CDR(p))
        if (is_type(CAR(p), T_PAIR) && equal(CAR(CAR(p)), a[0])) return CAR(p);
    return V_FALSE;
}

static Value vec_arg(const char *who, Value v) {
    if (!is_type(v, T_VECTOR)) type_error(who, "a vector", v);
    return v;
}
static size_t index_arg(const char *who, Value v, size_t len) {
    int64_t i = int_arg(who, v);
    if (i < 0 || (size_t)i >= len) rt_error("%s: index %lld out of range", who, (long long)i);
    return (size_t)i;
}
static Value p_make_vector(Value *a, int n) {
    int64_t len = int_arg("make-vector", a[0]);
    if (len < 0 || len > 100000000) rt_error("make-vector: bad length %lld", (long long)len);
    return make_vector((size_t)len, n > 1 ? a[1] : MAKE_FIX(0));
}
static Value p_vector(Value *a, int n) {
    Value v = make_vector((size_t)n, V_UNSPEC);
    for (int i = 0; i < n; i++) gc_write(v, (size_t)i + 1, a[i]);
    return v;
}
static Value p_vector_ref(Value *a, int n) {
    (void)n;
    Value v = vec_arg("vector-ref", a[0]);
    return VREF(v, index_arg("vector-ref", a[1], vec_len(v)));
}
static Value p_vector_set(Value *a, int n) {
    (void)n;
    Value v = vec_arg("vector-set!", a[0]);
    gc_write(v, 1 + index_arg("vector-set!", a[1], vec_len(v)), a[2]);
    return V_UNSPEC;
}
static Value p_vector_length(Value *a, int n) {
    (void)n;
    return MAKE_FIX((int64_t)vec_len(vec_arg("vector-length", a[0])));
}
static Value p_vector_to_list(Value *a, int n) {
    (void)n;
    vec_arg("vector->list", a[0]);
    r_t3 = V_NIL;
    for (size_t i = vec_len(a[0]); i > 0; i--) r_t3 = cons(VREF(a[0], i - 1), r_t3);
    Value r = r_t3;
    r_t3 = V_NIL;
    return r;
}
static Value p_list_to_vector(Value *a, int n) {
    (void)n;
    if (!is_list(a[0])) type_error("list->vector", "a list", a[0]);
    size_t len = list_length(a[0]);
    Value v = make_vector(len, V_UNSPEC);
    Value p = a[0];
    for (size_t i = 0; i < len; i++, p = CDR(p)) gc_write(v, i + 1, CAR(p));
    return v;
}

static Value str_arg(const char *who, Value v) {
    if (!is_type(v, T_STRING)) type_error(who, "a string", v);
    return v;
}
static Value p_string_length(Value *a, int n) {
    (void)n;
    return MAKE_FIX((int64_t)str_len(str_arg("string-length", a[0])));
}
static Value p_string_append(Value *a, int n) {
    Buf b = {0};
    for (int i = 0; i < n; i++) {
        Value s = str_arg("string-append", a[i]);
        for (size_t j = 0; j < str_len(s); j++) buf_putc(&b, str_chars(s)[j]);
    }
    Value r = make_string(b.s ? b.s : "", b.n);
    buf_free(&b);
    return r;
}
static Value p_string_eq(Value *a, int n) {
    (void)n;
    str_arg("string=?", a[0]);
    str_arg("string=?", a[1]);
    return BOOL(equal(a[0], a[1]));
}
static Value p_number_to_string(Value *a, int n) {
    (void)n;
    char tmp[32];
    int len = snprintf(tmp, sizeof tmp, "%lld", (long long)int_arg("number->string", a[0]));
    return make_string(tmp, (size_t)len);
}
static Value p_symbol_to_string(Value *a, int n) {
    (void)n;
    if (!is_type(a[0], T_SYMBOL)) type_error("symbol->string", "a symbol", a[0]);
    Value s = FIELD(a[0], 0);
    Buf b = {0};
    for (size_t j = 0; j < str_len(s); j++) buf_putc(&b, str_chars(s)[j]);
    Value r = make_string(b.s ? b.s : "", b.n);
    buf_free(&b);
    return r;
}
static Value p_string_to_symbol(Value *a, int n) {
    (void)n;
    str_arg("string->symbol", a[0]);
    Buf b = {0};
    for (size_t j = 0; j < str_len(a[0]); j++) buf_putc(&b, str_chars(a[0])[j]);
    Value r = intern_n(b.s ? b.s : "", b.n);
    buf_free(&b);
    return r;
}

static Value p_display(Value *a, int n) {
    (void)n;
    print_value(&vm_out, a[0], 0);
    maybe_flush();
    return V_UNSPEC;
}
static Value p_write(Value *a, int n) {
    (void)n;
    print_value(&vm_out, a[0], 1);
    maybe_flush();
    return V_UNSPEC;
}
static Value p_newline(Value *a, int n) {
    (void)a;
    (void)n;
    buf_putc(&vm_out, '\n');
    maybe_flush();
    return V_UNSPEC;
}

static Value p_error(Value *a, int n) {
    Buf b = {0};
    print_value(&b, a[0], 0);
    for (int i = 1; i < n; i++) {
        buf_putc(&b, ' ');
        print_value(&b, a[i], 1);
    }
    char msg[400];
    snprintf(msg, sizeof msg, "%s", b.s);
    buf_free(&b);
    rt_error("%s", msg);
}

static Value p_gc(Value *a, int n) {
    (void)a;
    (void)n;
    gc_collect(1);
    return V_UNSPEC;
}
static Value p_heap_used(Value *a, int n) { (void)a; (void)n; return MAKE_FIX((int64_t)gc_heap_used()); }
static Value p_gc_count(Value *a, int n) {
    (void)a;
    (void)n;
    return MAKE_FIX((int64_t)gc_stats.collections);
}
static Value p_unused(Value *a, int n) { (void)a; (void)n; return V_UNSPEC; }

static const Prim prims[] = {
    {"apply", p_unused, 2, -1},
    {"call/cc", p_unused, 1, 1},
    {"call-with-current-continuation", p_unused, 1, 1},
    {"+", p_add, 0, -1}, {"-", p_sub, 1, -1}, {"*", p_mul, 0, -1},
    {"quotient", p_quotient, 2, 2}, {"remainder", p_remainder, 2, 2}, {"modulo", p_modulo, 2, 2},
    {"=", p_numeq, 1, -1}, {"<", p_lt, 1, -1}, {">", p_gt, 1, -1},
    {"<=", p_le, 1, -1}, {">=", p_ge, 1, -1},
    {"abs", p_abs, 1, 1}, {"min", p_min, 1, -1}, {"max", p_max, 1, -1},
    {"zero?", p_zero, 1, 1}, {"even?", p_even, 1, 1}, {"odd?", p_odd, 1, 1},
    {"not", p_not, 1, 1}, {"eq?", p_eq, 2, 2}, {"eqv?", p_eq, 2, 2}, {"equal?", p_equal, 2, 2},
    {"null?", p_null, 1, 1}, {"pair?", p_pairp, 1, 1}, {"list?", p_listp, 1, 1},
    {"number?", p_numberp, 1, 1}, {"integer?", p_numberp, 1, 1}, {"symbol?", p_symbolp, 1, 1},
    {"string?", p_stringp, 1, 1}, {"vector?", p_vectorp, 1, 1}, {"boolean?", p_boolp, 1, 1},
    {"procedure?", p_procp, 1, 1},
    {"cons", p_cons, 2, 2}, {"car", p_car, 1, 1}, {"cdr", p_cdr, 1, 1},
    {"cadr", p_cadr, 1, 1}, {"cddr", p_cddr, 1, 1}, {"caar", p_caar, 1, 1},
    {"cdar", p_cdar, 1, 1}, {"caddr", p_caddr, 1, 1},
    {"set-car!", p_setcar, 2, 2}, {"set-cdr!", p_setcdr, 2, 2},
    {"list", p_list, 0, -1}, {"length", p_length, 1, 1}, {"reverse", p_reverse, 1, 1},
    {"append", p_append, 0, -1}, {"memq", p_memq, 2, 2}, {"memv", p_memq, 2, 2},
    {"member", p_member, 2, 2}, {"assq", p_assq, 2, 2}, {"assv", p_assq, 2, 2},
    {"assoc", p_assoc, 2, 2},
    {"make-vector", p_make_vector, 1, 2}, {"vector", p_vector, 0, -1},
    {"vector-ref", p_vector_ref, 2, 2}, {"vector-set!", p_vector_set, 3, 3},
    {"vector-length", p_vector_length, 1, 1}, {"vector->list", p_vector_to_list, 1, 1},
    {"list->vector", p_list_to_vector, 1, 1},
    {"string-length", p_string_length, 1, 1}, {"string-append", p_string_append, 0, -1},
    {"string=?", p_string_eq, 2, 2}, {"number->string", p_number_to_string, 1, 1},
    {"symbol->string", p_symbol_to_string, 1, 1}, {"string->symbol", p_string_to_symbol, 1, 1},
    {"display", p_display, 1, 1}, {"write", p_write, 1, 1}, {"newline", p_newline, 0, 0},
    {"error", p_error, 1, -1},
    {"gc", p_gc, 0, 0}, {"heap-used", p_heap_used, 0, 0}, {"gc-count", p_gc_count, 0, 0},
};

/* Library procedures written in the language itself. */
static const char prelude[] =
    "(define (map f l . ls)"
    "  (if (null? ls)"
    "      (let loop ((l l) (acc '()))"
    "        (if (null? l) (reverse acc) (loop (cdr l) (cons (f (car l)) acc))))"
    "      (let loop ((l l) (m (car ls)) (acc '()))"
    "        (if (or (null? l) (null? m)) (reverse acc)"
    "            (loop (cdr l) (cdr m) (cons (f (car l) (car m)) acc))))))"
    "(define (for-each f l . ls)"
    "  (if (null? ls)"
    "      (let loop ((l l)) (if (pair? l) (begin (f (car l)) (loop (cdr l)))))"
    "      (let loop ((l l) (m (car ls)))"
    "        (if (and (pair? l) (pair? m)) (begin (f (car l) (car m)) (loop (cdr l) (cdr m)))))))"
    "(define (filter p l)"
    "  (let loop ((l l) (acc '()))"
    "    (cond ((null? l) (reverse acc)) ((p (car l)) (loop (cdr l) (cons (car l) acc)))"
    "          (else (loop (cdr l) acc)))))"
    "(define (fold-left f acc l) (if (null? l) acc (fold-left f (f acc (car l)) (cdr l))))"
    "(define (fold-right f acc l) (if (null? l) acc (f (car l) (fold-right f acc (cdr l)))))"
    "(define (list-tail l k) (if (= k 0) l (list-tail (cdr l) (- k 1))))"
    "(define (list-ref l k) (car (list-tail l k)))"
    "(define (list-copy l) (fold-right cons '() l))"
    "(define (last-pair l) (if (pair? (cdr l)) (last-pair (cdr l)) l))"
    "(define (iota n . start)"
    "  (let ((s (if (null? start) 0 (car start))))"
    "    (let loop ((i (- n 1)) (acc '())) (if (< i 0) acc (loop (- i 1) (cons (+ s i) acc))))))"
    "(define (vector-fill! v x)"
    "  (let loop ((i 0)) (when (< i (vector-length v)) (vector-set! v i x) (loop (+ i 1)))))"
    "(define (vector-map f v) (list->vector (map f (vector->list v))))"
    "(define (sort l less?)"
    "  (define (merge a b)"
    "    (cond ((null? a) b) ((null? b) a)"
    "          ((less? (car b) (car a)) (cons (car b) (merge a (cdr b))))"
    "          (else (cons (car a) (merge (cdr a) b)))))"
    "  (define (split l a b) (if (null? l) (cons a b) (split (cdr l) b (cons (car l) a))))"
    "  (if (or (null? l) (null? (cdr l))) l"
    "      (let ((halves (split l '() '())))"
    "        (merge (sort (car halves) less?) (sort (cdr halves) less?)))))";

void vm_init(void) {
    r_env = r_kont = r_val = r_args = r_fn = r_t1 = r_t2 = r_t3 = r_form = V_NIL;
    Value *regs[] = {&r_env, &r_kont, &r_val, &r_args, &r_fn, &r_t1, &r_t2, &r_t3, &r_form};
    for (size_t i = 0; i < sizeof regs / sizeof regs[0]; i++) gc_root(regs[i]);
    argcap_ = 16;
    argc_ = 0;
    argv_ = malloc(argcap_ * sizeof *argv_);
    gc_root_array(&argv_, &argc_);
    vm_steps = 0;
    compile_init();
    nprims = (int)(sizeof prims / sizeof prims[0]);
    for (int i = 0; i < nprims; i++) {
        int g = global_index(intern(prims[i].name));
        g_vals[g] = MAKE_PRIM(i);
    }
    if (vm_run(prelude)) {
        fprintf(stderr, "prelude: %s\n", rt_errmsg);
        abort();
    }
}

void vm_shutdown(void) {
    compile_shutdown();
    free(argv_);
    argv_ = NULL;
    argc_ = argcap_ = 0;
    buf_free(&vm_out);
    vm_flush_to = NULL;
}

int vm_run(const char *src) {
    size_t pos = 0;
    ErrHandler h = {.prev = rt_handler, .shadow = gc_nshadow};
    rt_handler = &h;
    if (setjmp(h.jb)) {
        rt_handler = h.prev;
        r_kont = r_env = r_args = r_fn = r_t1 = r_t2 = r_t3 = r_form = V_NIL;
        argc_ = 0;
        return 1;
    }
    for (;;) {
        r_form = read_datum(src, &pos);
        if (r_form == V_EOF) break;
        Node *node = compile_toplevel(r_form);
        r_env = r_kont = V_NIL;
        run(node);
    }
    r_form = V_NIL;
    rt_handler = h.prev;
    return 0;
}

void vm_oom_to_error(const char *msg) { rt_error("%s", msg); }

Value vm_global(const char *name) {
    Value s = intern(name);
    for (size_t i = 0; i < g_count; i++)
        if (g_syms[i] == s) return g_vals[i];
    return V_UNBOUND;
}

int vm_nglobals(void) { return (int)g_count; }
