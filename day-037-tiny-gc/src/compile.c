/* From s-expressions to nodes. Variables are resolved at compile time to a
 * (depth, index) pair in the frame chain or to a global slot, and derived
 * forms (let, let*, letrec, named let, cond, when, unless, internal define)
 * become plain lambdas, calls, ifs and assignments.
 *
 * Compiling never allocates on the heap, so the form being compiled cannot
 * move under the compiler's feet. Quoted data go into a rooted pool. */
#include <stdlib.h>
#include <string.h>

#include "interp.h"

Value *g_vals, *g_syms, *consts;
size_t g_count, g_cap, const_count;
static size_t const_cap;
Node **lambdas;
int nlambdas;
static int cap_lambdas;
Node **nodes;
int nnodes;
static int cap_nodes;

enum {
    S_QUOTE, S_IF, S_DEFINE, S_SET, S_LAMBDA, S_BEGIN, S_LET, S_LETSTAR, S_LETREC,
    S_LETRECSTAR, S_COND, S_ELSE, S_AND, S_OR, S_WHEN, S_UNLESS, S_QUASI, NSF
};
static const char *const sf_names[NSF] = {
    "quote", "if", "define", "set!", "lambda", "begin", "let", "let*", "letrec",
    "letrec*", "cond", "else", "and", "or", "when", "unless", "quasiquote",
};
static Value sf[NSF];
static Value *sf_ptr = sf;
static size_t sf_count;

typedef struct Scope {
    Value *names;       /* slot names: parameters, then internal defines */
    int n;
    struct Scope *parent;
} Scope;

void compile_init(void) {
    g_count = const_count = 0;
    g_cap = 64;
    const_cap = 64;
    g_vals = malloc(g_cap * sizeof *g_vals);
    g_syms = malloc(g_cap * sizeof *g_syms);
    consts = malloc(const_cap * sizeof *consts);
    gc_root_array(&g_vals, &g_count);
    gc_root_array(&g_syms, &g_count);
    gc_root_array(&consts, &const_count);
    sf_count = 0;
    gc_root_array(&sf_ptr, &sf_count);
    for (int i = 0; i < NSF; i++) {
        sf[i] = intern(sf_names[i]);
        sf_count = (size_t)i + 1;
    }
}

static void free_node(Node *n) {
    free(n->kids);
    free(n->name);
    free(n);
}

void compile_shutdown(void) {
    for (int i = 0; i < nnodes; i++) free_node(nodes[i]);
    free(nodes);
    free(lambdas);
    free(g_vals);
    free(g_syms);
    free(consts);
    nodes = NULL;
    lambdas = NULL;
    g_vals = g_syms = consts = NULL;
    nnodes = cap_nodes = nlambdas = cap_lambdas = 0;
    g_count = g_cap = const_count = const_cap = 0;
}

static Node *new_node(NodeKind kind, int nkids) {
    Node *n = calloc(1, sizeof *n);
    n->kind = kind;
    n->cidx = -1;
    n->nkids = nkids;
    if (nkids) n->kids = calloc((size_t)nkids, sizeof *n->kids);
    if (nnodes == cap_nodes) {
        cap_nodes = cap_nodes ? cap_nodes * 2 : 256;
        nodes = realloc(nodes, (size_t)cap_nodes * sizeof *nodes);
    }
    n->id = nnodes;
    nodes[nnodes++] = n;
    return n;
}

int global_index(Value sym) {
    for (size_t i = 0; i < g_count; i++)
        if (g_syms[i] == sym) return (int)i;
    if (g_count == g_cap) {
        g_cap *= 2;
        g_vals = realloc(g_vals, g_cap * sizeof *g_vals);
        g_syms = realloc(g_syms, g_cap * sizeof *g_syms);
    }
    g_syms[g_count] = sym;
    g_vals[g_count] = V_UNBOUND;
    return (int)g_count++;
}

static Node *make_const(Value v) {
    Node *n = new_node(N_CONST, 0);
    if (IS_PTR(v)) {
        if (const_count == const_cap) {
            const_cap *= 2;
            consts = realloc(consts, const_cap * sizeof *consts);
        }
        consts[const_count] = v;
        n->cidx = (int)const_count++;
    } else {
        n->value = v;
    }
    return n;
}

static int nth_len(Value v) {
    if (!is_list(v)) rt_error("syntax: improper list in a special form");
    return (int)list_length(v);
}

static Value nth(Value lst, int i) {
    while (i--) lst = CDR(lst);
    return CAR(lst);
}

static Node *compile(Value x, Scope *sc, int toplevel);
static Node *compile_body(Value forms, Scope *sc, const char *what);

static Node *compile_var(Value sym, Scope *sc, int set) {
    int depth = 0;
    for (Scope *s = sc; s; s = s->parent, depth++)
        for (int i = 0; i < s->n; i++)
            if (s->names[i] == sym) {
                Node *n = new_node(set ? N_SETLOCAL : N_LOCAL, set);
                n->depth = depth;
                n->index = i;
                return n;
            }
    Node *n = new_node(set ? N_SETGLOBAL : N_GLOBAL, set);
    n->gidx = global_index(sym);
    return n;
}

static Node *compile_seq(Value forms, Scope *sc, int toplevel) {
    int n = nth_len(forms);
    if (n == 1) return compile(CAR(forms), sc, toplevel);
    Node *s = new_node(N_SEQ, n);
    for (int i = 0; i < n; i++, forms = CDR(forms)) s->kids[i] = compile(CAR(forms), sc, toplevel);
    return s;
}

/* A lambda whose frame holds params, then `extra` more slots named by the
 * caller. `params` is a proper or dotted list of symbols. */
static Node *new_lambda(Value params, Value *extra, int nextra, Scope *sc, Scope *out) {
    int np = 0, rest = 0;
    Value p = params;
    for (; is_type(p, T_PAIR); p = CDR(p)) {
        if (!is_type(CAR(p), T_SYMBOL)) rt_error("syntax: a parameter must be a symbol");
        np++;
    }
    if (p != V_NIL) {
        if (!is_type(p, T_SYMBOL)) rt_error("syntax: a rest parameter must be a symbol");
        rest = 1;
    }
    Node *l = new_node(N_LAMBDA, 0);
    l->nparams = np + rest;
    l->rest = rest;
    out->n = np + rest + nextra;
    out->names = malloc(((size_t)out->n + 1) * sizeof(Value));
    out->parent = sc;
    int i = 0;
    for (p = params; is_type(p, T_PAIR); p = CDR(p)) out->names[i++] = CAR(p);
    if (rest) out->names[i++] = p;
    for (int k = 0; k < nextra; k++) out->names[i++] = extra[k];
    l->nslots = out->n;
    if (nlambdas == cap_lambdas) {
        cap_lambdas = cap_lambdas ? cap_lambdas * 2 : 64;
        lambdas = realloc(lambdas, (size_t)cap_lambdas * sizeof *lambdas);
    }
    l->lid = nlambdas;
    lambdas[nlambdas++] = l;
    return l;
}

static int is_define(Value f) { return is_type(f, T_PAIR) && CAR(f) == sf[S_DEFINE]; }

static Value define_name(Value f) {
    if (nth_len(f) < 2) rt_error("syntax: (define name value)");
    Value target = nth(f, 1);
    if (is_type(target, T_PAIR)) target = CAR(target);
    if (!is_type(target, T_SYMBOL)) rt_error("syntax: define needs a name");
    return target;
}

/* (lambda params body...) with internal defines turned into frame slots. */
static Node *compile_lambda(Value params, Value body, Scope *sc, const char *name) {
    if (body == V_NIL) rt_error("syntax: a lambda body cannot be empty");
    int ndef = 0;
    for (Value b = body; is_type(b, T_PAIR) && is_define(CAR(b)); b = CDR(b)) ndef++;
    Value *defs = malloc(((size_t)ndef + 1) * sizeof(Value));
    int k = 0;
    for (Value b = body; k < ndef; b = CDR(b)) defs[k++] = define_name(CAR(b));
    Scope inner;
    Node *l = new_lambda(params, defs, ndef, sc, &inner);
    free(defs);
    if (name) l->name = strdup(name);
    l->body = compile_body(body, &inner, "lambda");
    free(inner.names);
    return l;
}

static Node *compile_define_value(Value f, Scope *sc) {
    Value target = nth(f, 1);
    if (is_type(target, T_PAIR))
        return compile_lambda(CDR(target), CDR(CDR(f)), sc, sym_name(CAR(target)));
    if (nth_len(f) != 3) rt_error("syntax: (define name value)");
    Value e = nth(f, 2);
    if (is_type(e, T_PAIR) && CAR(e) == sf[S_LAMBDA] && nth_len(e) >= 3)
        return compile_lambda(nth(e, 1), CDR(CDR(e)), sc, sym_name(target));
    return compile(e, sc, 0);
}

/* Body forms: leading defines assign their slots, then the expressions. */
static Node *compile_body(Value forms, Scope *sc, const char *what) {
    int n = nth_len(forms);
    if (!n) rt_error("syntax: empty %s body", what);
    Node *s = new_node(N_SEQ, n);
    for (int i = 0; i < n; i++, forms = CDR(forms)) {
        Value f = CAR(forms);
        if (is_define(f)) {
            Node *set = compile_var(define_name(f), sc, 1);
            if (set->kind != N_SETLOCAL || set->depth != 0) rt_error("syntax: define after an expression in a body");
            set->kids[0] = compile_define_value(f, sc);
            s->kids[i] = set;
        } else {
            s->kids[i] = compile(f, sc, 0);
        }
    }
    if (n == 1) {
        Node *only = s->kids[0];
        s->nkids = 0;
        return only;
    }
    return s;
}

/* let: ((lambda (vars) body) inits). Named let: a one-slot frame for the
 * loop procedure, assigned, then called. */
static Node *compile_let(Value x, Scope *sc) {
    if (nth_len(x) < 3) rt_error("syntax: (let bindings body...)");
    Value name = V_FALSE;
    Value bindings = nth(x, 1), body = CDR(CDR(x));
    if (is_type(bindings, T_SYMBOL)) {
        name = bindings;
        if (nth_len(x) < 4) rt_error("syntax: (let name bindings body...)");
        bindings = nth(x, 2);
        body = CDR(CDR(CDR(x)));
    }
    int nb = nth_len(bindings);
    /* The variable names, as a C array turned into a list-free params set. */
    Value *vars = malloc(((size_t)nb + 1) * sizeof(Value));
    Value b = bindings;
    for (int i = 0; i < nb; i++, b = CDR(b)) {
        Value bind = CAR(b);
        if (!is_type(bind, T_PAIR) || nth_len(bind) != 2 || !is_type(CAR(bind), T_SYMBOL))
            rt_error("syntax: a let binding is (name value)");
        vars[i] = CAR(bind);
    }
    Node *call = new_node(N_CALL, nb + 1);
    if (name == V_FALSE) {
        Scope inner;
        Node *l = new_lambda(V_NIL, vars, nb, sc, &inner);
        l->nparams = nb;   /* the vars are parameters, not extra slots */
        l->body = compile_body(body, &inner, "let");
        free(inner.names);
        call->kids[0] = l;
        b = bindings;
        for (int i = 0; i < nb; i++, b = CDR(b)) call->kids[i + 1] = compile(nth(CAR(b), 1), sc, 0);
    } else {
        Scope outer, loop;
        Node *wrap = new_lambda(V_NIL, &name, 1, sc, &outer);
        Node *l = new_lambda(V_NIL, vars, nb, &outer, &loop);
        l->nparams = nb;
        l->name = strdup(sym_name(name));
        l->body = compile_body(body, &loop, "let");
        free(loop.names);
        Node *set = new_node(N_SETLOCAL, 1);
        set->depth = 0;
        set->index = 0;
        set->kids[0] = l;
        Node *inner_call = new_node(N_CALL, nb + 1);
        Node *ref = new_node(N_LOCAL, 0);
        ref->depth = 0;
        ref->index = 0;
        inner_call->kids[0] = ref;
        b = bindings;
        for (int i = 0; i < nb; i++, b = CDR(b))
            inner_call->kids[i + 1] = compile(nth(CAR(b), 1), &outer, 0);
        Node *seq = new_node(N_SEQ, 2);
        seq->kids[0] = set;
        seq->kids[1] = inner_call;
        wrap->body = seq;
        free(outer.names);
        call->nkids = 1;
        call->kids[0] = wrap;
    }
    free(vars);
    return call;
}

static Node *compile_letstar(Value bindings, Value body, Scope *sc) {
    if (bindings == V_NIL || CDR(bindings) == V_NIL) {
        Value *vars = NULL;
        int nb = bindings == V_NIL ? 0 : 1;
        Value var = nb ? CAR(CAR(bindings)) : V_NIL;
        if (nb && (!is_type(CAR(bindings), T_PAIR) || nth_len(CAR(bindings)) != 2))
            rt_error("syntax: a let* binding is (name value)");
        vars = &var;
        Scope inner;
        Node *l = new_lambda(V_NIL, vars, nb, sc, &inner);
        l->nparams = nb;
        l->body = compile_body(body, &inner, "let*");
        free(inner.names);
        Node *call = new_node(N_CALL, nb + 1);
        call->kids[0] = l;
        if (nb) call->kids[1] = compile(nth(CAR(bindings), 1), sc, 0);
        return call;
    }
    Value bind = CAR(bindings);
    if (!is_type(bind, T_PAIR) || nth_len(bind) != 2 || !is_type(CAR(bind), T_SYMBOL))
        rt_error("syntax: a let* binding is (name value)");
    Value var = CAR(bind);
    Scope inner;
    Node *l = new_lambda(V_NIL, &var, 1, sc, &inner);
    l->nparams = 1;
    l->body = compile_letstar(CDR(bindings), body, &inner);
    free(inner.names);
    Node *call = new_node(N_CALL, 2);
    call->kids[0] = l;
    call->kids[1] = compile(nth(bind, 1), sc, 0);
    return call;
}

/* letrec and letrec*: slots first, then assignments in order, then body. */
static Node *compile_letrec(Value x, Scope *sc) {
    if (nth_len(x) < 3) rt_error("syntax: (letrec bindings body...)");
    Value bindings = nth(x, 1);
    int nb = nth_len(bindings);
    Value *vars = malloc(((size_t)nb + 1) * sizeof(Value));
    Value b = bindings;
    for (int i = 0; i < nb; i++, b = CDR(b)) {
        if (!is_type(CAR(b), T_PAIR) || nth_len(CAR(b)) != 2 || !is_type(CAR(CAR(b)), T_SYMBOL))
            rt_error("syntax: a letrec binding is (name value)");
        vars[i] = CAR(CAR(b));
    }
    Scope inner;
    Node *l = new_lambda(V_NIL, vars, nb, sc, &inner);
    Node *seq = new_node(N_SEQ, nb + 1);
    b = bindings;
    for (int i = 0; i < nb; i++, b = CDR(b)) {
        Node *set = new_node(N_SETLOCAL, 1);
        set->index = i;
        Value e = nth(CAR(b), 1);
        if (is_type(e, T_PAIR) && CAR(e) == sf[S_LAMBDA] && nth_len(e) >= 3)
            set->kids[0] = compile_lambda(nth(e, 1), CDR(CDR(e)), &inner, sym_name(vars[i]));
        else
            set->kids[0] = compile(e, &inner, 0);
        seq->kids[i] = set;
    }
    seq->kids[nb] = compile_body(CDR(CDR(x)), &inner, "letrec");
    l->body = seq;
    free(inner.names);
    free(vars);
    Node *call = new_node(N_CALL, 1);
    call->kids[0] = l;
    return call;
}

static Node *compile_cond(Value clauses, Scope *sc) {
    if (clauses == V_NIL) return make_const(V_UNSPEC);
    Value c = CAR(clauses);
    if (!is_type(c, T_PAIR)) rt_error("syntax: a cond clause is (test body...)");
    if (CAR(c) == sf[S_ELSE]) {
        if (CDR(clauses) != V_NIL) rt_error("syntax: else must be the last cond clause");
        return compile_seq(CDR(c), sc, 0);
    }
    if (CDR(c) == V_NIL) {   /* (test): the test's value if true */
        Node *o = new_node(N_OR, 2);
        o->kids[0] = compile(CAR(c), sc, 0);
        o->kids[1] = compile_cond(CDR(clauses), sc);
        return o;
    }
    Node *n = new_node(N_IF, 3);
    n->kids[0] = compile(CAR(c), sc, 0);
    n->kids[1] = compile_seq(CDR(c), sc, 0);
    n->kids[2] = compile_cond(CDR(clauses), sc);
    return n;
}

static Node *compile(Value x, Scope *sc, int toplevel) {
    if (is_type(x, T_SYMBOL)) return compile_var(x, sc, 0);
    if (!is_type(x, T_PAIR)) {
        if (x == V_NIL) rt_error("syntax: () is not an expression");
        return make_const(x);
    }
    Value head = CAR(x);
    int len = nth_len(x);
    if (head == sf[S_QUOTE]) {
        if (len != 2) rt_error("syntax: (quote datum)");
        return make_const(nth(x, 1));
    }
    if (head == sf[S_IF]) {
        if (len != 3 && len != 4) rt_error("syntax: (if test then [else])");
        Node *n = new_node(N_IF, 3);
        n->kids[0] = compile(nth(x, 1), sc, 0);
        n->kids[1] = compile(nth(x, 2), sc, 0);
        n->kids[2] = len == 4 ? compile(nth(x, 3), sc, 0) : make_const(V_UNSPEC);
        return n;
    }
    if (head == sf[S_DEFINE]) {
        if (!toplevel) rt_error("syntax: define is only allowed at the top or start of a body");
        Value name = define_name(x);
        Node *n = new_node(N_DEFINE, 1);
        n->gidx = global_index(name);
        n->kids[0] = compile_define_value(x, sc);
        return n;
    }
    if (head == sf[S_SET]) {
        if (len != 3 || !is_type(nth(x, 1), T_SYMBOL)) rt_error("syntax: (set! name value)");
        Node *n = compile_var(nth(x, 1), sc, 1);
        n->kids[0] = compile(nth(x, 2), sc, 0);
        return n;
    }
    if (head == sf[S_LAMBDA]) {
        if (len < 3) rt_error("syntax: (lambda params body...)");
        return compile_lambda(nth(x, 1), CDR(CDR(x)), sc, NULL);
    }
    if (head == sf[S_BEGIN]) {
        if (len == 1) return make_const(V_UNSPEC);
        return compile_seq(CDR(x), sc, toplevel);
    }
    if (head == sf[S_LET]) return compile_let(x, sc);
    if (head == sf[S_LETSTAR]) {
        if (len < 3) rt_error("syntax: (let* bindings body...)");
        nth_len(nth(x, 1));
        return compile_letstar(nth(x, 1), CDR(CDR(x)), sc);
    }
    if (head == sf[S_LETREC] || head == sf[S_LETRECSTAR]) return compile_letrec(x, sc);
    if (head == sf[S_COND]) return compile_cond(CDR(x), sc);
    if (head == sf[S_AND] || head == sf[S_OR]) {
        if (len == 1) return make_const(head == sf[S_AND] ? V_TRUE : V_FALSE);
        if (len == 2) return compile(nth(x, 1), sc, 0);
        Node *n = new_node(head == sf[S_AND] ? N_AND : N_OR, len - 1);
        Value a = CDR(x);
        for (int i = 0; i < len - 1; i++, a = CDR(a)) n->kids[i] = compile(CAR(a), sc, 0);
        return n;
    }
    if (head == sf[S_WHEN] || head == sf[S_UNLESS]) {
        if (len < 3) rt_error("syntax: (when test body...)");
        Node *n = new_node(N_IF, 3);
        Node *body = compile_seq(CDR(CDR(x)), sc, 0);
        Node *none = make_const(V_UNSPEC);
        n->kids[0] = compile(nth(x, 1), sc, 0);
        n->kids[1] = head == sf[S_WHEN] ? body : none;
        n->kids[2] = head == sf[S_WHEN] ? none : body;
        return n;
    }
    if (head == sf[S_QUASI]) rt_error("syntax: quasiquote is not supported");
    Node *call = new_node(N_CALL, len);
    for (int i = 0; i < len; i++, x = CDR(x)) call->kids[i] = compile(CAR(x), sc, 0);
    return call;
}

Node *compile_toplevel(Value form) { return compile(form, NULL, 1); }
