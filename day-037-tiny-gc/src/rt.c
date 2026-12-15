/* Objects, the symbol table, the reader and the printer. */
#include "rt.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

ErrHandler *rt_handler;
char rt_errmsg[512];

_Noreturn void rt_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(rt_errmsg, sizeof rt_errmsg, fmt, ap);
    va_end(ap);
    if (!rt_handler) {
        fprintf(stderr, "error: %s\n", rt_errmsg);
        exit(1);
    }
    gc_nshadow = rt_handler->shadow;
    longjmp(rt_handler->jb, 1);
}

/* ---- buffers ---- */

void buf_putc(Buf *b, char c) {
    if (b->n + 2 > b->cap) {
        b->cap = b->cap ? b->cap * 2 : 256;
        b->s = realloc(b->s, b->cap);
    }
    b->s[b->n++] = c;
    b->s[b->n] = 0;
}

void buf_puts(Buf *b, const char *s) {
    while (*s) buf_putc(b, *s++);
}

void buf_printf(Buf *b, const char *fmt, ...) {
    char tmp[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    buf_puts(b, tmp);
}

void buf_free(Buf *b) {
    free(b->s);
    b->s = NULL;
    b->n = b->cap = 0;
}

/* ---- objects ---- */

Value cons(Value car, Value cdr) {
    GC_PUSH(&car);
    GC_PUSH(&cdr);
    Value p = gc_alloc(T_PAIR, 2);
    GC_POP(2);
    CAR(p) = car;
    CDR(p) = cdr;
    return p;
}

Value make_string(const char *s, size_t len) {
    Value v = gc_alloc(T_STRING, 1 + (len + 8) / 8);
    FIELD(v, 0) = len;
    memcpy((char *)&FIELD(v, 1), s, len);
    return v;
}

const char *str_chars(Value s) { return (const char *)&FIELD(s, 1); }
size_t str_len(Value s) { return (size_t)FIELD(s, 0); }

Value make_vector(size_t n, Value fill) {
    GC_PUSH(&fill);
    Value v = gc_alloc(T_VECTOR, n + 1);
    GC_POP(1);
    FIELD(v, 0) = MAKE_FIX(n);
    for (size_t i = 0; i < n; i++) VREF(v, i) = fill;
    return v;
}

size_t vec_len(Value v) { return (size_t)FIX(FIELD(v, 0)); }

int is_list(Value v) {
    Value slow = v;
    for (;;) {
        if (v == V_NIL) return 1;
        if (!is_type(v, T_PAIR)) return 0;
        v = CDR(v);
        if (v == V_NIL) return 1;
        if (!is_type(v, T_PAIR)) return 0;
        v = CDR(v);
        slow = CDR(slow);
        if (v == slow) return 0;
    }
}

size_t list_length(Value v) {
    size_t n = 0;
    for (; is_type(v, T_PAIR); v = CDR(v)) n++;
    return n;
}

/* ---- symbols: open addressing, keyed by the name's hash, so moving a
 * symbol never changes where it lives in the table ---- */

static Value *symtab;
static size_t symcap, symcount;

static uint64_t hash_bytes(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
    return h & 0x3fffffffffffffull;
}

const char *sym_name(Value sym) { return str_chars(FIELD(sym, 0)); }

void rt_init(void) {
    symcap = 1024;
    symcount = 0;
    symtab = calloc(symcap, sizeof *symtab);
    gc_root_array(&symtab, &symcap);
}

void rt_shutdown(void) {
    free(symtab);
    symtab = NULL;
    symcap = symcount = 0;
}

static void sym_grow(void) {
    size_t ncap = symcap * 2;
    Value *nt = calloc(ncap, sizeof *nt);
    for (size_t i = 0; i < symcap; i++) {
        Value s = symtab[i];
        if (!s) continue;
        size_t j = (size_t)FIX(FIELD(s, 1)) & (ncap - 1);
        while (nt[j]) j = (j + 1) & (ncap - 1);
        nt[j] = s;
    }
    free(symtab);
    symtab = nt;
    symcap = ncap;
}

Value intern_n(const char *name, size_t len) {
    uint64_t h = hash_bytes(name, len);
    size_t j = (size_t)h & (symcap - 1);
    for (; symtab[j]; j = (j + 1) & (symcap - 1)) {
        Value s = symtab[j];
        Value str = FIELD(s, 0);
        if ((uint64_t)FIX(FIELD(s, 1)) == h && str_len(str) == len &&
            memcmp(str_chars(str), name, len) == 0)
            return s;
    }
    Value str = make_string(name, len);
    GC_PUSH(&str);
    Value sym = gc_alloc(T_SYMBOL, 2);
    GC_POP(1);
    FIELD(sym, 0) = str;
    FIELD(sym, 1) = MAKE_FIX(h);
    symtab[j] = sym;   /* j is still the free slot: allocation never rehashes */
    if (++symcount * 2 > symcap) sym_grow();
    return sym;
}

Value intern(const char *name) { return intern_n(name, strlen(name)); }

/* ---- reader ---- */

static void skip_space(const char *t, size_t *pos) {
    for (;;) {
        while (t[*pos] && isspace((unsigned char)t[*pos])) (*pos)++;
        if (t[*pos] == ';') {
            while (t[*pos] && t[*pos] != '\n') (*pos)++;
        } else if (t[*pos] == '#' && t[*pos + 1] == '|') {
            *pos += 2;
            while (t[*pos] && !(t[*pos] == '|' && t[*pos + 1] == '#')) (*pos)++;
            if (t[*pos]) *pos += 2;
        } else {
            return;
        }
    }
}

static int delimiter(char c) {
    return !c || isspace((unsigned char)c) || c == '(' || c == ')' || c == '[' || c == ']' || c == '"' || c == ';' ||
           c == '\'';
}

static Value read_list(const char *t, size_t *pos, char close) {
    Value head = V_NIL, tail = V_NIL, item = V_NIL;
    GC_PUSH(&head);
    GC_PUSH(&tail);
    GC_PUSH(&item);
    for (;;) {
        skip_space(t, pos);
        char c = t[*pos];
        if (!c) rt_error("read: unexpected end of input in a list");
        if (c == ')' || c == ']') {
            if (c != close) rt_error("read: mismatched '%c'", c);
            (*pos)++;
            break;
        }
        if (c == '.' && delimiter(t[*pos + 1])) {
            if (head == V_NIL) rt_error("read: '.' at the start of a list");
            (*pos)++;
            item = read_datum(t, pos);
            if (item == V_EOF) rt_error("read: unexpected end of input after '.'");
            gc_write(tail, 1, item);
            skip_space(t, pos);
            if (t[*pos] != close) rt_error("read: expected '%c' after the dotted tail", close);
            (*pos)++;
            break;
        }
        item = read_datum(t, pos);
        Value p = cons(item, V_NIL);
        if (head == V_NIL) head = p;
        else gc_write(tail, 1, p);
        tail = p;
    }
    GC_POP(3);
    return head;
}

static Value list_to_vector(Value lst) {
    GC_PUSH(&lst);
    size_t n = list_length(lst);
    Value v = make_vector(n, V_NIL);
    GC_POP(1);
    for (size_t i = 0; i < n; i++, lst = CDR(lst)) gc_write(v, i + 1, CAR(lst));
    return v;
}

Value read_datum(const char *t, size_t *pos) {
    skip_space(t, pos);
    char c = t[*pos];
    if (!c) return V_EOF;
    if (c == '(' || c == '[') {
        (*pos)++;
        return read_list(t, pos, c == '(' ? ')' : ']');
    }
    if (c == ')' || c == ']') rt_error("read: unexpected '%c'", c);
    if (c == '\'' || c == '`' || c == ',') {
        const char *name = c == '\'' ? "quote" : c == '`' ? "quasiquote" : "unquote";
        (*pos)++;
        if (c == ',' && t[*pos] == '@') {
            name = "unquote-splicing";
            (*pos)++;
        }
        Value d = read_datum(t, pos);
        if (d == V_EOF) rt_error("read: unexpected end of input after a quote");
        GC_PUSH(&d);
        Value sym = intern(name);
        GC_PUSH(&sym);
        Value tail = cons(d, V_NIL);
        Value r = cons(sym, tail);
        GC_POP(2);
        return r;
    }
    if (c == '"') {
        Buf b = {0};
        (*pos)++;
        while (t[*pos] != '"') {
            char ch = t[*pos];
            if (!ch) {
                buf_free(&b);
                rt_error("read: unterminated string");
            }
            if (ch == '\\') {
                ch = t[++*pos];
                ch = ch == 'n' ? '\n' : ch == 't' ? '\t' : ch;
            }
            buf_putc(&b, ch);
            (*pos)++;
        }
        (*pos)++;
        Value s = make_string(b.s ? b.s : "", b.n);
        buf_free(&b);
        return s;
    }
    if (c == '#') {
        char d = t[*pos + 1];
        if (d == '(') {
            *pos += 2;
            return list_to_vector(read_list(t, pos, ')'));
        }
        if ((d == 't' || d == 'f') && delimiter(t[*pos + 2])) {
            *pos += 2;
            return d == 't' ? V_TRUE : V_FALSE;
        }
        if (strncmp(t + *pos, "#true", 5) == 0 && delimiter(t[*pos + 5])) {
            *pos += 5;
            return V_TRUE;
        }
        if (strncmp(t + *pos, "#false", 6) == 0 && delimiter(t[*pos + 6])) {
            *pos += 6;
            return V_FALSE;
        }
        rt_error("read: unknown syntax '#%c'", d);
    }
    size_t start = *pos;
    while (!delimiter(t[*pos])) (*pos)++;
    size_t len = *pos - start;
    const char *tok = t + start;
    /* An integer, if every character fits. */
    size_t i = (tok[0] == '-' || tok[0] == '+') && len > 1 ? 1 : 0;
    int numeric = i < len;
    for (size_t k = i; k < len; k++)
        if (!isdigit((unsigned char)tok[k])) numeric = 0;
    if (numeric) {
        int64_t n = 0, limit = tok[0] == '-' ? FIX_MAX + 1 : FIX_MAX;
        for (size_t k = i; k < len; k++) {
            if (__builtin_mul_overflow(n, 10, &n) || __builtin_add_overflow(n, tok[k] - '0', &n) ||
                n > limit)
                rt_error("read: integer too large: %.*s", (int)len, tok);
        }
        return MAKE_FIX(tok[0] == '-' ? -n : n);
    }
    return intern_n(tok, len);
}

/* ---- printer ---- */

static void print_string(Buf *b, Value s, int write) {
    const char *p = str_chars(s);
    size_t n = str_len(s);
    if (!write) {
        for (size_t i = 0; i < n; i++) buf_putc(b, p[i]);
        return;
    }
    buf_putc(b, '"');
    for (size_t i = 0; i < n; i++) {
        if (p[i] == '"' || p[i] == '\\') buf_putc(b, '\\');
        if (p[i] == '\n') {
            buf_puts(b, "\\n");
            continue;
        }
        buf_putc(b, p[i]);
    }
    buf_putc(b, '"');
}

void print_value(Buf *b, Value v, int write) {
    if (IS_FIXNUM(v)) {
        buf_printf(b, "%lld", (long long)FIX(v));
        return;
    }
    switch (v) {
    case V_NIL: buf_puts(b, "()"); return;
    case V_TRUE: buf_puts(b, "#t"); return;
    case V_FALSE: buf_puts(b, "#f"); return;
    case V_UNSPEC: return;
    case V_EOF: buf_puts(b, "#<eof>"); return;
    case V_UNBOUND: buf_puts(b, "#<unbound>"); return;
    }
    if (IS_PRIM(v)) {
        buf_printf(b, "#<primitive %d>", PRIM_INDEX(v));
        return;
    }
    switch (TYPE_OF(v)) {
    case T_PAIR: {
        buf_putc(b, '(');
        size_t count = 0;
        for (;;) {
            print_value(b, CAR(v), write);
            v = CDR(v);
            if (v == V_NIL) break;
            if (!is_type(v, T_PAIR)) {
                buf_puts(b, " . ");
                print_value(b, v, write);
                break;
            }
            if (++count > 1000000) {
                buf_puts(b, " ...");
                break;
            }
            buf_putc(b, ' ');
        }
        buf_putc(b, ')');
        return;
    }
    case T_VECTOR: {
        buf_puts(b, "#(");
        for (size_t i = 0, n = vec_len(v); i < n; i++) {
            if (i) buf_putc(b, ' ');
            print_value(b, VREF(v, i), write);
        }
        buf_putc(b, ')');
        return;
    }
    case T_STRING: print_string(b, v, write); return;
    case T_SYMBOL: buf_puts(b, sym_name(v)); return;
    case T_CLOSURE: buf_puts(b, "#<procedure>"); return;
    case T_KONT: buf_puts(b, "#<continuation>"); return;
    default: buf_printf(b, "#<%s>", type_name(TYPE_OF(v))); return;
    }
}

char *value_to_cstr(Value v, int write) {
    Buf b = {0};
    print_value(&b, v, write);
    if (!b.s) {
        b.s = malloc(1);
        b.s[0] = 0;
    }
    return b.s;
}
