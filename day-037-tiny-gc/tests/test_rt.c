/* Reader, printer and symbols. */
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "util.h"

static char *roundtrip(const char *src) {
    size_t pos = 0;
    Value v = read_datum(src, &pos);
    return value_to_cstr(v, 1);
}

#define CHECK_RT(src, want)                 \
    do {                                    \
        char *got_ = roundtrip(src);        \
        CHECK_STR(got_, want);              \
        free(got_);                         \
    } while (0)

TEST(rt_reads_and_writes_data) {
    tg_setup(GC_MARKSWEEP, 1 << 20);
    CHECK_RT("42", "42");
    CHECK_RT("-17", "-17");
    CHECK_RT("+5", "5");
    CHECK_RT("-", "-");
    CHECK_RT("foo-bar?", "foo-bar?");
    CHECK_RT("(1 2 3)", "(1 2 3)");
    CHECK_RT("  ( 1 ( 2 . 3 ) . 4 )", "(1 (2 . 3) . 4)");
    CHECK_RT("[a b]", "(a b)");
    CHECK_RT("()", "()");
    CHECK_RT("#t", "#t");
    CHECK_RT("#false", "#f");
    CHECK_RT("#true", "#t");
    CHECK_RT("'x", "(quote x)");
    CHECK_RT("`(a ,b ,@c)", "(quasiquote (a (unquote b) (unquote-splicing c)))");
    CHECK_RT("#(1 #(2) \"s\")", "#(1 #(2) \"s\")");
    CHECK_RT("\"a\\\"b\\nc\\\\\"", "\"a\\\"b\\nc\\\\\"");
    CHECK_RT("; comment\n #| block |# x", "x");
    CHECK_RT("4611686018427387903", "4611686018427387903");
    tg_teardown();
}

TEST(rt_display_and_misc_printing) {
    tg_setup(GC_MARKSWEEP, 1 << 20);
    size_t pos = 0;
    Value s = read_datum("\"tab\\there\"", &pos);
    char *d = value_to_cstr(s, 0);
    CHECK_STR(d, "tab\there");
    free(d);
    char *e = value_to_cstr(V_UNSPEC, 1);
    CHECK_STR(e, "");
    free(e);
    Buf b = {0};
    print_value(&b, V_EOF, 1);
    print_value(&b, V_UNBOUND, 1);
    print_value(&b, MAKE_PRIM(3), 1);
    CHECK_STR(b.s, "#<eof>#<unbound>#<primitive 3>");
    buf_free(&b);
    Value c = gc_alloc(T_CLOSURE, 2);
    Value k = gc_alloc(T_KONT, 1);
    Value f = gc_alloc(T_FRAME, 1);
    GC_PUSH(&k);
    GC_PUSH(&f);
    print_value(&b, c, 1);
    print_value(&b, k, 1);
    print_value(&b, f, 1);
    GC_POP(2);
    CHECK_STR(b.s, "#<procedure>#<continuation>#<frame>");
    buf_free(&b);
    tg_teardown();
}

TEST(rt_symbols_are_interned_across_collections) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 2 << 20);
        Value a = intern("alpha");
        gc_root(&a);
        char name[32];
        for (int i = 0; i < 5000; i++) {   /* forces the table to grow */
            snprintf(name, sizeof name, "sym%d", i);
            intern(name);
        }
        gc_collect(1);
        CHECK(intern("alpha") == a);
        CHECK_STR(sym_name(a), "alpha");
        Value b = intern("sym4999");
        CHECK(intern("sym4999") == b);
        tg_teardown();
    }
}

static const char *read_error(const char *src) {
    ErrHandler h = {.prev = rt_handler, .shadow = gc_nshadow};
    rt_handler = &h;
    if (setjmp(h.jb)) {
        rt_handler = h.prev;
        return rt_errmsg;
    }
    size_t pos = 0;
    read_datum(src, &pos);
    rt_handler = h.prev;
    return "no error";
}

TEST(rt_reader_errors) {
    tg_setup(GC_MARKSWEEP, 1 << 20);
    CHECK_CONTAINS(read_error("(1 2"), "end of input");
    CHECK_CONTAINS(read_error(")"), "unexpected ')'");
    CHECK_CONTAINS(read_error("(1 ]"), "mismatched");
    CHECK_CONTAINS(read_error("(. 1)"), "start of a list");
    CHECK_CONTAINS(read_error("(1 . 2 3)"), "dotted tail");
    CHECK_CONTAINS(read_error("(1 . "), "after '.'");
    CHECK_CONTAINS(read_error("\"abc"), "unterminated");
    CHECK_CONTAINS(read_error("#q"), "unknown syntax");
    CHECK_CONTAINS(read_error("'"), "after a quote");
    CHECK_CONTAINS(read_error("99999999999999999999"), "too large");
    CHECK_STR(read_error("ok"), "no error");
    CHECK_EQ(gc_nshadow, 0);
    tg_teardown();
}

TEST(rt_lists_and_helpers) {
    tg_setup(GC_MARKSWEEP, 1 << 20);
    Value l = tg_range_list(5);
    CHECK(is_list(l));
    CHECK_EQ(list_length(l), 5);
    CHECK(!is_list(cons(MAKE_FIX(1), MAKE_FIX(2))));
    CHECK(!is_list(MAKE_FIX(1)));
    Value c = cons(MAKE_FIX(1), V_NIL);
    gc_write(c, 1, c);
    CHECK(!is_list(c));
    Value c2 = cons(MAKE_FIX(1), V_NIL);
    GC_PUSH(&c2);
    Value c3 = cons(MAKE_FIX(2), c2);
    gc_write(c2, 1, c3);
    GC_POP(1);
    CHECK(!is_list(c3));
    CHECK(is_list(V_NIL));
    CHECK(!is_list(cons(V_NIL, cons(V_NIL, MAKE_FIX(3)))));
    CHECK_EQ(vec_len(make_vector(0, V_NIL)), 0);
    Buf b = {0};
    buf_printf(&b, "%d-%s", 7, "x");
    CHECK_STR(b.s, "7-x");
    buf_free(&b);
    tg_teardown();
}
