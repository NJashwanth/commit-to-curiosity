/* The interpreter, run under every collector. */
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "util.h"
#include "../src/interp.h"

static void vm_setup(const GcConfig *cfg) {
    tg_setup_cfg(cfg);
    vm_init();
}

static void vm_teardown(void) {
    vm_shutdown();
    tg_teardown();
}

/* Runs src and returns its output, or "error: ..." */
static char out_buf[8192];
static const char *run(const char *src) {
    vm_out.n = 0;
    if (vm_out.s) vm_out.s[0] = 0;
    int err = vm_run(src);
    if (err) snprintf(out_buf, sizeof out_buf, "error: %s", rt_errmsg);
    else snprintf(out_buf, sizeof out_buf, "%s", vm_out.s ? vm_out.s : "");
    return out_buf;
}

static const char *programs[][2] = {
    {"(display (+ 1 2 3))", "6"},
    {"(display (- 10 3 2)) (display (- 5)) (display (* 2 3 4))", "5-524"},
    {"(display (list (quotient 17 5) (remainder -17 5) (modulo -17 5) (modulo 17 -5)))",
     "(3 -2 3 -3)"},
    {"(define (fact n) (if (= n 0) 1 (* n (fact (- n 1))))) (display (fact 20))",
     "2432902008176640000"},
    {"(define (fib n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))) (display (fib 20))", "6765"},
    {"(display (let loop ((i 0) (acc 0)) (if (= i 100000) acc (loop (+ i 1) (+ acc i)))))",
     "4999950000"},
    {"(display (let* ((x 1) (y (+ x 1)) (z (* y 2))) (list x y z)))", "(1 2 4)"},
    {"(display (letrec ((even? (lambda (n) (if (= n 0) #t (odd? (- n 1)))))"
     "                  (odd? (lambda (n) (if (= n 0) #f (even? (- n 1))))))"
     "  (list (even? 1000) (odd? 7))))",
     "(#t #t)"},
    {"(define (f . xs) xs) (define (g a b . c) (list a b c)) (display (list (f) (f 1 2) (g 1 2) (g 1 2 3 4)))",
     "(() (1 2) (1 2 ()) (1 2 (3 4)))"},
    {"(display (apply + 1 2 '(3 4 5))) (display (apply list '()))"
     " (display (apply (lambda (a . r) (list a r)) 1 '(2 3)))",
     "15()(1 (2 3))"},
    {"(display (map (lambda (x) (* x x)) '(1 2 3))) (display (map + '(1 2) '(10 20 30)))",
     "(1 4 9)(11 22)"},
    {"(for-each (lambda (x y) (display (+ x y))) '(1 2) '(3 4)) (for-each display '(a b))", "46ab"},
    {"(display (filter odd? (iota 10))) (display (fold-left + 0 (iota 5 1)))"
     " (display (fold-right cons '() '(1 2)))",
     "(1 3 5 7 9)15(1 2)"},
    {"(display (sort '(5 3 9 1 4 1) <))", "(1 1 3 4 5 9)"},
    {"(define v (make-vector 3 0)) (vector-set! v 1 'x) (vector-fill! v 7) (vector-set! v 0 'a)"
     " (display v) (display (vector-length v)) (display (vector->list (vector 1 2)))"
     " (display (list->vector '(1 (2))))",
     "#(a 7 7)3(1 2)#(1 (2))"},
    {"(write \"a\\\"b\") (display (string-append \"ab\" \"cd\")) (display (string-length \"hello\"))"
     " (write (symbol->string 'sym)) (write (string->symbol \"x y\")) (display (number->string -42))"
     " (display (string=? \"a\" \"a\"))",
     "\"a\\\"b\"abcd5\"sym\"x y-42#t"},
    {"(display (list (eq? 'a 'a) (eq? '(1) '(1)) (equal? '(1 #(2 \"x\")) '(1 #(2 \"x\")))"
     " (equal? \"ab\" \"abc\") (equal? #(1) #(2)) (equal? 1 'a)))",
     "(#t #f #t #f #f #f)"},
    {"(display (list (memq 'c '(a b c d)) (member '(1) '((0) (1) (2))) (assq 'b '((a 1) (b 2)))"
     " (assoc \"k\" '((\"k\" . v))) (memq 'z '(a)) (assq 'z '()) (member 9 '()) (assoc 1 '())))",
     "((c d) ((1) (2)) (b 2) (k . v) #f #f #f #f)"},
    {"(display (cond ((assv 2 '((1 . a) (2 . b))) => 5) (else 0)))", "error: unbound variable: =>"},
    {"(display (cond (#f 1) ((+ 1 1)) (else 3))) (display (cond (#f 1)))", "2"},
    {"(display (list (and) (or) (and 1 2) (or #f 3) (and 1 #f 3) (or #f #f)))", "(#t #f 2 3 #f #f)"},
    {"(define x 1) (set! x (+ x 1)) (when (= x 2) (display 'yes) (display 'two))"
     " (unless (= x 2) (display 'no)) (display (if #f #f))",
     "yestwo"},
    {"(define (counter) (let ((n 0)) (lambda () (set! n (+ n 1)) n)))"
     " (define c (counter)) (c) (c) (display (c))",
     "3"},
    {"(define (f) (define a 1) (define (g) (+ a 1)) (g)) (display (f))", "2"},
    {"(display (call/cc (lambda (k) (+ 1 (k 42)))))", "42"},
    {"(define (test) (define r '()) (define k2 #f)"
     " (set! r (cons (call-with-current-continuation (lambda (k) (set! k2 k) 1)) r))"
     " (if (< (length r) 3) (k2 (+ (length r) 1))) r) (display (test))",
     "(3 2 1)"},
    {"(define (gen-list lst) (define return #f)"
     "  (define (gen) (call/cc (lambda (r) (set! return r)"
     "     (for-each (lambda (x) (call/cc (lambda (k) (set! gen (lambda () (call/cc (lambda (r2) (set! return r2) (k #f))))) (return x)))) lst)"
     "     (return 'done))))"
     "  (lambda () (gen)))"
     " (define g (gen-list '(a b c))) (display (list (g) (g) (g) (g)))",
     "(a b c done)"},
    {"(display (list (abs -5) (min 3 1 2) (max 3 1 2) (zero? 0) (even? 4) (odd? 4) (not #f)))",
     "(5 1 3 #t #t #f #t)"},
    {"(display (list (null? '()) (pair? '(1)) (list? '(1 2)) (list? '(1 . 2)) (number? 1)"
     " (symbol? 'a) (string? \"s\") (vector? #(1)) (boolean? #f) (procedure? car)"
     " (procedure? (lambda () 1)) (procedure? 1)))",
     "(#t #t #t #f #t #t #t #t #t #t #t #f)"},
    {"(display (list (cadr '(1 2 3)) (cddr '(1 2 3)) (caar '((1))) (cdar '((1 . 2))) (caddr '(1 2 3))))",
     "(2 (3) 1 2 3)"},
    {"(define p (cons 1 2)) (set-car! p 'a) (set-cdr! p '(b)) (display p)"
     " (display (append '(1) '(2 3) '() '(4) 5)) (display (append)) (display (reverse '(1 2 3)))",
     "(a b)(1 2 3 4 . 5)()(3 2 1)"},
    {"(display (list (list-tail '(1 2 3) 1) (list-ref '(a b c) 2) (list-copy '(1 2)) (last-pair '(1 2 3))))",
     "((2 3) c (1 2) (3))"},
    {"(display (length '(1 2 3))) (display (list (< 1 2 3) (< 1 3 2) (> 3 2) (<= 1 1) (>= 1 2) (= 1 1 1)))",
     "3(#t #f #t #t #f #t)"},
    {"(display (begin)) (display (let () 5)) (display ((lambda (x) x) 'id)) (display (vector-map (lambda (x) (+ x 1)) #(1 2)))",
     "5id#(2 3)"},
    {"(display car) (display call/cc) (display (call/cc (lambda (k) k)))",
     "#<primitive 35>#<primitive 1>#<continuation>"},
    {"(define (loop n) (if (> n 0) (loop (- n 1)) 'done)) (display (loop 1000000))", "done"},
    {"(gc) (display (> (heap-used) 0)) (display (> (gc-count) 0))", "#t#t"},
};

TEST(vm_programs_under_every_collector) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 4 << 20, .poison = 1};
        vm_setup(&cfg);
        for (size_t i = 0; i < sizeof programs / sizeof programs[0]; i++)
            CHECK_STR(run(programs[i][0]), programs[i][1]);
        vm_teardown();
    }
}

TEST(vm_programs_under_stress) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 4 << 20, .poison = 1, .stress = 3,
                        .verify = 0};
        vm_setup(&cfg);
        for (size_t i = 0; i < sizeof programs / sizeof programs[0]; i++) {
            if (strstr(programs[i][0], "1000000") || strstr(programs[i][0], "100000)")) continue;
            if (strstr(programs[i][0], "fib 20")) continue;
            CHECK_STR(run(programs[i][0]), programs[i][1]);
        }
        vm_teardown();
    }
}

TEST(vm_verified_stress_small_program) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 1 << 20, .poison = 1, .stress = 1,
                        .verify = 1};
        vm_setup(&cfg);
        CHECK_STR(run("(define (build n) (if (= n 0) '() (cons (make-vector 2 n) (build (- n 1)))))"
                      "(define l (build 30)) (set-car! (cdr l) (list 'x (apply + (map (lambda (v) (vector-ref v 0)) l))))"
                      "(display (cadr l))"),
                  "(x 465)");
        vm_teardown();
    }
}

static const char *errors[][2] = {
    {"(car 1)", "car: expected a pair, got 1"},
    {"(undefined-thing)", "unbound variable: undefined-thing"},
    {"(set! nope 1)", "set!: unbound variable: nope"},
    {"(1 2)", "not a procedure: 1"},
    {"((lambda (x) x))", "lambda: expected 1 argument, got 0"},
    {"((lambda (x . y) x))", "lambda: expected at least 1 argument, got 0"},
    {"(define (two a b) a) (two 1)", "two: expected 2 arguments, got 1"},
    {"(car)", "car: wrong number of arguments (0)"},
    {"(+ 'a 1)", "+: expected an integer, got a"},
    {"(quotient 1 0)", "quotient: division by zero"},
    {"(* 4611686018427387903 2)", "*: integer overflow"},
    {"(+ 4611686018427387903 1)", "+: integer overflow"},
    {"(- -4611686018427387904 1)", "-: integer overflow"},
    {"(- -4611686018427387904)", "-: integer overflow"},
    {"(vector-ref (vector 1) 5)", "vector-ref: index 5 out of range"},
    {"(vector-ref '(1) 0)", "vector-ref: expected a vector, got (1)"},
    {"(make-vector -1)", "make-vector: bad length -1"},
    {"(error \"bad thing:\" 'x \"y\")", "bad thing: x \"y\""},
    {"(length '(1 . 2))", "length: expected a list, got (1 . 2)"},
    {"(apply + 1)", "apply: the last argument must be a list"},
    {"((call/cc (lambda (k) k)) 1 2)", "continuation: expected 0 or 1 arguments, got 2"},
    {"(letrec ((a b) (b 1)) a)", "variable used before its definition"},
    {"(string-length 'a)", "string-length: expected a string, got a"},
    {"(symbol->string \"a\")", "symbol->string: expected a symbol, got \"a\""},
    {"(if)", "syntax: (if test then [else])"},
    {"(lambda (1) 1)", "syntax: a parameter must be a symbol"},
    {"(lambda (x . 1) 1)", "syntax: a rest parameter must be a symbol"},
    {"(lambda (x))", "syntax: (lambda params body...)"},
    {"(let ((x)) x)", "syntax: a let binding is (name value)"},
    {"(let loop)", "syntax: (let bindings body...)"},
    {"(let loop ((i 1)))", "syntax: (let name bindings body...)"},
    {"(let* ((x)) x)", "syntax: a let* binding is (name value)"},
    {"(let* ((x 1) (y)) x)", "syntax: a let* binding is (name value)"},
    {"(letrec ((x)) x)", "syntax: a letrec binding is (name value)"},
    {"(cond 1)", "syntax: a cond clause is (test body...)"},
    {"(cond (else 1) (#t 2))", "syntax: else must be the last cond clause"},
    {"(when)", "syntax: (when test body...)"},
    {"(set! 1 2)", "syntax: (set! name value)"},
    {"(quote)", "syntax: (quote datum)"},
    {"`(1)", "syntax: quasiquote is not supported"},
    {"(display (if 1 (define x 1)))", "syntax: define is only allowed at the top or start of a body"},
    {"(define)", "syntax: (define name value)"},
    {"(define 1 2)", "syntax: define needs a name"},
    {"(define x 1 2)", "syntax: (define name value)"},
    {"(define (f) 1 (define y 2) y)", "syntax: define after an expression in a body"},
    {"()", "syntax: () is not an expression"},
    {"(if . 1)", "syntax: improper list in a special form"},
    {"(display \"unterminated)", "read: unterminated string"},
};

TEST(vm_errors) {
    GcConfig cfg = {.kind = ALL_KINDS[0], .heap_bytes = 1 << 20};
    vm_setup(&cfg);
    for (size_t i = 0; i < sizeof errors / sizeof errors[0]; i++) {
        char want[300];
        snprintf(want, sizeof want, "error: %s", errors[i][1]);
        CHECK_STR(run(errors[i][0]), want);
    }
    /* The machine keeps working after an error, and keeps state. */
    CHECK_STR(run("(define kept 5) (car '())"), "error: car: expected a pair, got ()");
    CHECK_STR(run("(display kept)"), "5");
    CHECK(vm_global("kept") == MAKE_FIX(5));
    CHECK(vm_global("never-defined") == V_UNBOUND);
    CHECK(vm_nglobals() > 70);
    CHECK_EQ(gc_nshadow, 0);
    vm_teardown();
}

TEST(vm_deep_recursion_lives_on_the_heap) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 64 << 20};
        vm_setup(&cfg);
        /* 200,000 pending additions: no C stack involved. */
        CHECK_STR(run("(define (sum n) (if (= n 0) 0 (+ n (sum (- n 1))))) (display (sum 200000))"),
                  "20000100000");
        vm_teardown();
    }
}

TEST(vm_runaway_recursion_exhausts_the_heap_cleanly) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 512 << 10};
        vm_setup(&cfg);
        gc_oom_handler = NULL;
        gc_oom_handler = vm_oom_to_error;
        CHECK_CONTAINS(run("(define (down n) (+ 1 (down n))) (down 1)"), "error: heap exhausted");
        CHECK_STR(run("(display 'still-alive)"), "still-alive");
        gc_oom_handler = NULL;
        vm_teardown();
    }
}
