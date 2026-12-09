/* Naive recursive Fibonacci: a call-heavy benchmark. */
#include "env.h"

EXPORT("fib") int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

EXPORT("_start") void start(void) {
    for (int n = 0; n <= 25; n += 5) {
        print("fib(");
        print_i32(n);
        print(") = ");
        print_i32(fib(n));
        put_char('\n');
    }
}
