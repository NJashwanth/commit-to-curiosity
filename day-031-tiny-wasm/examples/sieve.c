/* Sieve of Eratosthenes over a static byte array: a memory-heavy loop. */
#include "env.h"

#define LIMIT 2000000
static unsigned char composite[LIMIT];

EXPORT("count_primes") int count_primes(int n) {
    if (n > LIMIT) n = LIMIT;
    for (int i = 0; i < n; i++) composite[i] = 0;
    int count = 0;
    for (int i = 2; i < n; i++) {
        if (composite[i]) continue;
        count++;
        for (long long j = (long long)i * i; j < n; j += i) composite[j] = 1;
    }
    return count;
}

EXPORT("_start") void start(void) {
    for (int n = 10; n <= 1000000; n *= 10) {
        print("primes below ");
        print_i32(n);
        print(": ");
        print_i32(count_primes(n));
        put_char('\n');
    }
}
