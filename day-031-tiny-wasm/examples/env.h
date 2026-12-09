/* The host functions twasm (and oracle/run.mjs) give every module as "env". */
#ifndef ENV_H
#define ENV_H
#define IMPORT(n) __attribute__((import_module("env"), import_name(n)))
#define EXPORT(n) __attribute__((export_name(n)))
#define NOINLINE __attribute__((noinline))

IMPORT("print_i32") void print_i32(int x);
IMPORT("print_i64") void print_i64(long long x);
IMPORT("putchar") void put_char(int c);
IMPORT("print_str") void print_str(const char *s, int n);
IMPORT("exit") void exit_with(int code);

static inline int str_len(const char *s) { int n = 0; while (s[n]) n++; return n; }
static inline void print(const char *s) { print_str(s, str_len(s)); }
#endif
