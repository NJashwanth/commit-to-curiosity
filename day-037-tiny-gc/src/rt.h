/* Runtime objects shared by the reader, printer and interpreter. */
#ifndef TGC_RT_H
#define TGC_RT_H

#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>

#include "gc.h"

/* Errors unwind to the innermost handler with longjmp. */
typedef struct ErrHandler {
    jmp_buf jb;
    struct ErrHandler *prev;
    size_t shadow;          /* shadow stack depth to restore */
} ErrHandler;
extern ErrHandler *rt_handler;
extern char rt_errmsg[512];
_Noreturn void rt_error(const char *fmt, ...);

/* A growable output buffer. */
typedef struct { char *s; size_t n, cap; } Buf;
void buf_putc(Buf *b, char c);
void buf_puts(Buf *b, const char *s);
void buf_printf(Buf *b, const char *fmt, ...);
void buf_free(Buf *b);

/* Objects. Every function that allocates may move any unrooted Value. */
Value cons(Value car, Value cdr);
Value make_string(const char *s, size_t len);
Value make_vector(size_t n, Value fill);
Value intern(const char *name);
Value intern_n(const char *name, size_t len);
const char *str_chars(Value s);
size_t str_len(Value s);
const char *sym_name(Value sym);
size_t vec_len(Value v);
#define CAR(p) FIELD(p, 0)
#define CDR(p) FIELD(p, 1)
#define VREF(v, i) FIELD(v, (i) + 1)
int is_list(Value v);
size_t list_length(Value v);

void rt_init(void);      /* symbol table; call after gc_init */
void rt_shutdown(void);

/* Reader: parses one datum from text, advancing *pos. Returns V_EOF at the
 * end of the text. */
Value read_datum(const char *text, size_t *pos);

/* Printer. */
void print_value(Buf *b, Value v, int write);
char *value_to_cstr(Value v, int write);   /* malloc'd */

#endif
