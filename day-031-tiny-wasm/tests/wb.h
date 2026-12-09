/* Test helpers: a byte buffer with LEB128 writers, a module builder that
 * emits sections in the right order, and a one-line assembler so test bodies
 * read like "local.get 0 local.get 1 i32.add". */
#ifndef TW_WB_H
#define TW_WB_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *d;
    size_t n, cap;
} Buf;

void buf_byte(Buf *b, uint8_t v);
void buf_bytes(Buf *b, const void *p, size_t n);
void buf_u32(Buf *b, uint32_t v);
void buf_s64(Buf *b, int64_t v);
void buf_name(Buf *b, const char *s);
void buf_free(Buf *b);

/* Assemble whitespace-separated instructions; returns false and prints the
 * bad token on error. No trailing "end" is added. */
bool asm_code(Buf *out, const char *src);

typedef struct WB WB;
WB *wb_new(void);
uint32_t wb_type(WB *w, const char *sig); /* "ii>i" */
uint32_t wb_import_func(WB *w, const char *mod, const char *name, const char *sig);
/* Adds a function; locals like "iIfF"; body is assembled and given an end. */
uint32_t wb_func(WB *w, const char *sig, const char *locals, const char *body);
uint32_t wb_func_raw(WB *w, const char *sig, const uint8_t *expr, size_t len);
void wb_export(WB *w, const char *name, uint8_t kind, uint32_t idx);
void wb_memory(WB *w, uint32_t min, int64_t max);
void wb_table(WB *w, uint32_t min, int64_t max);
uint32_t wb_global(WB *w, uint8_t type, bool mut, uint64_t init_bits);
void wb_data(WB *w, uint32_t offset, const void *data, size_t len);
void wb_data_passive(WB *w, const void *data, size_t len);
void wb_elem(WB *w, uint32_t offset, const uint32_t *funcs, size_t n);
void wb_start(WB *w, uint32_t func);
void wb_datacount(WB *w);
void wb_custom(WB *w, const char *name, const void *data, size_t len);
void wb_func_name(WB *w, uint32_t idx, const char *name);
uint8_t *wb_finish(WB *w, size_t *len); /* frees the builder */

#endif
