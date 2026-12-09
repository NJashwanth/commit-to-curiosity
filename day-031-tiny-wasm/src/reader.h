/* Byte reader for the WebAssembly binary format: LEB128 integers with the
 * spec's length and range rules, raw floats, and UTF-8 checked names. */
#ifndef TW_READER_H
#define TW_READER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const uint8_t *start, *p, *end;
    bool failed;
    size_t err_offset;
    char err[160];
} Reader;

void rd_init(Reader *r, const uint8_t *data, size_t len);
/* Records the first error (later ones are ignored) and returns false. */
bool rd_fail(Reader *r, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
size_t rd_offset(const Reader *r);
bool rd_eof(const Reader *r);

bool rd_byte(Reader *r, uint8_t *out);
bool rd_bytes(Reader *r, size_t n, const uint8_t **out);
bool rd_u32(Reader *r, uint32_t *out);
bool rd_s32(Reader *r, int32_t *out);
bool rd_s33(Reader *r, int64_t *out);
bool rd_u64(Reader *r, uint64_t *out);
bool rd_s64(Reader *r, int64_t *out);
bool rd_f32(Reader *r, uint32_t *bits);
bool rd_f64(Reader *r, uint64_t *bits);
/* A length-prefixed UTF-8 name, returned as a malloc'd NUL-terminated string. */
bool rd_name(Reader *r, char **out);

bool utf8_valid(const uint8_t *s, size_t n);

#endif
