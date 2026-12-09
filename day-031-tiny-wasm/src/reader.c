#include "reader.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void rd_init(Reader *r, const uint8_t *data, size_t len) {
    memset(r, 0, sizeof *r);
    r->start = r->p = data;
    r->end = data + len;
}

bool rd_fail(Reader *r, const char *fmt, ...) {
    if (r->failed) return false;
    r->failed = true;
    r->err_offset = (size_t)(r->p - r->start);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(r->err, sizeof r->err, fmt, ap);
    va_end(ap);
    return false;
}

size_t rd_offset(const Reader *r) { return (size_t)(r->p - r->start); }
bool rd_eof(const Reader *r) { return r->p >= r->end; }

bool rd_byte(Reader *r, uint8_t *out) {
    if (r->p >= r->end) return rd_fail(r, "unexpected end");
    *out = *r->p++;
    return true;
}

bool rd_bytes(Reader *r, size_t n, const uint8_t **out) {
    if ((size_t)(r->end - r->p) < n) return rd_fail(r, "unexpected end");
    *out = r->p;
    r->p += n;
    return true;
}

/* LEB128 with the spec's rules: at most ceil(bits/7) bytes, and the unused
 * high bits of the last byte must be zero (unsigned) or copies of the sign
 * bit (signed). Signed results come back sign-extended to 64 bits. */
static bool rd_leb(Reader *r, unsigned bits, bool sign, uint64_t *out) {
    uint64_t result = 0;
    unsigned shift = 0;
    const unsigned maxbytes = (bits + 6) / 7;
    for (unsigned i = 0;; i++) {
        uint8_t b;
        if (r->p >= r->end) return rd_fail(r, "unexpected end");
        b = *r->p++;
        if (i == maxbytes - 1) {
            if (b & 0x80) return rd_fail(r, "integer representation too long");
            unsigned used = bits - shift; /* meaningful bits in this byte, 1..7 */
            if (sign) {
                uint8_t mask = (uint8_t)((0x7Fu << (used - 1)) & 0x7Fu);
                uint8_t hi = b & mask;
                if (hi != 0 && hi != mask) return rd_fail(r, "integer too large");
            } else if (used < 7 && ((b & 0x7Fu) >> used) != 0) {
                return rd_fail(r, "integer too large");
            }
        }
        result |= (uint64_t)(b & 0x7F) << shift;
        shift += 7;
        if (!(b & 0x80)) {
            if (sign && shift < 64 && (b & 0x40)) result |= ~0ULL << shift;
            break;
        }
    }
    *out = result;
    return true;
}

bool rd_u32(Reader *r, uint32_t *out) {
    uint64_t v;
    if (!rd_leb(r, 32, false, &v)) return false;
    *out = (uint32_t)v;
    return true;
}

bool rd_s32(Reader *r, int32_t *out) {
    uint64_t v;
    if (!rd_leb(r, 32, true, &v)) return false;
    *out = (int32_t)(uint32_t)v;
    return true;
}

bool rd_s33(Reader *r, int64_t *out) {
    uint64_t v;
    if (!rd_leb(r, 33, true, &v)) return false;
    *out = (int64_t)v;
    return true;
}

bool rd_u64(Reader *r, uint64_t *out) { return rd_leb(r, 64, false, out); }

bool rd_s64(Reader *r, int64_t *out) {
    uint64_t v;
    if (!rd_leb(r, 64, true, &v)) return false;
    *out = (int64_t)v;
    return true;
}

bool rd_f32(Reader *r, uint32_t *bits) {
    const uint8_t *b = NULL;
    if (!rd_bytes(r, 4, &b)) return false;
    *bits = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return true;
}

bool rd_f64(Reader *r, uint64_t *bits) {
    const uint8_t *b = NULL;
    if (!rd_bytes(r, 8, &b)) return false;
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = v << 8 | b[i];
    *bits = v;
    return true;
}

bool utf8_valid(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) { i++; continue; }
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; }
        else return false; /* stray continuation byte, overlong lead, or > U+10FFFF */
        if (n - i < len) return false;
        for (size_t k = 1; k < len; k++) {
            if ((s[i + k] & 0xC0) != 0x80) return false;
            cp = cp << 6 | (s[i + k] & 0x3F);
        }
        if (len == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) return false;
        if (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) return false;
        i += len;
    }
    return true;
}

bool rd_name(Reader *r, char **out) {
    uint32_t len;
    const uint8_t *b = NULL;
    if (!rd_u32(r, &len)) return false;
    if (!rd_bytes(r, len, &b)) return false;
    if (!utf8_valid(b, len)) return rd_fail(r, "malformed UTF-8 encoding");
    char *s = malloc((size_t)len + 1);
    if (!s) return rd_fail(r, "out of memory");
    memcpy(s, b, len);
    s[len] = 0;
    *out = s;
    return true;
}
