#include "../src/reader.h"
#include "test.h"

#include <stdlib.h>

static bool u32_of(const uint8_t *b, size_t n, uint32_t *v, Reader *r) {
    rd_init(r, b, n);
    return rd_u32(r, v);
}

TEST(leb_u32_basic) {
    Reader r;
    uint32_t v;
    CHECK(u32_of((const uint8_t[]){0x00}, 1, &v, &r) && v == 0);
    CHECK(u32_of((const uint8_t[]){0x7F}, 1, &v, &r) && v == 127);
    CHECK(u32_of((const uint8_t[]){0xE5, 0x8E, 0x26}, 3, &v, &r) && v == 624485);
    CHECK(u32_of((const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x0F}, 5, &v, &r) && v == 0xFFFFFFFFu);
    /* Padded encodings are fine as long as they fit in 5 bytes. */
    CHECK(u32_of((const uint8_t[]){0x80, 0x80, 0x80, 0x80, 0x00}, 5, &v, &r) && v == 0);
    CHECK_EQ(rd_offset(&r), 5);
}

TEST(leb_u32_errors) {
    Reader r;
    uint32_t v;
    CHECK(!u32_of((const uint8_t[]){0x80, 0x80, 0x80, 0x80, 0x80, 0x00}, 6, &v, &r));
    CHECK_STR(r.err, "integer representation too long");
    CHECK(!u32_of((const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x1F}, 5, &v, &r));
    CHECK_STR(r.err, "integer too large");
    CHECK(!u32_of((const uint8_t[]){0x80, 0x80}, 2, &v, &r));
    CHECK_STR(r.err, "unexpected end");
    /* Only the first error is kept. */
    CHECK(!rd_fail(&r, "second"));
    CHECK_STR(r.err, "unexpected end");
}

TEST(leb_s32) {
    Reader r;
    int32_t v;
    rd_init(&r, (const uint8_t[]){0x7F}, 1);
    CHECK(rd_s32(&r, &v) && v == -1);
    rd_init(&r, (const uint8_t[]){0xC0, 0xBB, 0x78}, 3);
    CHECK(rd_s32(&r, &v) && v == -123456);
    rd_init(&r, (const uint8_t[]){0x80, 0x80, 0x80, 0x80, 0x78}, 5);
    CHECK(rd_s32(&r, &v) && v == INT32_MIN);
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x07}, 5);
    CHECK(rd_s32(&r, &v) && v == INT32_MAX);
    /* Padded -1 with sign-extension bits set is fine. */
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x7F}, 5);
    CHECK(rd_s32(&r, &v) && v == -1);
    /* Unused bits that are not the sign extension are rejected. */
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x4F}, 5);
    CHECK(!rd_s32(&r, &v));
    CHECK_STR(r.err, "integer too large");
    rd_init(&r, (const uint8_t[]){0x80, 0x80, 0x80, 0x80, 0x70}, 5);
    CHECK(!rd_s32(&r, &v));
    CHECK_STR(r.err, "integer too large");
}

TEST(leb_s33_and_64) {
    Reader r;
    int64_t v;
    uint64_t u;
    rd_init(&r, (const uint8_t[]){0x40}, 1);
    CHECK(rd_s33(&r, &v) && v == -64);
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0x0F}, 5);
    CHECK(rd_s33(&r, &v) && v == 0xFFFFFFFFLL);
    rd_init(&r, (const uint8_t[]){0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7F}, 10);
    CHECK(rd_s64(&r, &v) && v == INT64_MIN);
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00}, 10);
    CHECK(rd_s64(&r, &v) && v == INT64_MAX);
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01}, 10);
    CHECK(rd_u64(&r, &u) && u == UINT64_MAX);
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02}, 10);
    CHECK(!rd_u64(&r, &u));
    CHECK_STR(r.err, "integer too large");
    rd_init(&r, (const uint8_t[]){0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01}, 10);
    CHECK(!rd_s64(&r, &v));
    CHECK_STR(r.err, "integer too large");
}

TEST(floats_and_bytes) {
    Reader r;
    uint32_t f;
    uint64_t d;
    const uint8_t *p;
    uint8_t b;
    rd_init(&r, (const uint8_t[]){0x00, 0x00, 0x80, 0x3F, 0, 0, 0, 0, 0, 0, 0xF0, 0x3F, 0xAB}, 13);
    CHECK(rd_f32(&r, &f) && f == 0x3F800000u);
    CHECK(rd_f64(&r, &d) && d == 0x3FF0000000000000ull);
    CHECK(rd_byte(&r, &b) && b == 0xAB);
    CHECK(rd_eof(&r));
    CHECK(!rd_byte(&r, &b));
    rd_init(&r, (const uint8_t[]){1, 2}, 2);
    CHECK(!rd_bytes(&r, 3, &p));
    CHECK(!rd_f32(&r, &f));
    rd_init(&r, (const uint8_t[]){1, 2}, 2);
    CHECK(!rd_f64(&r, &d));
}

TEST(utf8_names) {
    Reader r;
    char *s = NULL;
    rd_init(&r, (const uint8_t[]){5, 'h', 0xC3, 0xA9, 'l', 'o'}, 6);
    CHECK(rd_name(&r, &s));
    CHECK_STR(s, "h\xC3\xA9lo");
    free(s);
    CHECK(utf8_valid((const uint8_t *)"\xE2\x82\xAC\xF0\x9F\x98\x80", 7));
    CHECK(!utf8_valid((const uint8_t *)"\xC0\x80", 2));          /* overlong */
    CHECK(!utf8_valid((const uint8_t *)"\xE0\x80\x80", 3));      /* overlong */
    CHECK(!utf8_valid((const uint8_t *)"\xED\xA0\x80", 3));      /* surrogate */
    CHECK(!utf8_valid((const uint8_t *)"\xF4\x90\x80\x80", 4));  /* > U+10FFFF */
    CHECK(!utf8_valid((const uint8_t *)"\xF0\x80\x80\x80", 4));  /* overlong */
    CHECK(!utf8_valid((const uint8_t *)"\x80", 1));              /* lone continuation */
    CHECK(!utf8_valid((const uint8_t *)"\xE2\x82", 2));          /* truncated */
    CHECK(!utf8_valid((const uint8_t *)"\xE2\x28\xA1", 3));      /* bad continuation */
    rd_init(&r, (const uint8_t[]){2, 0xC0, 0x80}, 3);
    CHECK(!rd_name(&r, &s));
    CHECK_STR(r.err, "malformed UTF-8 encoding");
    rd_init(&r, (const uint8_t[]){9, 'a'}, 2);
    CHECK(!rd_name(&r, &s));
    CHECK_STR(r.err, "unexpected end");
}
