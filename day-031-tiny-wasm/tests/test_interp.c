#include <math.h>
#include <stdarg.h>
#include <stdlib.h>

#include "../src/runtime.h"
#include "test.h"
#include "wb.h"

static char err[256];

typedef struct {
    TrapKind trap;
    Val r[4];
} Result;

static Instance *inst_of(WB *w, const HostFunc *hosts, size_t nh, Dispatch d) {
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    err[0] = 0;
    Module *m = module_load(b, n, err, sizeof err);
    free(b);
    if (!m) return NULL;
    RunConfig cfg = {.dispatch = d, .max_frames = 2000};
    Instance *I = instance_new(m, hosts, nh, &cfg, err, sizeof err);
    if (!I) module_free(m);
    return I;
}

static void inst_free(Instance *I) {
    if (!I) return;
    Module *m = I->m;
    instance_free(I);
    module_free(m);
}

/* Runs one function under all three dispatch modes and insists they agree. */
static Result run(const char *sig, const char *locals, const char *body, int nargs, ...) {
    Val args[8];
    va_list ap;
    va_start(ap, nargs);
    for (int i = 0; i < nargs; i++) args[i] = va_arg(ap, Val);
    va_end(ap);
    Result out[3];
    for (int d = 0; d < 3; d++) {
        WB *w = wb_new();
        wb_memory(w, 1, 2);
        wb_func(w, sig, locals, body);
        wb_data(w, 0, "\x01\x02\x03\x04\x05\x06\x07\x08", 8);
        wb_data_passive(w, "passive!", 8);
        wb_datacount(w);
        Instance *I = inst_of(w, NULL, 0, (Dispatch)d);
        memset(&out[d], 0, sizeof out[d]);
        if (!I) { fprintf(stderr, "    build failed: %s\n    %s\n", err, body); out[d].trap = TRAP_COUNT; continue; }
        out[d].trap = instance_call(I, 0, args, out[d].r);
        inst_free(I);
    }
    if (memcmp(&out[0], &out[1], sizeof out[0]) || memcmp(&out[0], &out[2], sizeof out[0]))
        fprintf(stderr, "    dispatch modes disagree on: %s\n", body);
    return out[0];
}

static Val F32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static Val F64(double d) { Val v; memcpy(&v, &d, 8); return v; }
static float AS_F32(Val v) { uint32_t u = (uint32_t)v; float f; memcpy(&f, &u, 4); return f; }
static double AS_F64(Val v) { double d; memcpy(&d, &v, 8); return d; }

#define I32R(r) ((uint32_t)(r).r[0])

TEST(interp_i32_arith) {
    Result r;
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.add", 2, (Val)0xFFFFFFFF, (Val)2);
    CHECK(r.trap == 0 && I32R(r) == 1);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.sub", 2, (Val)0, (Val)1);
    CHECK_EQ(I32R(r), 0xFFFFFFFF);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.mul", 2, (Val)0x10000, (Val)0x10001);
    CHECK_EQ(I32R(r), 0x10000);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.div_s", 2, (Val)(uint32_t)-7, (Val)2);
    CHECK_EQ(I32R(r), (uint32_t)-3);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.div_u", 2, (Val)(uint32_t)-7, (Val)2);
    CHECK_EQ(I32R(r), 0x7FFFFFFC);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rem_s", 2, (Val)(uint32_t)-7, (Val)2);
    CHECK_EQ(I32R(r), (uint32_t)-1);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rem_u", 2, (Val)(uint32_t)-7, (Val)2);
    CHECK_EQ(I32R(r), 1);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.div_s", 2, (Val)1, (Val)0);
    CHECK_EQ(r.trap, TRAP_DIV_ZERO);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.div_u", 2, (Val)1, (Val)0);
    CHECK_EQ(r.trap, TRAP_DIV_ZERO);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rem_s", 2, (Val)1, (Val)0);
    CHECK_EQ(r.trap, TRAP_DIV_ZERO);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rem_u", 2, (Val)1, (Val)0);
    CHECK_EQ(r.trap, TRAP_DIV_ZERO);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.div_s", 2, (Val)0x80000000, (Val)0xFFFFFFFF);
    CHECK_EQ(r.trap, TRAP_INT_OVERFLOW);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rem_s", 2, (Val)0x80000000, (Val)0xFFFFFFFF);
    CHECK(r.trap == 0 && I32R(r) == 0);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.shl", 2, (Val)1, (Val)33);
    CHECK_EQ(I32R(r), 2);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.shr_s", 2, (Val)0x80000000, (Val)31);
    CHECK_EQ(I32R(r), 0xFFFFFFFF);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.shr_u", 2, (Val)0x80000000, (Val)63);
    CHECK_EQ(I32R(r), 1);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rotl", 2, (Val)0x80000001, (Val)1);
    CHECK_EQ(I32R(r), 3);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rotr", 2, (Val)3, (Val)1);
    CHECK_EQ(I32R(r), 0x80000001);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.rotl", 2, (Val)0x12345678, (Val)0);
    CHECK_EQ(I32R(r), 0x12345678);
    r = run("i>i", NULL, "local.get 0 i32.clz", 1, (Val)0);
    CHECK_EQ(I32R(r), 32);
    r = run("i>i", NULL, "local.get 0 i32.ctz", 1, (Val)0);
    CHECK_EQ(I32R(r), 32);
    r = run("i>i", NULL, "local.get 0 i32.clz local.get 0 i32.ctz i32.add local.get 0 i32.popcnt i32.add", 1, (Val)0x00F00000);
    CHECK_EQ(I32R(r), 8 + 20 + 4);
    r = run("ii>i", NULL, "local.get 0 local.get 1 i32.and local.get 0 local.get 1 i32.or i32.xor", 2, (Val)0xF0F0, (Val)0xFF00);
    CHECK_EQ(I32R(r), 0x0FF0);
    r = run("i>i", NULL, "local.get 0 i32.extend8_s", 1, (Val)0x80);
    CHECK_EQ(I32R(r), 0xFFFFFF80);
    r = run("i>i", NULL, "local.get 0 i32.extend16_s", 1, (Val)0x7FFF);
    CHECK_EQ(I32R(r), 0x7FFF);
}

TEST(interp_i32_compare) {
    static const char *ops[] = {"i32.eq", "i32.ne", "i32.lt_s", "i32.lt_u", "i32.gt_s", "i32.gt_u",
                                "i32.le_s", "i32.le_u", "i32.ge_s", "i32.ge_u"};
    /* -1 vs 1: signed less, unsigned greater */
    static const uint32_t want[] = {0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
    for (int i = 0; i < 10; i++) {
        char body[64];
        snprintf(body, sizeof body, "local.get 0 local.get 1 %s", ops[i]);
        Result r = run("ii>i", NULL, body, 2, (Val)0xFFFFFFFF, (Val)1);
        CHECK_EQ(I32R(r), want[i]);
    }
    Result r = run("i>i", NULL, "local.get 0 i32.eqz", 1, (Val)0);
    CHECK_EQ(I32R(r), 1);
}

TEST(interp_i64) {
    static const char *ops[] = {"i64.eq", "i64.ne", "i64.lt_s", "i64.lt_u", "i64.gt_s", "i64.gt_u",
                                "i64.le_s", "i64.le_u", "i64.ge_s", "i64.ge_u"};
    static const uint32_t want[] = {0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
    for (int i = 0; i < 10; i++) {
        char body[64];
        snprintf(body, sizeof body, "local.get 0 local.get 1 %s", ops[i]);
        Result r = run("II>i", NULL, body, 2, (Val)UINT64_MAX, (Val)1);
        CHECK_EQ(I32R(r), want[i]);
    }
    struct { const char *op; Val a, b, want; TrapKind trap; } cases[] = {
        {"i64.add", UINT64_MAX, 2, 1, 0},
        {"i64.sub", 0, 1, UINT64_MAX, 0},
        {"i64.mul", 1ull << 32, 1ull << 32, 0, 0},
        {"i64.div_s", (Val)-9, 2, (Val)-4, 0},
        {"i64.div_u", (Val)-9, 2, 0x7FFFFFFFFFFFFFFBull, 0},
        {"i64.rem_s", (Val)-9, 2, (Val)-1, 0},
        {"i64.rem_u", 9, 4, 1, 0},
        {"i64.div_s", 1, 0, 0, TRAP_DIV_ZERO},
        {"i64.div_u", 1, 0, 0, TRAP_DIV_ZERO},
        {"i64.rem_s", 1, 0, 0, TRAP_DIV_ZERO},
        {"i64.rem_u", 1, 0, 0, TRAP_DIV_ZERO},
        {"i64.div_s", 1ull << 63, UINT64_MAX, 0, TRAP_INT_OVERFLOW},
        {"i64.rem_s", 1ull << 63, UINT64_MAX, 0, 0},
        {"i64.and", 0xFF00, 0x0FF0, 0x0F00, 0},
        {"i64.or", 0xFF00, 0x0FF0, 0xFFF0, 0},
        {"i64.xor", 0xFF00, 0x0FF0, 0xF0F0, 0},
        {"i64.shl", 1, 65, 2, 0},
        {"i64.shr_s", 1ull << 63, 63, UINT64_MAX, 0},
        {"i64.shr_u", 1ull << 63, 63, 1, 0},
        {"i64.rotl", (1ull << 63) | 1, 1, 3, 0},
        {"i64.rotr", 3, 1, (1ull << 63) | 1, 0},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char body[64];
        snprintf(body, sizeof body, "local.get 0 local.get 1 %s", cases[i].op);
        Result r = run("II>I", NULL, body, 2, cases[i].a, cases[i].b);
        CHECK_EQ(r.trap, cases[i].trap);
        if (!cases[i].trap) CHECK_EQ(r.r[0], cases[i].want);
    }
    Result r = run("I>I", NULL, "local.get 0 i64.clz local.get 0 i64.ctz i64.add local.get 0 i64.popcnt i64.add", 1, (Val)0x0000F00000000000ull);
    CHECK_EQ(r.r[0], 16 + 44 + 4);
    r = run("I>I", NULL, "local.get 0 i64.clz local.get 0 i64.ctz i64.add", 1, (Val)0);
    CHECK_EQ(r.r[0], 128);
    r = run("I>i", NULL, "local.get 0 i64.eqz", 1, (Val)0);
    CHECK_EQ(I32R(r), 1);
    r = run("I>i", NULL, "local.get 0 i32.wrap_i64", 1, (Val)0x123456789ull);
    CHECK_EQ(I32R(r), 0x23456789);
    r = run("i>I", NULL, "local.get 0 i64.extend_i32_s", 1, (Val)0x80000000);
    CHECK_EQ(r.r[0], 0xFFFFFFFF80000000ull);
    r = run("i>I", NULL, "local.get 0 i64.extend_i32_u", 1, (Val)0x80000000);
    CHECK_EQ(r.r[0], 0x80000000ull);
    r = run("I>I", NULL, "local.get 0 i64.extend8_s local.get 0 i64.extend16_s i64.add local.get 0 i64.extend32_s i64.add", 1, (Val)0x80008080ull);
    CHECK_EQ(r.r[0], (Val)(-128 + (int64_t)(int16_t)0x8080 + (int64_t)(int32_t)0x80008080));
}

TEST(interp_float_ops) {
    Result r;
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.add", 2, F32(1.5f), F32(2.25f));
    CHECK(AS_F32(r.r[0]) == 3.75f);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.div", 2, F64(1), F64(3));
    CHECK(AS_F64(r.r[0]) == 1.0 / 3.0);
    /* min/max: -0 is smaller than +0, NaN wins */
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.min", 2, F32(0.0f), F32(-0.0f));
    CHECK_EQ(r.r[0], 0x80000000u);
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.max", 2, F32(-0.0f), F32(0.0f));
    CHECK_EQ(r.r[0], 0);
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.max", 2, F32(1.0f), F32(NAN));
    CHECK(isnan(AS_F32(r.r[0])));
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.min", 2, F64(-0.0), F64(0.0));
    CHECK_EQ(r.r[0], 0x8000000000000000ull);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.max", 2, F64(0.0), F64(-0.0));
    CHECK_EQ(r.r[0], 0);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.min", 2, F64(NAN), F64(1));
    CHECK(isnan(AS_F64(r.r[0])));
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.max", 2, F64(2), F64(NAN));
    CHECK(isnan(AS_F64(r.r[0])));
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.min", 2, F32(2), F32(NAN));
    CHECK(isnan(AS_F32(r.r[0])));
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.min", 2, F32(2), F32(-3));
    CHECK(AS_F32(r.r[0]) == -3);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.max", 2, F64(2), F64(-3));
    CHECK(AS_F64(r.r[0]) == 2);
    /* nearest rounds half to even and keeps the sign of zero */
    r = run("f>f", NULL, "local.get 0 f32.nearest", 1, F32(2.5f));
    CHECK(AS_F32(r.r[0]) == 2.0f);
    r = run("F>F", NULL, "local.get 0 f64.nearest", 1, F64(-0.5));
    CHECK_EQ(r.r[0], 0x8000000000000000ull);
    r = run("F>F", NULL, "local.get 0 f64.ceil local.get 0 f64.floor f64.add local.get 0 f64.trunc f64.add local.get 0 f64.sqrt f64.add", 1, F64(2.25));
    CHECK(AS_F64(r.r[0]) == 3 + 2 + 2 + 1.5);
    r = run("f>f", NULL, "local.get 0 f32.ceil local.get 0 f32.floor f32.add local.get 0 f32.trunc f32.add local.get 0 f32.sqrt f32.add", 1, F32(-6.25f));
    CHECK(isnan(AS_F32(r.r[0])));
    /* abs, neg, copysign touch only the sign bit, even for NaN payloads */
    r = run("f>f", NULL, "local.get 0 f32.abs", 1, (Val)0xFFC00123u);
    CHECK_EQ(r.r[0], 0x7FC00123u);
    r = run("f>f", NULL, "local.get 0 f32.neg", 1, (Val)0x7FC00123u);
    CHECK_EQ(r.r[0], 0xFFC00123u);
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.copysign", 2, F32(3), F32(-0.0f));
    CHECK(AS_F32(r.r[0]) == -3.0f);
    r = run("F>F", NULL, "local.get 0 f64.abs f64.neg", 1, F64(5));
    CHECK(AS_F64(r.r[0]) == -5);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.copysign", 2, F64(-3), F64(1));
    CHECK(AS_F64(r.r[0]) == 3);
    r = run("ff>f", NULL, "local.get 0 local.get 1 f32.sub local.get 0 f32.mul local.get 1 f32.div", 2, F32(6), F32(2));
    CHECK(AS_F32(r.r[0]) == 12);
    r = run("FF>F", NULL, "local.get 0 local.get 1 f64.sub local.get 0 f64.mul local.get 1 f64.add", 2, F64(6), F64(2));
    CHECK(AS_F64(r.r[0]) == 26);
    static const char *cmps[] = {"eq", "ne", "lt", "gt", "le", "ge"};
    static const uint32_t want[] = {0, 1, 1, 0, 1, 0};
    for (int i = 0; i < 6; i++) {
        char body[64];
        snprintf(body, sizeof body, "local.get 0 local.get 1 f32.%s", cmps[i]);
        r = run("ff>i", NULL, body, 2, F32(1), F32(2));
        CHECK_EQ(I32R(r), want[i]);
        snprintf(body, sizeof body, "local.get 0 local.get 1 f64.%s", cmps[i]);
        r = run("FF>i", NULL, body, 2, F64(1), F64(2));
        CHECK_EQ(I32R(r), want[i]);
        /* every comparison with NaN is false except ne */
        r = run("FF>i", NULL, body, 2, F64(NAN), F64(NAN));
        CHECK_EQ(I32R(r), i == 1);
    }
}

TEST(interp_conversions) {
    struct { const char *sig, *op; Val in; TrapKind trap; Val want; } c[] = {
        {"f>i", "i32.trunc_f32_s", F32(-2147483648.0f), 0, 0x80000000u},
        {"f>i", "i32.trunc_f32_s", F32(2147483648.0f), TRAP_INT_OVERFLOW, 0},
        {"f>i", "i32.trunc_f32_s", F32(NAN), TRAP_INVALID_CONV, 0},
        {"f>i", "i32.trunc_f32_s", F32(-3.9f), 0, (uint32_t)-3},
        {"f>i", "i32.trunc_f32_u", F32(-0.9f), 0, 0},
        {"f>i", "i32.trunc_f32_u", F32(-1.0f), TRAP_INT_OVERFLOW, 0},
        {"f>i", "i32.trunc_f32_u", F32(4294967040.0f), 0, 4294967040u},
        {"F>i", "i32.trunc_f64_s", F64(-2147483648.9), 0, 0x80000000u},
        {"F>i", "i32.trunc_f64_s", F64(-2147483649.0), TRAP_INT_OVERFLOW, 0},
        {"F>i", "i32.trunc_f64_s", F64(2147483647.9), 0, 0x7FFFFFFF},
        {"F>i", "i32.trunc_f64_u", F64(4294967295.9), 0, 0xFFFFFFFF},
        {"F>i", "i32.trunc_f64_u", F64(4294967296.0), TRAP_INT_OVERFLOW, 0},
        {"f>I", "i64.trunc_f32_s", F32(-9223372036854775808.0f), 0, 1ull << 63},
        {"f>I", "i64.trunc_f32_s", F32(9223372036854775808.0f), TRAP_INT_OVERFLOW, 0},
        {"f>I", "i64.trunc_f32_u", F32(18446742974197923840.0f), 0, 18446742974197923840ull},
        {"f>I", "i64.trunc_f32_u", F32(INFINITY), TRAP_INT_OVERFLOW, 0},
        {"F>I", "i64.trunc_f64_s", F64(-9223372036854775808.0), 0, 1ull << 63},
        {"F>I", "i64.trunc_f64_s", F64(NAN), TRAP_INVALID_CONV, 0},
        {"F>I", "i64.trunc_f64_u", F64(18446744073709549568.0), 0, 18446744073709549568ull},
        {"F>I", "i64.trunc_f64_u", F64(18446744073709551616.0), TRAP_INT_OVERFLOW, 0},
        {"f>i", "i32.trunc_sat_f32_s", F32(NAN), 0, 0},
        {"f>i", "i32.trunc_sat_f32_s", F32(-1e10f), 0, 0x80000000u},
        {"f>i", "i32.trunc_sat_f32_s", F32(1e10f), 0, 0x7FFFFFFF},
        {"f>i", "i32.trunc_sat_f32_u", F32(-5.0f), 0, 0},
        {"f>i", "i32.trunc_sat_f32_u", F32(1e10f), 0, 0xFFFFFFFF},
        {"F>i", "i32.trunc_sat_f64_s", F64(-1e10), 0, 0x80000000u},
        {"F>i", "i32.trunc_sat_f64_u", F64(7.9), 0, 7},
        {"f>I", "i64.trunc_sat_f32_s", F32(1e30f), 0, INT64_MAX},
        {"f>I", "i64.trunc_sat_f32_u", F32(-1e30f), 0, 0},
        {"F>I", "i64.trunc_sat_f64_s", F64(-1e30), 0, 1ull << 63},
        {"F>I", "i64.trunc_sat_f64_u", F64(1e30), 0, UINT64_MAX},
        {"F>I", "i64.trunc_sat_f64_u", F64(NAN), 0, 0},
        {"i>f", "f32.convert_i32_s", (uint32_t)-5, 0, F32(-5)},
        {"i>f", "f32.convert_i32_u", 0xFFFFFFFFu, 0, F32(4294967296.0f)},
        {"I>f", "f32.convert_i64_s", (Val)-1, 0, F32(-1)},
        {"I>f", "f32.convert_i64_u", UINT64_MAX, 0, 0x5F800000u},
        {"I>f", "f32.convert_i64_u", 0x8000008000000001ull, 0, 0x5F000001u},
        {"F>f", "f32.demote_f64", F64(1e300), 0, F32(INFINITY)},
        {"i>F", "f64.convert_i32_s", (uint32_t)-5, 0, F64(-5)},
        {"i>F", "f64.convert_i32_u", 0xFFFFFFFFu, 0, F64(4294967295.0)},
        {"I>F", "f64.convert_i64_s", 1ull << 63, 0, F64(-9223372036854775808.0)},
        {"I>F", "f64.convert_i64_u", UINT64_MAX, 0, F64(18446744073709551616.0)},
        {"f>F", "f64.promote_f32", F32(0.1f), 0, F64((double)0.1f)},
        {"f>i", "i32.reinterpret_f32", F32(1.0f), 0, 0x3F800000u},
        {"i>f", "f32.reinterpret_i32", 0x3F800000u, 0, F32(1.0f)},
        {"F>I", "i64.reinterpret_f64", F64(1.0), 0, 0x3FF0000000000000ull},
        {"I>F", "f64.reinterpret_i64", 0x3FF0000000000000ull, 0, F64(1.0)},
    };
    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++) {
        char body[64];
        snprintf(body, sizeof body, "local.get 0 %s", c[i].op);
        Result r = run(c[i].sig, NULL, body, 1, c[i].in);
        if (r.trap != c[i].trap || (!c[i].trap && r.r[0] != c[i].want))
            fprintf(stderr, "    case %zu %s: trap %d result %#llx\n", i, c[i].op, r.trap, (unsigned long long)r.r[0]);
        CHECK_EQ(r.trap, c[i].trap);
        if (!c[i].trap) CHECK_EQ(r.r[0], c[i].want);
    }
}

TEST(interp_memory) {
    Result r;
    /* the data segment put 01..08 at address 0 */
    r = run(">I", NULL, "i32.const 0 i64.load", 0);
    CHECK_EQ(r.r[0], 0x0807060504030201ull);
    r = run(">i", NULL, "i32.const 0 i32.load offset=1", 0);
    CHECK_EQ(I32R(r), 0x05040302);
    r = run(">i", NULL, "i32.const 0 i32.const 0x80 i32.store8 i32.const 0 i32.load8_s", 0);
    CHECK_EQ(I32R(r), 0xFFFFFF80);
    r = run(">i", NULL, "i32.const 0 i32.const 0x8000 i32.store16 i32.const 0 i32.load16_s i32.const 0 i32.load16_u i32.add i32.const 0 i32.load8_u i32.add", 0);
    CHECK_EQ(I32R(r), (uint32_t)(-32768 + 32768 + 0));
    r = run(">I", NULL, "i32.const 8 i64.const -1 i64.store32 i32.const 8 i64.load32_s i32.const 8 i64.load32_u i64.add", 0);
    CHECK_EQ(r.r[0], 0xFFFFFFFEull);
    r = run(">I", NULL, "i32.const 8 i64.const 0x8080 i64.store16 i32.const 8 i64.const 0x81 i64.store8 "
                        "i32.const 8 i64.load8_s i32.const 8 i64.load8_u i64.add i32.const 8 i64.load16_s i64.add i32.const 8 i64.load16_u i64.add", 0);
    CHECK_EQ(r.r[0], (Val)(-127 + 129 + (int16_t)0x8081 + 0x8081));
    r = run(">F", NULL, "i32.const 16 f64.const 2.5 f64.store i32.const 24 f32.const 1.5 f32.store "
                        "i32.const 16 f64.load i32.const 24 f32.load f64.promote_f32 f64.add", 0);
    CHECK(AS_F64(r.r[0]) == 4.0);
    r = run(">I", NULL, "i32.const 32 i64.const 0x1122334455667788 i64.store i32.const 32 i64.load", 0);
    CHECK_EQ(r.r[0], 0x1122334455667788ull);
    /* the last four bytes of the page are fine, one byte further is not */
    r = run(">i", NULL, "i32.const 65532 i32.load", 0);
    CHECK_EQ(r.trap, 0);
    r = run(">i", NULL, "i32.const 65533 i32.load", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">", NULL, "i32.const 65535 i32.const 1 i32.store16", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    /* address + offset is computed in 64 bits, so it cannot wrap around */
    r = run(">i", NULL, "i32.const -1 i32.load8_u offset=1", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">i", NULL, "memory.size i32.const 1 memory.grow i32.add memory.size i32.add", 0);
    CHECK_EQ(I32R(r), 1 + 1 + 2);
    r = run(">i", NULL, "i32.const 2 memory.grow", 0); /* max is 2 pages */
    CHECK_EQ(I32R(r), 0xFFFFFFFF);
    r = run(">i", NULL, "i32.const 0 memory.grow", 0);
    CHECK_EQ(I32R(r), 1);
    r = run(">i", NULL, "i32.const 1 memory.grow drop i32.const 100000 i32.const 7 i32.store i32.const 100000 i32.load", 0);
    CHECK_EQ(I32R(r), 7);
}

TEST(interp_bulk_memory) {
    Result r;
    r = run(">I", NULL, "i32.const 100 i32.const 0xAB i32.const 3 memory.fill i32.const 100 i64.load", 0);
    CHECK_EQ(r.r[0], 0xABABABull);
    r = run(">I", NULL, "i32.const 2 i32.const 0 i32.const 6 memory.copy i32.const 0 i64.load", 0);
    CHECK_EQ(r.r[0], 0x0605040302010201ull);
    r = run(">I", NULL, "i32.const 200 i32.const 0 i32.const 8 memory.init 1 i32.const 200 i64.load", 0);
    uint64_t want;
    memcpy(&want, "passive!", 8);
    CHECK_EQ(r.r[0], want);
    r = run(">", NULL, "i32.const 0 i32.const 4 i32.const 5 memory.init 1", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">", NULL, "data.drop 1 i32.const 0 i32.const 0 i32.const 1 memory.init 1", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    /* active segments are dropped after instantiation: only a zero-length init works */
    r = run(">", NULL, "i32.const 0 i32.const 0 i32.const 0 memory.init 0", 0);
    CHECK_EQ(r.trap, 0);
    r = run(">", NULL, "i32.const 0 i32.const 0 i32.const 1 memory.init 0", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">", NULL, "i32.const 65530 i32.const 0 i32.const 7 memory.fill", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">", NULL, "i32.const 0 i32.const 65530 i32.const 7 memory.copy", 0);
    CHECK_EQ(r.trap, TRAP_OOB_MEMORY);
    r = run(">", NULL, "i32.const 65536 i32.const 0 i32.const 0 memory.copy", 0);
    CHECK_EQ(r.trap, 0);
}

TEST(interp_control) {
    Result r;
    /* factorial with a loop */
    r = run("I>I", "I", "i64.const 1 local.set 1 block loop local.get 0 i64.eqz br_if 1 "
                        "local.get 1 local.get 0 i64.mul local.set 1 local.get 0 i64.const 1 i64.sub local.set 0 br 0 end end local.get 1",
            1, (Val)20);
    CHECK_EQ(r.r[0], 2432902008176640000ull);
    /* br_table picks a block; out-of-range indices take the default */
    const char *sw = "block block block local.get 0 br_table 0 1 2 end i32.const 10 return end i32.const 20 return end i32.const 30";
    r = run("i>i", NULL, sw, 1, (Val)0);
    CHECK_EQ(I32R(r), 10);
    r = run("i>i", NULL, sw, 1, (Val)1);
    CHECK_EQ(I32R(r), 20);
    r = run("i>i", NULL, sw, 1, (Val)99);
    CHECK_EQ(I32R(r), 30);
    /* br_table carrying a value past an extra stack slot */
    r = run("i>i", NULL, "block i32 i32.const 1 i32.const 2 local.get 0 br_table 0 0 end", 1, (Val)5);
    CHECK_EQ(I32R(r), 2);
    /* br_if with an adjusted stack, taken and not taken */
    const char *bif = "block i32 i32.const 1 i32.const 2 local.get 0 br_if 0 i32.add end";
    r = run("i>i", NULL, bif, 1, (Val)1);
    CHECK_EQ(I32R(r), 2);
    r = run("i>i", NULL, bif, 1, (Val)0);
    CHECK_EQ(I32R(r), 3);
    r = run("i>i", NULL, "local.get 0 if i32 i32.const 7 else i32.const 8 end", 1, (Val)0);
    CHECK_EQ(I32R(r), 8);
    r = run("i>i", NULL, "i32.const 3 local.get 0 if nop end", 1, (Val)1);
    CHECK_EQ(I32R(r), 3);
    r = run("ii>i", NULL, "local.get 0 local.get 1 local.get 0 local.get 1 i32.lt_s select", 2, (Val)4, (Val)9);
    CHECK_EQ(I32R(r), 4);
    r = run("FF>F", NULL, "local.get 0 local.get 1 i32.const 0 select.t f64", 2, F64(1), F64(2));
    CHECK(AS_F64(r.r[0]) == 2);
    /* a multi-value block hands two values to the code after it */
    r = run("ii>ii", NULL, "local.get 0 local.get 1 block type 0 i32.add i32.const 1 end", 2, (Val)6, (Val)7);
    CHECK(r.trap == 0 && r.r[0] == 13 && r.r[1] == 1);
    r = run("ii>ii", NULL, "local.get 0 local.get 1 loop type 0 local.get 1 br_if 1 end", 2, (Val)6, (Val)7);
    CHECK(r.trap == 0 && r.r[0] == 6 && r.r[1] == 7);
    r = run(">", NULL, "unreachable", 0);
    CHECK_EQ(r.trap, TRAP_UNREACHABLE);
    r = run("i>i", NULL, "local.get 0 i32.const 2 i32.mul local.tee 0 drop local.get 0 nop", 1, (Val)21);
    CHECK_EQ(I32R(r), 42);
}

static Instance *calls_instance(Dispatch d) {
    WB *w = wb_new();
    uint32_t t2 = wb_type(w, "ii>ii");            /* type 0 */
    (void)t2;
    uint32_t fib = wb_func(w, "i>i", NULL,
        "local.get 0 i32.const 2 i32.lt_u if i32 local.get 0 else "
        "local.get 0 i32.const 1 i32.sub call 0 local.get 0 i32.const 2 i32.sub call 0 i32.add end");
    uint32_t swap = wb_func(w, "ii>ii", NULL, "local.get 1 local.get 0");
    uint32_t dbl = wb_func(w, "i>i", NULL, "local.get 0 i32.const 2 i32.mul");
    uint32_t ind = wb_func(w, "ii>i", NULL, "local.get 0 local.get 1 call_indirect 3");
    uint32_t forever = wb_func(w, ">", NULL, "call 4");
    uint32_t sw = wb_func(w, ">i", NULL, "i32.const 1 i32.const 2 call 1 i32.sub");
    uint32_t g = wb_global(w, VT_I32, true, 100);
    uint32_t bump = wb_func(w, ">i", NULL, "global.get 0 i32.const 1 i32.add global.set 0 global.get 0");
    (void)g;
    wb_table(w, 4, -1);
    wb_elem(w, 0, (uint32_t[]){dbl, swap, fib}, 3);
    wb_export(w, "fib", EXT_FUNC, fib);
    wb_export(w, "ind", EXT_FUNC, ind);
    wb_export(w, "forever", EXT_FUNC, forever);
    wb_export(w, "sw", EXT_FUNC, sw);
    wb_export(w, "bump", EXT_FUNC, bump);
    wb_func_name(w, forever, "forever");
    return inst_of(w, NULL, 0, d);
}

TEST(interp_calls) {
    for (int d = 0; d < 3; d++) {
        Instance *I = calls_instance((Dispatch)d);
        if (!I) fprintf(stderr, "    %s\n", err);
        CHECK(I);
        if (!I) return;
        Val a[2] = {20}, r[2];
        CHECK_EQ(instance_call(I, (uint32_t)module_find_export(I->m, "fib", EXT_FUNC), a, r), 0);
        CHECK_EQ(r[0], 6765);
        uint32_t ind = (uint32_t)module_find_export(I->m, "ind", EXT_FUNC);
        a[0] = 21; a[1] = 0;
        CHECK_EQ(instance_call(I, ind, a, r), 0);
        CHECK_EQ(r[0], 42);
        a[1] = 2; /* fib has type i>i too: allowed */
        CHECK_EQ(instance_call(I, ind, a, r), 0);
        CHECK_EQ(r[0], 10946);
        a[1] = 1;
        CHECK_EQ(instance_call(I, ind, a, r), TRAP_INDIRECT_MISMATCH);
        a[1] = 3;
        CHECK_EQ(instance_call(I, ind, a, r), TRAP_UNINIT_ELEMENT);
        a[1] = 4;
        CHECK_EQ(instance_call(I, ind, a, r), TRAP_UNDEFINED_ELEMENT);
        CHECK_EQ(instance_call(I, (uint32_t)module_find_export(I->m, "sw", EXT_FUNC), NULL, r), 0);
        CHECK_EQ((uint32_t)r[0], 1);
        uint32_t bump = (uint32_t)module_find_export(I->m, "bump", EXT_FUNC);
        instance_call(I, bump, NULL, r);
        instance_call(I, bump, NULL, r);
        CHECK_EQ(r[0], 102);
        CHECK_EQ(instance_call(I, (uint32_t)module_find_export(I->m, "forever", EXT_FUNC), NULL, r), TRAP_STACK_EXHAUSTED);
        CHECK_EQ(I->bt_depth, 2001);
        char bt[2048];
        format_backtrace(I, bt, sizeof bt);
        CHECK_CONTAINS(bt, "#0 forever");
        CHECK_CONTAINS(bt, "1969 more frames");
        inst_free(I);
    }
}

TEST(interp_value_stack_limit) {
    WB *w = wb_new();
    wb_func(w, ">", "iiiiiiiiiiiiiiiiiiii", "call 0");
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    Module *m = module_load(b, n, err, sizeof err);
    free(b);
    RunConfig cfg = {.stack_slots = 1000, .max_frames = 100000};
    Instance *I = instance_new(m, NULL, 0, &cfg, err, sizeof err);
    CHECK(I);
    CHECK_EQ(instance_call(I, 0, NULL, NULL), TRAP_STACK_EXHAUSTED);
    CHECK(I->bt_depth < 100);
    instance_free(I);
    module_free(m);
}

static TrapKind host_add(Instance *I, Val *s, void *ctx) {
    (void)I;
    *(int *)ctx += 1;
    s[0] = (uint32_t)((uint32_t)s[0] + (uint32_t)s[1]);
    return TRAP_NONE;
}
static TrapKind host_fail(Instance *I, Val *s, void *ctx) { (void)I; (void)s; (void)ctx; return TRAP_HOST; }
static TrapKind host_grow(Instance *I, Val *s, void *ctx) { (void)s; (void)ctx; memory_grow(I, 1); return TRAP_NONE; }

TEST(interp_host_functions) {
    int calls = 0;
    HostFunc hosts[] = {
        {"env", "add", "ii>i", host_add, &calls},
        {"env", "fail", ">", host_fail, NULL},
        {"env", "grow", ">", host_grow, NULL},
    };
    for (int d = 0; d < 3; d++) {
        WB *w = wb_new();
        uint32_t add = wb_import_func(w, "env", "add", "ii>i");
        uint32_t fl = wb_import_func(w, "env", "fail", ">");
        uint32_t gr = wb_import_func(w, "env", "grow", ">");
        wb_memory(w, 1, -1);
        uint32_t use = wb_func(w, ">i", NULL, "i32.const 40 i32.const 2 call 0");
        uint32_t boom = wb_func(w, ">", NULL, "call 1");
        uint32_t big = wb_func(w, ">i", NULL, "call 2 i32.const 100000 i32.const 5 i32.store i32.const 100000 i32.load");
        (void)add; (void)fl; (void)gr;
        Instance *I = inst_of(w, hosts, 3, (Dispatch)d);
        CHECK(I);
        Val r[1];
        CHECK_EQ(instance_call(I, use, NULL, r), 0);
        CHECK_EQ(r[0], 42);
        CHECK_EQ(instance_call(I, boom, NULL, r), TRAP_HOST);
        CHECK_EQ(I->nbt, 1);
        CHECK_EQ(instance_call(I, big, NULL, r), 0);
        CHECK_EQ(r[0], 5);
        /* calling an import directly */
        Val a[2] = {1, 2};
        CHECK_EQ(instance_call(I, 0, a, r), 0);
        CHECK_EQ(r[0], 3);
        CHECK_EQ(instance_call(I, 1, a, r), TRAP_HOST);
        inst_free(I);
    }
    CHECK_EQ(calls, 6);
}

TEST(instance_link_errors) {
    HostFunc hosts[] = {{"env", "add", "ii>i", host_add, NULL}};
    WB *w = wb_new();
    wb_import_func(w, "env", "missing", ">");
    CHECK(inst_of(w, hosts, 1, DISPATCH_GOTO) == NULL);
    CHECK_STR(err, "unknown import env.missing");
    w = wb_new();
    wb_import_func(w, "env", "add", "I>");
    CHECK(inst_of(w, hosts, 1, DISPATCH_GOTO) == NULL);
    CHECK_STR(err, "incompatible import type for env.add");
    /* a memory import (raw bytes: the builder only imports functions) */
    const uint8_t mem_import[] = {0, 'a', 's', 'm', 1, 0, 0, 0, 2, 8, 1, 1, 'e', 1, 'm', 2, 0, 1};
    Module *m = module_load(mem_import, sizeof mem_import, err, sizeof err);
    CHECK(m);
    CHECK(instance_new(m, NULL, 0, NULL, err, sizeof err) == NULL);
    CHECK_CONTAINS(err, "only functions can be imported (this is a memory)");
    module_free(m);
    HostFunc sigs[] = {{"e", "f", "", host_fail, NULL}};
    FuncType t = {0};
    CHECK(!sig_matches(sigs[0].sig, &t));
    uint8_t p[] = {VT_I64}, rr[] = {VT_F64};
    FuncType t2 = {1, 1, p, rr, 0};
    CHECK(sig_matches("I>F", &t2));
    CHECK(!sig_matches("i>F", &t2));
    CHECK(!sig_matches("I>f", &t2));
    CHECK_STR(trap_message(TRAP_EXIT), "exit");
    CHECK_STR(trap_message(TRAP_COUNT), "unknown trap");
}

TEST(instance_segments_and_start) {
    /* the start function runs during instantiation */
    WB *w = wb_new();
    wb_global(w, VT_I32, true, 1);
    uint32_t s = wb_func(w, ">", NULL, "i32.const 5 global.set 0");
    uint32_t get = wb_func(w, ">i", NULL, "global.get 0");
    wb_start(w, s);
    Instance *I = inst_of(w, NULL, 0, DISPATCH_GOTO);
    CHECK(I);
    Val r[1];
    instance_call(I, get, NULL, r);
    CHECK_EQ(r[0], 5);
    inst_free(I);

    w = wb_new();
    wb_start(w, wb_func(w, ">", NULL, "unreachable"));
    CHECK(inst_of(w, NULL, 0, DISPATCH_GOTO) == NULL);
    CHECK_STR(err, "start function trapped: unreachable");

    w = wb_new();
    wb_memory(w, 1, -1);
    wb_data(w, 65535, "ab", 2);
    CHECK(inst_of(w, NULL, 0, DISPATCH_GOTO) == NULL);
    CHECK_STR(err, "data segment 0: out of bounds memory access");

    w = wb_new();
    wb_table(w, 1, -1);
    uint32_t f = wb_func(w, ">", NULL, "");
    wb_elem(w, 1, (uint32_t[]){f}, 1);
    CHECK(inst_of(w, NULL, 0, DISPATCH_GOTO) == NULL);
    CHECK_STR(err, "element segment 0: out of bounds table access");

    /* a declared memory of zero pages works and traps on any access */
    w = wb_new();
    wb_memory(w, 0, -1);
    uint32_t ld = wb_func(w, ">i", NULL, "i32.const 0 i32.load");
    I = inst_of(w, NULL, 0, DISPATCH_GOTO);
    CHECK(I);
    CHECK_EQ(instance_call(I, ld, NULL, r), TRAP_OOB_MEMORY);
    inst_free(I);
}

TEST(interp_trace_counts_and_prints) {
    WB *w = wb_new();
    uint32_t f = wb_func(w, "i>i", NULL, "local.get 0 i32.const 1 i32.add i32.const 1 i32.const 2 i32.const 3 i32.const 4 drop drop drop drop");
    size_t n;
    uint8_t *b = wb_finish(w, &n);
    Module *m = module_load(b, n, err, sizeof err);
    free(b);
    char *out = NULL;
    size_t outlen = 0;
    FILE *fp = open_memstream(&out, &outlen);
    RunConfig cfg = {.dispatch = DISPATCH_TRACE, .trace = fp};
    Instance *I = instance_new(m, NULL, 0, &cfg, err, sizeof err);
    Val a[1] = {41}, r[1];
    CHECK_EQ(instance_call(I, f, a, r), 0);
    fclose(fp);
    CHECK_EQ(r[0], 42);
    CHECK_EQ(I->steps, 12);
    CHECK_EQ(I->fn_steps[f], 12);
    CHECK_EQ(I->fn_calls[f], 1);
    CHECK_CONTAINS(out, "i32.add");
    CHECK_CONTAINS(out, "[0x29 0x1]");
    CHECK_CONTAINS(out, "(top 4)");
    free(out);
    instance_free(I);
    module_free(m);
}
