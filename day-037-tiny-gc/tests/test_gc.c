/* Collector tests, run against every collector in ALL_KINDS. */
#include <stdlib.h>
#include <string.h>

#include "test.h"
#include "util.h"

static int list_ok(Value lst, long n) {
    for (long i = 0; i < n; i++, lst = CDR(lst))
        if (!is_type(lst, T_PAIR) || CAR(lst) != MAKE_FIX(i)) return 0;
    return lst == V_NIL;
}

TEST(gc_alloc_sets_header_and_fills) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 1 << 20);
        Value v = gc_alloc(T_VECTOR, 5);
        CHECK_EQ(TYPE_OF(v), T_VECTOR);
        CHECK_EQ(SIZE_OF(v), 5);
        for (int i = 0; i < 5; i++) CHECK_EQ(FIELD(v, i), V_UNSPEC);
        Value s = gc_alloc(T_STRING, 3);
        for (int i = 0; i < 3; i++) CHECK_EQ(FIELD(s, i), 0);
        Value z = gc_alloc(T_KONT, 0);
        CHECK_EQ(SIZE_OF(z), 1);
        CHECK_EQ(gc_stats.objects_allocated, 3);
        CHECK_EQ(gc_stats.bytes_allocated, 8 * (6 + 4 + 2));
        tg_teardown();
    }
}

TEST(gc_rooted_list_survives_collections) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 4 << 20);
        Value lst = tg_range_list(10000);
        gc_root(&lst);
        for (int round = 0; round < 3; round++) {
            gc_collect(round & 1);
            CHECK(list_ok(lst, 10000));
        }
        char msg[256];
        Census c;
        CHECK_EQ(gc_verify(msg, sizeof msg, &c), 0);
        CHECK_EQ(c.objects[T_PAIR], 10000);
        CHECK_EQ(c.total_bytes, 10000 * 24);
        tg_teardown();
    }
}

TEST(gc_garbage_is_reclaimed_exactly) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 2 << 20);
        Value keep = tg_range_list(1000);
        gc_root(&keep);
        for (int i = 0; i < 200000; i++) cons(MAKE_FIX(i), V_NIL);   /* 4.8 MB of garbage */
        gc_collect(1);
        Census c;
        gc_census(&c);
        CHECK_EQ(c.total_bytes, 1000 * 24);
        CHECK_EQ(gc_heap_used(), 1000 * 24);
        CHECK(gc_stats.collections >= 2);
        CHECK(list_ok(keep, 1000));
        tg_teardown();
    }
}

TEST(gc_shadow_stack_roots_locals) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 1 << 20);
        Value a = cons(MAKE_FIX(1), V_NIL);
        Value b = make_string("hello", 5);
        GC_PUSH(&a);
        GC_PUSH(&b);
        for (int i = 0; i < 100000; i++) cons(V_NIL, V_NIL);
        CHECK_EQ(CAR(a), MAKE_FIX(1));
        CHECK_STR(str_chars(b), "hello");
        GC_POP(2);
        tg_teardown();
    }
}

TEST(gc_sharing_and_cycles_are_preserved) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 1 << 20);
        Value shared = cons(MAKE_FIX(7), V_NIL);
        GC_PUSH(&shared);
        Value v = make_vector(3, shared);
        GC_PUSH(&v);
        Value cyc = cons(MAKE_FIX(1), V_NIL);
        gc_write(cyc, 1, cyc);              /* a one-pair cycle */
        gc_write(v, 3, cyc);
        GC_POP(2);
        gc_root(&v);
        for (int round = 0; round < 4; round++) {
            for (int i = 0; i < 50000; i++) cons(V_NIL, V_NIL);
            gc_collect(round & 1);
        }
        CHECK(VREF(v, 0) == VREF(v, 1));    /* still one object, not two copies */
        CHECK_EQ(CAR(VREF(v, 0)), MAKE_FIX(7));
        Value c = VREF(v, 2);
        CHECK(CDR(c) == c);
        tg_teardown();
    }
}

TEST(gc_deep_structure_needs_no_c_recursion) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 128 << 20);
        /* A million-deep chain through the car side, then through vectors. */
        Value lst = V_NIL;
        gc_root(&lst);
        for (int i = 0; i < 1000000; i++) lst = cons(lst, MAKE_FIX(i));
        gc_collect(1);
        long depth = 0;
        for (Value p = lst; p != V_NIL; p = CAR(p)) depth++;
        CHECK_EQ(depth, 1000000);
        tg_teardown();
    }
}

TEST(gc_large_objects_and_strings) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 8 << 20);
        Value big = make_vector(100000, MAKE_FIX(3));
        gc_root(&big);
        Value s = V_NIL;
        gc_root(&s);
        for (int i = 0; i < 2000; i++) {
            char tmp[64];
            int n = snprintf(tmp, sizeof tmp, "string number %d", i);
            s = make_string(tmp, (size_t)n);
            gc_write(big, 1 + (size_t)i * 50, s);
        }
        gc_collect(1);
        CHECK_EQ(vec_len(big), 100000);
        CHECK_EQ(VREF(big, 1), MAKE_FIX(3));
        CHECK_STR(str_chars(VREF(big, 50 * 1999)), "string number 1999");
        CHECK_STR(str_chars(s), "string number 1999");
        tg_teardown();
    }
}

TEST(gc_stress_mode_with_verifier) {
    for (int k = 0; k < NKINDS; k++) {
        GcConfig cfg = {.kind = ALL_KINDS[k], .heap_bytes = 1 << 20, .stress = 1,
                        .verify = 1, .poison = 1};
        tg_setup_cfg(&cfg);
        Value lst = tg_range_list(300);
        gc_root(&lst);
        Value v = make_vector(10, V_NIL);
        gc_root(&v);
        for (int i = 0; i < 10; i++) {
            Value p = cons(MAKE_FIX(i), lst);
            gc_write(v, (size_t)i + 1, p);
        }
        CHECK(list_ok(lst, 300));
        CHECK(list_ok(CDR(VREF(v, 9)), 300));
        CHECK(gc_stats.collections >= 300);
        CHECK(gc_stats.verify_runs >= 300);
        tg_teardown();
    }
}

static jmp_buf oom_jb;
static char oom_msg[200];
static void oom_jump(const char *msg) {
    snprintf(oom_msg, sizeof oom_msg, "%s", msg);
    longjmp(oom_jb, 1);
}

TEST(gc_out_of_memory_calls_handler) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 256 << 10);
        Value lst = V_NIL;
        gc_root(&lst);
        gc_oom_handler = oom_jump;
        volatile int hit = 0;
        if (setjmp(oom_jb) == 0) {
            for (int i = 0; i < 1000000; i++) lst = cons(MAKE_FIX(i), lst);
        } else {
            hit = 1;
        }
        gc_oom_handler = NULL;
        CHECK(hit);
        CHECK_CONTAINS(oom_msg, "heap exhausted");
        CHECK(gc_heap_used() <= gc_cfg.heap_bytes);
        tg_teardown();
    }
}

TEST(gc_verifier_finds_corruption) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 1 << 20);
        Value v = make_vector(4, V_NIL);
        gc_root(&v);
        char msg[256];
        CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
        Value bogus = (Value)((uint64_t *)v + 1);      /* points inside an object */
        VREF(v, 0) = bogus;
        CHECK(gc_verify(msg, sizeof msg, NULL) > 0);
        CHECK_CONTAINS(msg, "not the start of an object");
        static uint64_t outside[4];
        VREF(v, 0) = (Value)outside;
        CHECK(gc_verify(msg, sizeof msg, NULL) > 0);
        CHECK_CONTAINS(msg, "outside every space");
        VREF(v, 0) = V_NIL;
        tg_teardown();
    }
}

TEST(gc_stats_and_percentiles) {
    tg_setup(ALL_KINDS[0], 1 << 20);
    for (int i = 0; i < 5; i++) gc_collect(1);
    CHECK_EQ(gc_stats.npauses, 5);
    CHECK(gc_pause_percentile(50) <= gc_stats.max_pause);
    CHECK(gc_pause_percentile(99) <= gc_stats.max_pause);
    char *out = NULL;
    size_t len = 0;
    FILE *f = open_memstream(&out, &len);
    gc_print_stats(f);
    fclose(f);
    CHECK_CONTAINS(out, "collections    5");
    free(out);
    GcKind k;
    CHECK(gc_kind_parse("ms", &k) && k == GC_MARKSWEEP);
    CHECK(gc_kind_parse("gen", &k) && k == GC_GEN);
    CHECK(!gc_kind_parse("nope", &k));
    CHECK_STR(gc_kind_name(GC_COPY), "copy");
    CHECK_STR(gc_bug_name(BUG_NO_BARRIER), "no-barrier");
    CHECK_STR(type_name(T_CLOSURE), "closure");
    tg_teardown();
}

/* ---- mark-sweep specifics ---- */

TEST(marksweep_reuses_holes) {
    tg_setup(GC_MARKSWEEP, 1 << 20);
    Value v = make_vector(2000, V_NIL);
    gc_root(&v);
    for (int i = 0; i < 2000; i++) {
        Value p = make_vector((size_t)(i % 40), MAKE_FIX(i));   /* mixed sizes */
        gc_write(v, (size_t)i + 1, p);
    }
    for (int i = 0; i < 2000; i += 2) gc_write(v, (size_t)i + 1, V_NIL);
    gc_collect(1);
    size_t before = gc_heap_used();
    uint64_t cols = gc_stats.collections;
    /* The same sizes fit back into the holes without growing the heap. */
    for (int i = 0; i < 2000; i += 2) {
        Value p = make_vector((size_t)(i % 40), MAKE_FIX(-i));
        gc_write(v, (size_t)i + 1, p);
    }
    CHECK_EQ(gc_stats.collections, cols);
    CHECK(gc_heap_used() > before);
    for (int i = 0; i < 2000; i++) {
        Value p = VREF(v, i);
        CHECK_EQ(vec_len(p), (size_t)(i % 40));
        if (i % 40) CHECK_EQ(VREF(p, 0), MAKE_FIX(i % 2 ? i : -i));
    }
    char msg[256];
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    tg_teardown();
}

TEST(marksweep_bug_keep_marks_is_caught) {
    GcConfig cfg = {.kind = GC_MARKSWEEP, .heap_bytes = 1 << 20, .bug = BUG_KEEP_MARKS};
    tg_setup_cfg(&cfg);
    Value lst = tg_range_list(10);
    gc_root(&lst);
    gc_collect(1);
    char msg[256];
    CHECK(gc_verify(msg, sizeof msg, NULL) > 0);
    CHECK_CONTAINS(msg, "mark bit");
    tg_teardown();
}

/* ---- copying specifics ---- */

TEST(copy_compacts_survivors_in_breadth_first_order) {
    tg_setup(GC_COPY, 1 << 20);
    Value v = make_vector(3, V_NIL);
    gc_root(&v);
    for (int i = 0; i < 3; i++) {
        Value p = cons(MAKE_FIX(i), V_NIL);
        gc_write(v, (size_t)i + 1, p);
        for (int j = 0; j < 100; j++) cons(V_NIL, V_NIL);   /* garbage between them */
    }
    gc_collect(1);
    /* The vector first, then its three pairs right behind it, no gaps. */
    uint64_t *base = (uint64_t *)v;
    CHECK_EQ((uint64_t *)VREF(v, 0), base + 5);
    CHECK_EQ((uint64_t *)VREF(v, 1), base + 8);
    CHECK_EQ((uint64_t *)VREF(v, 2), base + 11);
    CHECK_EQ(gc_heap_used(), (5 + 9) * 8);
    CHECK_EQ(gc_stats.bytes_copied, (5 + 9) * 8);
    CHECK_EQ(gc_capacity(), (1 << 20) / 2);
    tg_teardown();
}

TEST(copy_bug_no_forward_breaks_sharing) {
    GcConfig cfg = {.kind = GC_COPY, .heap_bytes = 1 << 20, .bug = BUG_NO_FORWARD};
    tg_setup_cfg(&cfg);
    Value shared = cons(MAKE_FIX(1), V_NIL);
    GC_PUSH(&shared);
    Value v = make_vector(2, shared);
    GC_POP(1);
    gc_root(&v);
    gc_collect(1);
    CHECK(VREF(v, 0) != VREF(v, 1));       /* two copies of one pair */
    Census c;
    gc_census(&c);
    CHECK_EQ(c.objects[T_PAIR], 2);
    tg_teardown();
}

TEST(copy_bug_no_forward_never_finishes_a_cycle) {
    GcConfig cfg = {.kind = GC_COPY, .heap_bytes = 256 << 10, .bug = BUG_NO_FORWARD};
    tg_setup_cfg(&cfg);
    Value c = cons(MAKE_FIX(1), V_NIL);
    gc_write(c, 1, c);
    gc_root(&c);
    gc_oom_handler = oom_jump;
    volatile int hit = 0;
    if (setjmp(oom_jb) == 0) gc_collect(1);
    else hit = 1;
    gc_oom_handler = NULL;
    CHECK(hit);
    CHECK_CONTAINS(oom_msg, "to-space overflow");
    tg_teardown();
}

/* ---- mark-compact specifics ---- */

TEST(compact_slides_live_objects_down_in_order) {
    tg_setup(GC_COMPACT, 1 << 20);
    Value a = cons(MAKE_FIX(1), V_NIL);
    GC_PUSH(&a);
    Value b = make_vector(50, MAKE_FIX(0));      /* garbage once dropped */
    (void)b;
    Value c = make_string("after the gap", 13);
    GC_PUSH(&c);
    Value d = cons(c, a);
    GC_PUSH(&d);
    uint64_t *a0 = (uint64_t *)a;
    gc_collect(1);
    CHECK_EQ((uint64_t *)a, a0);                 /* the first object stays put */
    CHECK_EQ((uint64_t *)c, (uint64_t *)a + 3);  /* the string slid into the gap */
    CHECK_EQ((uint64_t *)d, (uint64_t *)c + SIZE_OF(c) + 1);
    CHECK(CAR(d) == c && CDR(d) == a);
    CHECK_STR(str_chars(c), "after the gap");
    CHECK_EQ(gc_heap_used(), (3 + SIZE_OF(c) + 1 + 3) * 8);
    CHECK_EQ(gc_stats.bytes_copied, (SIZE_OF(c) + 1 + 3) * 8);
    GC_POP(3);
    tg_teardown();
}

TEST(compact_handles_objects_across_bitmap_blocks) {
    tg_setup(GC_COMPACT, 4 << 20);
    Value keep = V_NIL;
    gc_root(&keep);
    /* Sizes that straddle 64-word blocks in every way. */
    for (int i = 0; i < 3000; i++) {
        Value v = make_vector((size_t)(i % 150), MAKE_FIX(i));
        if (i % 3 == 0) keep = cons(v, keep);
    }
    gc_collect(1);
    int i = 2999 - 2999 % 3;
    for (Value p = keep; p != V_NIL; p = CDR(p), i -= 3) {
        Value v = CAR(p);
        CHECK_EQ(vec_len(v), (size_t)(i % 150));
        if (i % 150) CHECK_EQ(VREF(v, i % 150 - 1), MAKE_FIX(i));
    }
    CHECK_EQ(i, -3);
    char msg[256];
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    tg_teardown();
}

/* ---- generational specifics ---- */

static void gen_setup(size_t heap, size_t nursery, int bug) {
    GcConfig cfg = {.kind = GC_GEN, .heap_bytes = heap, .nursery_bytes = nursery, .poison = 1,
                    .bug = bug};
    tg_setup_cfg(&cfg);
}

TEST(gen_minor_collections_promote_survivors) {
    gen_setup(4 << 20, 256 << 10, BUG_NONE);
    Value keep = V_NIL;
    gc_root(&keep);
    CHECK(gc_is_young(cons(V_NIL, V_NIL)));
    for (int i = 0; i < 300000; i++) {
        Value p = cons(MAKE_FIX(i), V_NIL);
        if (i % 1000 == 0) keep = cons(p, keep);
    }
    CHECK(gc_stats.minor >= 25);
    CHECK_EQ(gc_stats.major, 0);
    /* Only the kept pairs were promoted: about 1 in 1000 allocations. */
    CHECK(gc_stats.bytes_promoted < 30 * 1024);
    int n = 0;
    for (Value p = keep; p != V_NIL; p = CDR(p), n++)
        CHECK_EQ(CAR(CAR(p)), MAKE_FIX(299000 - 1000 * n));
    CHECK_EQ(n, 300);
    tg_teardown();
}

TEST(gen_write_barrier_remembers_old_to_young) {
    gen_setup(4 << 20, 64 << 10, BUG_NONE);
    Value old = make_vector(4, V_NIL);
    gc_root(&old);
    gc_collect(0);                                /* promote it */
    CHECK(!gc_is_young(old));
    Value young = cons(MAKE_FIX(42), V_NIL);
    CHECK(gc_is_young(young));
    uint64_t before = gc_stats.barrier_remembered;
    gc_write(old, 1, young);
    gc_write(old, 2, young);                      /* already remembered */
    gc_write(old, 3, MAKE_FIX(1));                /* not a pointer */
    CHECK_EQ(gc_stats.barrier_remembered, before + 1);
    CHECK(HDR(old) & F_REMEMBERED);
    char msg[256];
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    for (int i = 0; i < 50000; i++) cons(V_NIL, V_NIL);   /* several minors */
    CHECK_EQ(CAR(VREF(old, 0)), MAKE_FIX(42));
    CHECK(VREF(old, 0) == VREF(old, 1));
    CHECK(!(HDR(old) & F_REMEMBERED));
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    tg_teardown();
}

TEST(gen_bug_no_barrier_is_caught) {
    gen_setup(4 << 20, 64 << 10, BUG_NO_BARRIER);
    Value old = make_vector(1, V_NIL);
    gc_root(&old);
    gc_collect(0);
    Value young = cons(MAKE_FIX(42), V_NIL);
    gc_write(old, 1, young);
    char msg[256];
    CHECK(gc_verify(msg, sizeof msg, NULL) > 0);
    CHECK_CONTAINS(msg, "not remembered");
    gc_collect(0);
    /* The pair was not copied: the old vector now points at poison. */
    CHECK(gc_verify(msg, sizeof msg, NULL) > 0);
    CHECK(*(uint64_t *)VREF(old, 0) == 0xdeadbeefdeadbeefull);
    VREF(old, 0) = V_NIL;
    tg_teardown();
}

TEST(gen_big_objects_are_allocated_old) {
    gen_setup(4 << 20, 64 << 10, BUG_NONE);
    Value fill = cons(MAKE_FIX(5), V_NIL);
    GC_PUSH(&fill);
    Value big = make_vector(5000, fill);          /* 40 KB, a quarter of the nursery is 16 KB */
    GC_POP(1);
    gc_root(&big);
    CHECK(!gc_is_young(big));
    CHECK(HDR(big) & F_REMEMBERED);               /* filled with a young pair */
    char msg[256];
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    gc_collect(0);
    CHECK_EQ(CAR(VREF(big, 4999)), MAKE_FIX(5));
    CHECK(!gc_is_young(VREF(big, 0)));
    tg_teardown();
}

TEST(gen_major_compacts_both_generations) {
    gen_setup(2 << 20, 128 << 10, BUG_NONE);
    Value keep = V_NIL;
    gc_root(&keep);
    for (int round = 0; round < 20; round++) {
        Value lst = tg_range_list(2000);            /* 48 KB, promoted then dropped */
        GC_PUSH(&lst);
        gc_collect(0);
        if (round % 5 == 0) keep = cons(lst, keep);
        GC_POP(1);
    }
    gc_collect(1);
    CHECK(gc_stats.major >= 1);
    CHECK_EQ(gc_heap_used(), (4 + 4 * 2000) * 24);
    for (Value p = keep; p != V_NIL; p = CDR(p)) CHECK(list_ok(CAR(p), 2000));
    CHECK(gc_capacity() == (2 << 20) - (128 << 10));
    tg_teardown();
}

TEST(gen_nursery_shrinks_when_live_data_grows) {
    gen_setup(1 << 20, 256 << 10, BUG_NONE);
    Value lst = V_NIL;
    gc_root(&lst);
    /* 36,000 pairs is 864 KB: more than the 768 KB old generation. */
    for (int i = 0; i < 36000; i++) lst = cons(MAKE_FIX(i), lst);
    gc_collect(1);
    CHECK((size_t)((uint8_t *)gc_young_hi - (uint8_t *)gc_young_lo) < (256 << 10));
    CHECK(!gc_is_young(lst));
    for (int i = 36000; i < 40000; i++) lst = cons(MAKE_FIX(i), lst);
    int n = 0;
    for (Value p = lst; p != V_NIL; p = CDR(p), n++) CHECK_EQ(CAR(p), MAKE_FIX(39999 - n));
    CHECK_EQ(n, 40000);
    char msg[256];
    CHECK_EQ(gc_verify(msg, sizeof msg, NULL), 0);
    tg_teardown();
}

/* Keep every 50th pair of a long run of garbage pairs: plenty of memory is
 * free afterwards, but only mark-sweep cannot find room for one big vector,
 * because it never moves the survivors together. */
TEST(marksweep_fragments_and_the_movers_do_not) {
    for (int k = 0; k < NKINDS; k++) {
        tg_setup(ALL_KINDS[k], 4 << 20);
        Value keep = V_NIL;
        gc_root(&keep);
        for (int i = 0; i < 400000; i++) {   /* twice the heap, so it fills */
            Value p = cons(MAKE_FIX(i), V_NIL);
            if (i % 50 == 0) keep = cons(p, keep);
        }
        gc_collect(1);
        size_t free_bytes = gc_cfg.heap_bytes - gc_heap_used();
        size_t want = 20000;   /* words: 160 KB */
        CHECK(free_bytes > 8 * want * 2);
        gc_oom_handler = oom_jump;
        volatile int hit = 0;
        oom_msg[0] = 0;
        if (setjmp(oom_jb) == 0) gc_alloc(T_VECTOR, want);
        else hit = 1;
        gc_oom_handler = NULL;
        if (ALL_KINDS[k] == GC_MARKSWEEP) {
            CHECK(hit);
            CHECK_CONTAINS(oom_msg, "largest hole");
        } else {
            CHECK(!hit);
        }
        tg_teardown();
    }
}
