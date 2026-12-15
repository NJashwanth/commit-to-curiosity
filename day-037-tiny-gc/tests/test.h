/* A tiny test harness: TEST(name) registers itself before main runs, and the
 * CHECK macros record a failure and return from the test. */
#ifndef TGC_TEST_H
#define TGC_TEST_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void (*TestFn)(void);
void tg_register(const char *name, TestFn fn);
void tg_fail(const char *file, int line, const char *msg);
extern long tg_checks;

#define TEST(name)                                                        \
    static void name(void);                                               \
    __attribute__((constructor)) static void reg_##name(void) {           \
        tg_register(#name, name);                                         \
    }                                                                     \
    static void name(void)

#define CHECK(cond)                                                       \
    do {                                                                  \
        tg_checks++;                                                      \
        if (!(cond)) { tg_fail(__FILE__, __LINE__, #cond); return; }      \
    } while (0)

#define CHECK_EQ(a, b)                                                    \
    do {                                                                  \
        unsigned long long a_ = (unsigned long long)(a);                  \
        unsigned long long b_ = (unsigned long long)(b);                  \
        tg_checks++;                                                      \
        if (a_ != b_) {                                                   \
            char m_[256];                                                 \
            snprintf(m_, sizeof m_, "%s == %s (0x%llx vs 0x%llx)", #a, #b,  \
                     a_, b_);                                             \
            tg_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#define CHECK_STR(a, b)                                                   \
    do {                                                                  \
        const char *a_ = (a), *b_ = (b);                                  \
        tg_checks++;                                                      \
        if (!a_ || !b_ || strcmp(a_, b_) != 0) {                          \
            char m_[512];                                                 \
            snprintf(m_, sizeof m_, "%s == %s (\"%s\" vs \"%s\")", #a, #b,  \
                     a_ ? a_ : "(null)", b_ ? b_ : "(null)");             \
            tg_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#define CHECK_CONTAINS(hay, needle)                                       \
    do {                                                                  \
        const char *h_ = (hay), *n_ = (needle);                           \
        tg_checks++;                                                      \
        if (!h_ || !strstr(h_, n_)) {                                     \
            char m_[512];                                                 \
            snprintf(m_, sizeof m_, "\"%.300s\" contains \"%s\"",         \
                     h_ ? h_ : "(null)", n_);                             \
            tg_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#endif
