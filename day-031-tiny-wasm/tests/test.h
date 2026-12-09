/* A tiny test harness: TEST(name) registers itself before main runs, and the
 * CHECK macros record a failure and return from the test. */
#ifndef TW_TEST_H
#define TW_TEST_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void (*TestFn)(void);
void tw_register(const char *name, TestFn fn);
void tw_fail(const char *file, int line, const char *msg);
extern long tw_checks;

#define TEST(name)                                                        \
    static void name(void);                                               \
    __attribute__((constructor)) static void reg_##name(void) {           \
        tw_register(#name, name);                                         \
    }                                                                     \
    static void name(void)

#define CHECK(cond)                                                       \
    do {                                                                  \
        tw_checks++;                                                      \
        if (!(cond)) { tw_fail(__FILE__, __LINE__, #cond); return; }      \
    } while (0)

#define CHECK_EQ(a, b)                                                    \
    do {                                                                  \
        unsigned long long a_ = (unsigned long long)(a);                  \
        unsigned long long b_ = (unsigned long long)(b);                  \
        tw_checks++;                                                      \
        if (a_ != b_) {                                                   \
            char m_[256];                                                 \
            snprintf(m_, sizeof m_, "%s == %s (0x%llx vs 0x%llx)", #a, #b,  \
                     a_, b_);                                             \
            tw_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#define CHECK_STR(a, b)                                                   \
    do {                                                                  \
        const char *a_ = (a), *b_ = (b);                                  \
        tw_checks++;                                                      \
        if (!a_ || !b_ || strcmp(a_, b_) != 0) {                          \
            char m_[512];                                                 \
            snprintf(m_, sizeof m_, "%s == %s (\"%s\" vs \"%s\")", #a, #b,  \
                     a_ ? a_ : "(null)", b_ ? b_ : "(null)");             \
            tw_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#define CHECK_CONTAINS(hay, needle)                                       \
    do {                                                                  \
        const char *h_ = (hay), *n_ = (needle);                           \
        tw_checks++;                                                      \
        if (!h_ || !strstr(h_, n_)) {                                     \
            char m_[512];                                                 \
            snprintf(m_, sizeof m_, "\"%.300s\" contains \"%s\"",         \
                     h_ ? h_ : "(null)", n_);                             \
            tw_fail(__FILE__, __LINE__, m_);                              \
            return;                                                       \
        }                                                                 \
    } while (0)

#endif
