/* Values and heap objects.
 *
 * A Value is one 64-bit word:
 *   ...xxxx1   fixnum (63-bit signed integer, shifted left by one)
 *   ...xx000   pointer to a heap object (never 0)
 *   ...xx010   immediate constant: (), #t, #f, unspecified, eof, unbound
 *   ...xx110   primitive procedure, index in the high bits
 *
 * A heap object is a header word followed by `size` payload words:
 *   bits 0-7   type
 *   bits 8-15  flags (mark bit, remembered bit)
 *   bits 16-63 payload size in words
 * Every payload word of every type is a Value, except STRING, whose payload
 * is raw bytes, and FREE, whose payload is garbage. That one rule is all a
 * collector needs to know to trace the heap.
 */
#ifndef TGC_VALUE_H
#define TGC_VALUE_H

#include <stddef.h>
#include <stdint.h>

typedef uint64_t Value;

#define V_NIL    ((Value)0x02)
#define V_TRUE   ((Value)0x0a)
#define V_FALSE  ((Value)0x12)
#define V_UNSPEC ((Value)0x1a)
#define V_EOF    ((Value)0x22)
#define V_UNBOUND ((Value)0x2a)

#define IS_FIXNUM(v)  (((v) & 1) != 0)
#define IS_PTR(v)     ((v) != 0 && ((v) & 7) == 0)
#define IS_PRIM(v)    (((v) & 7) == 6)
#define MAKE_FIX(n)   ((Value)(((uint64_t)(int64_t)(n) << 1) | 1))
#define FIX(v)        ((int64_t)(v) >> 1)
#define MAKE_PRIM(i)  ((Value)(((uint64_t)(i) << 3) | 6))
#define PRIM_INDEX(v) ((int)((v) >> 3))
#define BOOL(c)       ((c) ? V_TRUE : V_FALSE)
#define FIX_MAX       ((int64_t)(INT64_MAX >> 1))
#define FIX_MIN       ((int64_t)(INT64_MIN >> 1))

enum {
    T_FREE = 0,     /* a free chunk in the mark-sweep heap */
    T_PAIR,         /* car, cdr */
    T_VECTOR,       /* elements */
    T_STRING,       /* raw: byte length word, then bytes */
    T_SYMBOL,       /* name (a string), hash (fixnum) */
    T_FRAME,        /* environment frame: parent, slots... */
    T_CLOSURE,      /* lambda id (fixnum), env */
    T_CONT,         /* continuation frame: tag (fixnum), next, env, extra... */
    T_KONT,         /* first-class continuation: the captured kont */
    T_FORWARD,      /* moved during a copying collection: field 0 = new address */
    T_NTYPES
};

#define HDR(v)        (((uint64_t *)(v))[0])
#define FIELDS(v)     (((Value *)(v)) + 1)
#define FIELD(v, i)   (((Value *)(v))[1 + (i)])
#define HDR_TYPE(h)   ((int)((h) & 0xff))
#define HDR_SIZE(h)   ((size_t)((h) >> 16))
#define MAKE_HDR(t, n) ((uint64_t)(t) | ((uint64_t)(n) << 16))
#define F_MARK        ((uint64_t)1 << 8)
#define F_REMEMBERED  ((uint64_t)1 << 9)
#define TYPE_OF(v)    HDR_TYPE(HDR(v))
#define SIZE_OF(v)    HDR_SIZE(HDR(v))
#define OBJ_WORDS(h)  (1 + HDR_SIZE(h))

static inline int is_type(Value v, int t) { return IS_PTR(v) && TYPE_OF(v) == t; }
static inline int has_pointers(int type) { return type != T_STRING && type != T_FREE; }

const char *type_name(int type);

#endif
