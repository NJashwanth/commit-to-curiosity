#include "opcodes.h"

const OpInfo tw_ops[OP_COUNT] = {
#define X(name, code, text, imm, sig, align) [code] = {text, sig, imm, align, 1},
    TW_OPCODES(X)
#undef X
};
