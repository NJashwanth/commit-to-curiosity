/* Every instruction tiny-wasm understands, as one X-macro table:
 *   X(NAME, code, "text name", immediate kind, "type signature", natural alignment)
 * Single-byte opcodes use their binary value as the code. The 0xFC prefixed
 * ones are stored as 0xE0 + their sub-opcode, and the internal instructions
 * that only exist after translation (jumps with a precomputed stack height)
 * live at 0xF0 and up. Signatures use i=i32 I=i64 f=f32 F=f64, params on the
 * left of '>' and results on the right; "" means the validator handles the
 * instruction by hand. */
#ifndef TW_OPCODES_H
#define TW_OPCODES_H

enum {
    IM_NONE, IM_BLOCK, IM_LABEL, IM_BRTABLE, IM_FUNC, IM_CALLIND, IM_LOCAL,
    IM_GLOBAL, IM_MEM, IM_MEM0, IM_I32, IM_I64, IM_F32, IM_F64, IM_SELT,
    IM_MEMINIT, IM_DATA, IM_MEMCOPY,
};

#define TW_OPCODES(X) \
    X(UNREACHABLE,   0x00, "unreachable",   IM_NONE,    "",      0) \
    X(NOP,           0x01, "nop",           IM_NONE,    "",      0) \
    X(BLOCK,         0x02, "block",         IM_BLOCK,   "",      0) \
    X(LOOP,          0x03, "loop",          IM_BLOCK,   "",      0) \
    X(IF,            0x04, "if",            IM_BLOCK,   "",      0) \
    X(ELSE,          0x05, "else",          IM_NONE,    "",      0) \
    X(END,           0x0B, "end",           IM_NONE,    "",      0) \
    X(BR,            0x0C, "br",            IM_LABEL,   "",      0) \
    X(BR_IF,         0x0D, "br_if",         IM_LABEL,   "",      0) \
    X(BR_TABLE,      0x0E, "br_table",      IM_BRTABLE, "",      0) \
    X(RETURN,        0x0F, "return",        IM_NONE,    "",      0) \
    X(CALL,          0x10, "call",          IM_FUNC,    "",      0) \
    X(CALL_INDIRECT, 0x11, "call_indirect", IM_CALLIND, "",      0) \
    X(DROP,          0x1A, "drop",          IM_NONE,    "",      0) \
    X(SELECT,        0x1B, "select",        IM_NONE,    "",      0) \
    X(SELECT_T,      0x1C, "select",        IM_SELT,    "",      0) \
    X(LOCAL_GET,     0x20, "local.get",     IM_LOCAL,   "",      0) \
    X(LOCAL_SET,     0x21, "local.set",     IM_LOCAL,   "",      0) \
    X(LOCAL_TEE,     0x22, "local.tee",     IM_LOCAL,   "",      0) \
    X(GLOBAL_GET,    0x23, "global.get",    IM_GLOBAL,  "",      0) \
    X(GLOBAL_SET,    0x24, "global.set",    IM_GLOBAL,  "",      0) \
    X(I32_LOAD,      0x28, "i32.load",      IM_MEM,     "i>i",   2) \
    X(I64_LOAD,      0x29, "i64.load",      IM_MEM,     "i>I",   3) \
    X(F32_LOAD,      0x2A, "f32.load",      IM_MEM,     "i>f",   2) \
    X(F64_LOAD,      0x2B, "f64.load",      IM_MEM,     "i>F",   3) \
    X(I32_LOAD8_S,   0x2C, "i32.load8_s",   IM_MEM,     "i>i",   0) \
    X(I32_LOAD8_U,   0x2D, "i32.load8_u",   IM_MEM,     "i>i",   0) \
    X(I32_LOAD16_S,  0x2E, "i32.load16_s",  IM_MEM,     "i>i",   1) \
    X(I32_LOAD16_U,  0x2F, "i32.load16_u",  IM_MEM,     "i>i",   1) \
    X(I64_LOAD8_S,   0x30, "i64.load8_s",   IM_MEM,     "i>I",   0) \
    X(I64_LOAD8_U,   0x31, "i64.load8_u",   IM_MEM,     "i>I",   0) \
    X(I64_LOAD16_S,  0x32, "i64.load16_s",  IM_MEM,     "i>I",   1) \
    X(I64_LOAD16_U,  0x33, "i64.load16_u",  IM_MEM,     "i>I",   1) \
    X(I64_LOAD32_S,  0x34, "i64.load32_s",  IM_MEM,     "i>I",   2) \
    X(I64_LOAD32_U,  0x35, "i64.load32_u",  IM_MEM,     "i>I",   2) \
    X(I32_STORE,     0x36, "i32.store",     IM_MEM,     "ii>",   2) \
    X(I64_STORE,     0x37, "i64.store",     IM_MEM,     "iI>",   3) \
    X(F32_STORE,     0x38, "f32.store",     IM_MEM,     "if>",   2) \
    X(F64_STORE,     0x39, "f64.store",     IM_MEM,     "iF>",   3) \
    X(I32_STORE8,    0x3A, "i32.store8",    IM_MEM,     "ii>",   0) \
    X(I32_STORE16,   0x3B, "i32.store16",   IM_MEM,     "ii>",   1) \
    X(I64_STORE8,    0x3C, "i64.store8",    IM_MEM,     "iI>",   0) \
    X(I64_STORE16,   0x3D, "i64.store16",   IM_MEM,     "iI>",   1) \
    X(I64_STORE32,   0x3E, "i64.store32",   IM_MEM,     "iI>",   2) \
    X(MEMORY_SIZE,   0x3F, "memory.size",   IM_MEM0,    ">i",    0) \
    X(MEMORY_GROW,   0x40, "memory.grow",   IM_MEM0,    "i>i",   0) \
    X(I32_CONST,     0x41, "i32.const",     IM_I32,     ">i",    0) \
    X(I64_CONST,     0x42, "i64.const",     IM_I64,     ">I",    0) \
    X(F32_CONST,     0x43, "f32.const",     IM_F32,     ">f",    0) \
    X(F64_CONST,     0x44, "f64.const",     IM_F64,     ">F",    0) \
    X(I32_EQZ,       0x45, "i32.eqz",       IM_NONE,    "i>i",   0) \
    X(I32_EQ,        0x46, "i32.eq",        IM_NONE,    "ii>i",  0) \
    X(I32_NE,        0x47, "i32.ne",        IM_NONE,    "ii>i",  0) \
    X(I32_LT_S,      0x48, "i32.lt_s",      IM_NONE,    "ii>i",  0) \
    X(I32_LT_U,      0x49, "i32.lt_u",      IM_NONE,    "ii>i",  0) \
    X(I32_GT_S,      0x4A, "i32.gt_s",      IM_NONE,    "ii>i",  0) \
    X(I32_GT_U,      0x4B, "i32.gt_u",      IM_NONE,    "ii>i",  0) \
    X(I32_LE_S,      0x4C, "i32.le_s",      IM_NONE,    "ii>i",  0) \
    X(I32_LE_U,      0x4D, "i32.le_u",      IM_NONE,    "ii>i",  0) \
    X(I32_GE_S,      0x4E, "i32.ge_s",      IM_NONE,    "ii>i",  0) \
    X(I32_GE_U,      0x4F, "i32.ge_u",      IM_NONE,    "ii>i",  0) \
    X(I64_EQZ,       0x50, "i64.eqz",       IM_NONE,    "I>i",   0) \
    X(I64_EQ,        0x51, "i64.eq",        IM_NONE,    "II>i",  0) \
    X(I64_NE,        0x52, "i64.ne",        IM_NONE,    "II>i",  0) \
    X(I64_LT_S,      0x53, "i64.lt_s",      IM_NONE,    "II>i",  0) \
    X(I64_LT_U,      0x54, "i64.lt_u",      IM_NONE,    "II>i",  0) \
    X(I64_GT_S,      0x55, "i64.gt_s",      IM_NONE,    "II>i",  0) \
    X(I64_GT_U,      0x56, "i64.gt_u",      IM_NONE,    "II>i",  0) \
    X(I64_LE_S,      0x57, "i64.le_s",      IM_NONE,    "II>i",  0) \
    X(I64_LE_U,      0x58, "i64.le_u",      IM_NONE,    "II>i",  0) \
    X(I64_GE_S,      0x59, "i64.ge_s",      IM_NONE,    "II>i",  0) \
    X(I64_GE_U,      0x5A, "i64.ge_u",      IM_NONE,    "II>i",  0) \
    X(F32_EQ,        0x5B, "f32.eq",        IM_NONE,    "ff>i",  0) \
    X(F32_NE,        0x5C, "f32.ne",        IM_NONE,    "ff>i",  0) \
    X(F32_LT,        0x5D, "f32.lt",        IM_NONE,    "ff>i",  0) \
    X(F32_GT,        0x5E, "f32.gt",        IM_NONE,    "ff>i",  0) \
    X(F32_LE,        0x5F, "f32.le",        IM_NONE,    "ff>i",  0) \
    X(F32_GE,        0x60, "f32.ge",        IM_NONE,    "ff>i",  0) \
    X(F64_EQ,        0x61, "f64.eq",        IM_NONE,    "FF>i",  0) \
    X(F64_NE,        0x62, "f64.ne",        IM_NONE,    "FF>i",  0) \
    X(F64_LT,        0x63, "f64.lt",        IM_NONE,    "FF>i",  0) \
    X(F64_GT,        0x64, "f64.gt",        IM_NONE,    "FF>i",  0) \
    X(F64_LE,        0x65, "f64.le",        IM_NONE,    "FF>i",  0) \
    X(F64_GE,        0x66, "f64.ge",        IM_NONE,    "FF>i",  0) \
    X(I32_CLZ,       0x67, "i32.clz",       IM_NONE,    "i>i",   0) \
    X(I32_CTZ,       0x68, "i32.ctz",       IM_NONE,    "i>i",   0) \
    X(I32_POPCNT,    0x69, "i32.popcnt",    IM_NONE,    "i>i",   0) \
    X(I32_ADD,       0x6A, "i32.add",       IM_NONE,    "ii>i",  0) \
    X(I32_SUB,       0x6B, "i32.sub",       IM_NONE,    "ii>i",  0) \
    X(I32_MUL,       0x6C, "i32.mul",       IM_NONE,    "ii>i",  0) \
    X(I32_DIV_S,     0x6D, "i32.div_s",     IM_NONE,    "ii>i",  0) \
    X(I32_DIV_U,     0x6E, "i32.div_u",     IM_NONE,    "ii>i",  0) \
    X(I32_REM_S,     0x6F, "i32.rem_s",     IM_NONE,    "ii>i",  0) \
    X(I32_REM_U,     0x70, "i32.rem_u",     IM_NONE,    "ii>i",  0) \
    X(I32_AND,       0x71, "i32.and",       IM_NONE,    "ii>i",  0) \
    X(I32_OR,        0x72, "i32.or",        IM_NONE,    "ii>i",  0) \
    X(I32_XOR,       0x73, "i32.xor",       IM_NONE,    "ii>i",  0) \
    X(I32_SHL,       0x74, "i32.shl",       IM_NONE,    "ii>i",  0) \
    X(I32_SHR_S,     0x75, "i32.shr_s",     IM_NONE,    "ii>i",  0) \
    X(I32_SHR_U,     0x76, "i32.shr_u",     IM_NONE,    "ii>i",  0) \
    X(I32_ROTL,      0x77, "i32.rotl",      IM_NONE,    "ii>i",  0) \
    X(I32_ROTR,      0x78, "i32.rotr",      IM_NONE,    "ii>i",  0) \
    X(I64_CLZ,       0x79, "i64.clz",       IM_NONE,    "I>I",   0) \
    X(I64_CTZ,       0x7A, "i64.ctz",       IM_NONE,    "I>I",   0) \
    X(I64_POPCNT,    0x7B, "i64.popcnt",    IM_NONE,    "I>I",   0) \
    X(I64_ADD,       0x7C, "i64.add",       IM_NONE,    "II>I",  0) \
    X(I64_SUB,       0x7D, "i64.sub",       IM_NONE,    "II>I",  0) \
    X(I64_MUL,       0x7E, "i64.mul",       IM_NONE,    "II>I",  0) \
    X(I64_DIV_S,     0x7F, "i64.div_s",     IM_NONE,    "II>I",  0) \
    X(I64_DIV_U,     0x80, "i64.div_u",     IM_NONE,    "II>I",  0) \
    X(I64_REM_S,     0x81, "i64.rem_s",     IM_NONE,    "II>I",  0) \
    X(I64_REM_U,     0x82, "i64.rem_u",     IM_NONE,    "II>I",  0) \
    X(I64_AND,       0x83, "i64.and",       IM_NONE,    "II>I",  0) \
    X(I64_OR,        0x84, "i64.or",        IM_NONE,    "II>I",  0) \
    X(I64_XOR,       0x85, "i64.xor",       IM_NONE,    "II>I",  0) \
    X(I64_SHL,       0x86, "i64.shl",       IM_NONE,    "II>I",  0) \
    X(I64_SHR_S,     0x87, "i64.shr_s",     IM_NONE,    "II>I",  0) \
    X(I64_SHR_U,     0x88, "i64.shr_u",     IM_NONE,    "II>I",  0) \
    X(I64_ROTL,      0x89, "i64.rotl",      IM_NONE,    "II>I",  0) \
    X(I64_ROTR,      0x8A, "i64.rotr",      IM_NONE,    "II>I",  0) \
    X(F32_ABS,       0x8B, "f32.abs",       IM_NONE,    "f>f",   0) \
    X(F32_NEG,       0x8C, "f32.neg",       IM_NONE,    "f>f",   0) \
    X(F32_CEIL,      0x8D, "f32.ceil",      IM_NONE,    "f>f",   0) \
    X(F32_FLOOR,     0x8E, "f32.floor",     IM_NONE,    "f>f",   0) \
    X(F32_TRUNC,     0x8F, "f32.trunc",     IM_NONE,    "f>f",   0) \
    X(F32_NEAREST,   0x90, "f32.nearest",   IM_NONE,    "f>f",   0) \
    X(F32_SQRT,      0x91, "f32.sqrt",      IM_NONE,    "f>f",   0) \
    X(F32_ADD,       0x92, "f32.add",       IM_NONE,    "ff>f",  0) \
    X(F32_SUB,       0x93, "f32.sub",       IM_NONE,    "ff>f",  0) \
    X(F32_MUL,       0x94, "f32.mul",       IM_NONE,    "ff>f",  0) \
    X(F32_DIV,       0x95, "f32.div",       IM_NONE,    "ff>f",  0) \
    X(F32_MIN,       0x96, "f32.min",       IM_NONE,    "ff>f",  0) \
    X(F32_MAX,       0x97, "f32.max",       IM_NONE,    "ff>f",  0) \
    X(F32_COPYSIGN,  0x98, "f32.copysign",  IM_NONE,    "ff>f",  0) \
    X(F64_ABS,       0x99, "f64.abs",       IM_NONE,    "F>F",   0) \
    X(F64_NEG,       0x9A, "f64.neg",       IM_NONE,    "F>F",   0) \
    X(F64_CEIL,      0x9B, "f64.ceil",      IM_NONE,    "F>F",   0) \
    X(F64_FLOOR,     0x9C, "f64.floor",     IM_NONE,    "F>F",   0) \
    X(F64_TRUNC,     0x9D, "f64.trunc",     IM_NONE,    "F>F",   0) \
    X(F64_NEAREST,   0x9E, "f64.nearest",   IM_NONE,    "F>F",   0) \
    X(F64_SQRT,      0x9F, "f64.sqrt",      IM_NONE,    "F>F",   0) \
    X(F64_ADD,       0xA0, "f64.add",       IM_NONE,    "FF>F",  0) \
    X(F64_SUB,       0xA1, "f64.sub",       IM_NONE,    "FF>F",  0) \
    X(F64_MUL,       0xA2, "f64.mul",       IM_NONE,    "FF>F",  0) \
    X(F64_DIV,       0xA3, "f64.div",       IM_NONE,    "FF>F",  0) \
    X(F64_MIN,       0xA4, "f64.min",       IM_NONE,    "FF>F",  0) \
    X(F64_MAX,       0xA5, "f64.max",       IM_NONE,    "FF>F",  0) \
    X(F64_COPYSIGN,  0xA6, "f64.copysign",  IM_NONE,    "FF>F",  0) \
    X(I32_WRAP_I64,        0xA7, "i32.wrap_i64",        IM_NONE, "I>i", 0) \
    X(I32_TRUNC_F32_S,     0xA8, "i32.trunc_f32_s",     IM_NONE, "f>i", 0) \
    X(I32_TRUNC_F32_U,     0xA9, "i32.trunc_f32_u",     IM_NONE, "f>i", 0) \
    X(I32_TRUNC_F64_S,     0xAA, "i32.trunc_f64_s",     IM_NONE, "F>i", 0) \
    X(I32_TRUNC_F64_U,     0xAB, "i32.trunc_f64_u",     IM_NONE, "F>i", 0) \
    X(I64_EXTEND_I32_S,    0xAC, "i64.extend_i32_s",    IM_NONE, "i>I", 0) \
    X(I64_EXTEND_I32_U,    0xAD, "i64.extend_i32_u",    IM_NONE, "i>I", 0) \
    X(I64_TRUNC_F32_S,     0xAE, "i64.trunc_f32_s",     IM_NONE, "f>I", 0) \
    X(I64_TRUNC_F32_U,     0xAF, "i64.trunc_f32_u",     IM_NONE, "f>I", 0) \
    X(I64_TRUNC_F64_S,     0xB0, "i64.trunc_f64_s",     IM_NONE, "F>I", 0) \
    X(I64_TRUNC_F64_U,     0xB1, "i64.trunc_f64_u",     IM_NONE, "F>I", 0) \
    X(F32_CONVERT_I32_S,   0xB2, "f32.convert_i32_s",   IM_NONE, "i>f", 0) \
    X(F32_CONVERT_I32_U,   0xB3, "f32.convert_i32_u",   IM_NONE, "i>f", 0) \
    X(F32_CONVERT_I64_S,   0xB4, "f32.convert_i64_s",   IM_NONE, "I>f", 0) \
    X(F32_CONVERT_I64_U,   0xB5, "f32.convert_i64_u",   IM_NONE, "I>f", 0) \
    X(F32_DEMOTE_F64,      0xB6, "f32.demote_f64",      IM_NONE, "F>f", 0) \
    X(F64_CONVERT_I32_S,   0xB7, "f64.convert_i32_s",   IM_NONE, "i>F", 0) \
    X(F64_CONVERT_I32_U,   0xB8, "f64.convert_i32_u",   IM_NONE, "i>F", 0) \
    X(F64_CONVERT_I64_S,   0xB9, "f64.convert_i64_s",   IM_NONE, "I>F", 0) \
    X(F64_CONVERT_I64_U,   0xBA, "f64.convert_i64_u",   IM_NONE, "I>F", 0) \
    X(F64_PROMOTE_F32,     0xBB, "f64.promote_f32",     IM_NONE, "f>F", 0) \
    X(I32_REINTERPRET_F32, 0xBC, "i32.reinterpret_f32", IM_NONE, "f>i", 0) \
    X(I64_REINTERPRET_F64, 0xBD, "i64.reinterpret_f64", IM_NONE, "F>I", 0) \
    X(F32_REINTERPRET_I32, 0xBE, "f32.reinterpret_i32", IM_NONE, "i>f", 0) \
    X(F64_REINTERPRET_I64, 0xBF, "f64.reinterpret_i64", IM_NONE, "I>F", 0) \
    X(I32_EXTEND8_S,       0xC0, "i32.extend8_s",       IM_NONE, "i>i", 0) \
    X(I32_EXTEND16_S,      0xC1, "i32.extend16_s",      IM_NONE, "i>i", 0) \
    X(I64_EXTEND8_S,       0xC2, "i64.extend8_s",       IM_NONE, "I>I", 0) \
    X(I64_EXTEND16_S,      0xC3, "i64.extend16_s",      IM_NONE, "I>I", 0) \
    X(I64_EXTEND32_S,      0xC4, "i64.extend32_s",      IM_NONE, "I>I", 0) \
    X(I32_TRUNC_SAT_F32_S, 0xE0, "i32.trunc_sat_f32_s", IM_NONE, "f>i", 0) \
    X(I32_TRUNC_SAT_F32_U, 0xE1, "i32.trunc_sat_f32_u", IM_NONE, "f>i", 0) \
    X(I32_TRUNC_SAT_F64_S, 0xE2, "i32.trunc_sat_f64_s", IM_NONE, "F>i", 0) \
    X(I32_TRUNC_SAT_F64_U, 0xE3, "i32.trunc_sat_f64_u", IM_NONE, "F>i", 0) \
    X(I64_TRUNC_SAT_F32_S, 0xE4, "i64.trunc_sat_f32_s", IM_NONE, "f>I", 0) \
    X(I64_TRUNC_SAT_F32_U, 0xE5, "i64.trunc_sat_f32_u", IM_NONE, "f>I", 0) \
    X(I64_TRUNC_SAT_F64_S, 0xE6, "i64.trunc_sat_f64_s", IM_NONE, "F>I", 0) \
    X(I64_TRUNC_SAT_F64_U, 0xE7, "i64.trunc_sat_f64_u", IM_NONE, "F>I", 0) \
    X(MEMORY_INIT,         0xE8, "memory.init",         IM_MEMINIT, "iii>", 0) \
    X(DATA_DROP,           0xE9, "data.drop",           IM_DATA,    "",     0) \
    X(MEMORY_COPY,         0xEA, "memory.copy",         IM_MEMCOPY, "iii>", 0) \
    X(MEMORY_FILL,         0xEB, "memory.fill",         IM_MEM0,    "iii>", 0) \
    X(JMP,                 0xF0, "jmp",                 IM_NONE, "", 0) \
    X(BR_ADJ,              0xF1, "br.adj",              IM_NONE, "", 0) \
    X(BR_IF_ADJ,           0xF2, "br_if.adj",           IM_NONE, "", 0) \
    X(BR_UNLESS,           0xF3, "br_unless",           IM_NONE, "", 0) \
    X(BR_TABLE_ADJ,        0xF4, "br_table.adj",        IM_NONE, "", 0) \
    X(JMP_IF,              0xF5, "jmp_if",              IM_NONE, "", 0)

enum {
#define X(name, code, text, imm, sig, align) OP_##name = code,
    TW_OPCODES(X)
#undef X
    OP_FC_BASE = 0xE0,
    OP_COUNT = 256,
};

typedef struct {
    const char *name;
    const char *sig;
    unsigned char imm;
    unsigned char align;
    unsigned char known;
} OpInfo;

extern const OpInfo tw_ops[OP_COUNT];

#endif
