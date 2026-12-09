/* An interpreter inside the interpreter: brainfuck with precomputed jumps. */
#include "env.h"

static const char hello[] =
    "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++.";
/* prints the squares 0..10000, by Daniel B Cristofani */
static const char squares[] =
    "++++[>+++++<-]>[<+++++>-]+<+[>[>+>+<<-]++>>[<<+>>-]>>>[-]++>[-]+>>>+[[-]++++++>>>]<<<[[<++++++++<++>>-]+<.<"
    "[>----<-]<]<<[>>>>>[>>>[-]+++++++++<[>-<-]+++++++++>[-[<->-]+[<<<]]<[>+<-]>]<<-]<<-]";

static unsigned char tape[30000];
static int jump[512];

NOINLINE static int run(const char *prog) {
    int n = str_len(prog), stack[64], sp = 0, steps = 0;
    for (int i = 0; i < n; i++) {
        if (prog[i] == '[') stack[sp++] = i;
        else if (prog[i] == ']') { int j = stack[--sp]; jump[i] = j; jump[j] = i; }
    }
    for (int i = 0; i < 30000; i++) tape[i] = 0;
    unsigned char *p = tape;
    for (int pc = 0; pc < n; pc++, steps++) {
        switch (prog[pc]) {
        case '>': p++; break;
        case '<': p--; break;
        case '+': (*p)++; break;
        case '-': (*p)--; break;
        case '.': put_char(*p); break;
        case '[': if (!*p) pc = jump[pc]; break;
        case ']': if (*p) pc = jump[pc]; break;
        }
    }
    return steps;
}

EXPORT("_start") void start(void) {
    run(hello);
    int steps = run(squares);
    print("brainfuck steps for squares: ");
    print_i32(steps);
    put_char('\n');
}
