#ifndef TW_CLI_H
#define TW_CLI_H
#include <stdio.h>
#include "runtime.h"

/* Runs the twasm command line with explicit streams; returns the exit code. */
int cli_main(int argc, char **argv, FILE *in, FILE *out, FILE *err);
/* A short stable name for a trap kind, such as "div_zero". */
const char *trap_short_name(TrapKind k);
#endif
