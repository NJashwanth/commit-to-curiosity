CC      ?= cc
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wextra -Wshadow -ffp-contract=off -fno-strict-aliasing
LDLIBS  := -lm

LIB_SRC  := $(filter-out src/main.c, $(wildcard src/*.c))
HEADERS  := $(wildcard src/*.h)
TEST_SRC := $(wildcard tests/*.c)

.PHONY: all test coverage clean examples fuzz bench

all: twasm

twasm: $(LIB_SRC) $(wildcard src/main.c) $(HEADERS)
	@if [ -f src/main.c ]; then $(CC) $(CFLAGS) -o $@ $(LIB_SRC) src/main.c $(LDLIBS); \
	 else echo "twasm: no CLI yet"; fi

build/test_runner: $(LIB_SRC) $(TEST_SRC) $(HEADERS) $(wildcard tests/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(LIB_SRC) $(TEST_SRC) $(LDLIBS)

test: build/test_runner
	./build/test_runner

coverage:
	./tests/coverage.sh

clean:
	rm -rf build twasm

# Needs clang with the wasm32 target; the .wasm files are committed.
examples:
	./examples/build.sh

# Needs Node 18 or newer.
fuzz: twasm
	node oracle/fuzz.mjs --modules 2000

bench: twasm
	python3 bench/bench.py
