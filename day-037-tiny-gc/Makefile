CC      ?= cc
CFLAGS  ?= -O2 -g
CFLAGS  += -std=gnu11 -Wall -Wextra -Wshadow -fno-strict-aliasing
LDLIBS  := -lm

LIB_SRC  := $(filter-out src/main.c, $(wildcard src/*.c))
HEADERS  := $(wildcard src/*.h)
TEST_SRC := $(wildcard tests/*.c)

.PHONY: all test check oracle coverage clean

all: tgc

tgc: $(LIB_SRC) $(wildcard src/main.c) $(HEADERS)
	@if [ -f src/main.c ]; then $(CC) $(CFLAGS) -o $@ $(LIB_SRC) src/main.c $(LDLIBS); \
	 else echo "tgc: no CLI yet"; fi

build/test_runner: $(LIB_SRC) $(TEST_SRC) $(HEADERS) $(wildcard tests/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(LIB_SRC) $(TEST_SRC) $(LDLIBS)

test: build/test_runner
	./build/test_runner

check: test tgc
	tests/cli.sh

oracle: tgc
	oracle/run.sh --stress

coverage:
	./tests/coverage.sh

clean:
	rm -rf build tgc
