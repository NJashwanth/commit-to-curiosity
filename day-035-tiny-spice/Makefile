CXX      ?= g++
CXXFLAGS ?= -O2 -g
CXXFLAGS += -std=c++20 -Wall -Wextra -Wshadow -Isrc

LIB_SRC  := $(filter-out src/main.cpp, $(wildcard src/*.cpp))
HEADERS  := $(wildcard src/*.hpp)
TEST_SRC := $(wildcard tests/*.cpp)

.PHONY: all test coverage clean oracle bench

all: tspice

tspice: $(LIB_SRC) $(wildcard src/main.cpp) $(HEADERS)
	@if [ -f src/main.cpp ]; then $(CXX) $(CXXFLAGS) -o $@ $(LIB_SRC) src/main.cpp; \
	 else echo "tspice: no CLI yet"; fi

build/test_runner: $(LIB_SRC) $(TEST_SRC) $(HEADERS) tests/test.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $(LIB_SRC) $(TEST_SRC)

test: build/test_runner
	./build/test_runner

coverage:
	./tests/coverage.sh

clean:
	rm -rf build tspice

# Needs ngspice on the PATH.
oracle: tspice
	python3 oracle/compare.py

bench: tspice
	./tspice bench
