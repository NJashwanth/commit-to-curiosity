# Day 037: tiny-gc

**Date:** 2026-12-15

## What it does

tiny-gc is four garbage collectors in C under a small Scheme interpreter, so the same programs can run on each and be compared:

- **marksweep:** mark from the roots, sweep into size-class free lists. Nothing moves.
- **copy:** Cheney's semispace collector. Copies the live objects to the other half and leaves the dead ones behind.
- **compact:** mark-compact that slides live objects to the bottom of the heap, using a mark bitmap and popcount to work out where each object goes.
- **gen:** a generational collector. A bump-allocated nursery, a write barrier with a remembered set, survivors promoted by copying, and major collections done by the compactor.

The Scheme has closures, tail calls, `call/cc`, `apply`, rest arguments, strings, vectors and a small library, enough for real test programs. Seven example programs print exactly what Guile 3.0 prints for them under all four collectors. A verifier checks the whole heap after a collection, and each collector can be built with a planted bug to show that the checks catch it.

```
$ ./tgc compare examples/binary-trees.scm
collector    time s     gc s    gcs  max pause     copied     traced peak live
marksweep     4.594    1.408     81    22.72ms      0.0MB     72.7MB     1.5MB
copy          2.071    0.083    164     2.57ms    145.8MB      0.0MB     1.5MB
compact       4.713    2.531     81    36.14ms     12.7MB     71.9MB     1.5MB
gen           1.998    0.051    635    16.76ms     31.9MB      0.8MB     0.8MB
all four collectors printed the same output
```

## Why I built it

Every language I use has a garbage collector, and I only knew the names: generations, write barriers, compaction, stop the world. I wanted to write each kind myself, run them on the same programs and see where the textbook trade-offs actually show up.

## Tech used

- C11, standard library only (gcc, `-std=gnu11`)
- gcov for coverage (36 unit tests, 46,897 checks, 97.7% line coverage)
- Guile 3.0 as the output oracle for the example programs

## How to run

```bash
cd day-037-tiny-gc
make                      # builds ./tgc
make test                 # unit tests
make check                # unit tests and command line tests
make oracle               # every example under every collector against Guile's output
tests/coverage.sh         # line coverage
python3 bench/run.py      # rewrites bench/results.md, about 11 minutes

./tgc run examples/nqueens.scm
./tgc run --gc copy --heap 4M -e "(display (map (lambda (x) (* x x)) (iota 10)))"
./tgc run --stats --gc gen examples/cache.scm
./tgc run --gc gen --stress 100 --verify --poison examples/cycles.scm
./tgc compare examples/sort.scm
./tgc census examples/cycles.scm
./tgc minheap examples/nqueens.scm
./tgc bugs --heap 2M examples/cycles.scm
```

Collectors are `ms` (or `marksweep`), `copy`, `compact` and `gen` (the default). The heap defaults to 64 MiB.

## How tiny-gc works

### 1. Values and objects

A value is one 64-bit word. If the low bit is 1 it is a fixnum. If the low three bits are 000 it is a pointer to an object. Other low bits mark `()`, `#t`, `#f` and the other constants, and primitive procedures.

Every object starts with a header word: 8 bits of type, 8 bits of flags (the mark bit, and the remembered bit for the generational collector) and the payload size in words. Every payload word of every type is a value, except a string's bytes. So a collector can scan any object without knowing what it is, and the heap can be walked from start to end by reading headers. Pairs, vectors, symbols, closures, environment frames and continuation frames all have that one layout.

### 2. Roots

The collector only knows about a pointer if it can find it. The roots are:

- global slots registered with `gc_root`, such as the symbol table and the global variables,
- arrays registered with `gc_root_array`, such as the arguments of the primitive being called,
- a shadow stack: C code pushes the address of each local that holds a heap value before it allocates (`GC_PUSH`) and pops it afterwards.

Collectors that move objects update the roots in place, so no C code holds a stale pointer. This is what precise collection costs: every allocation in C is a point where anything unrooted can move. The interpreter keeps that cost low by keeping its state in a handful of rooted registers.

### 3. The interpreter

The compiler turns each form into a tree of C structs with every variable resolved to a lexical address (how many frames up, which slot), and it allocates nothing on the heap. The evaluator is a CEK machine: the environment is a chain of heap frames and the continuation is a chain of heap frames too. So the C stack never grows, a recursion 200,000 deep only uses heap, and `call/cc` just captures the current continuation pointer. Re-entering it works because continuation frames are never changed after they are made.

Each step allocates small, short-lived frames, so most of what the interpreter allocates dies at once. That is the pattern generational collection is built for.

### 4. Mark-sweep

Marking sets the header's mark bit and uses an explicit stack, so a million-element list costs no C stack. The sweep walks the arena once, merges each run of dead and free memory into one free chunk and rebuilds the lists: exact lists for 2 to 32 words, and one first-fit list for anything bigger.

Nothing moves, so it fragments. `cache.scm` builds a 60,000-element list a pair at a time while the interpreter makes garbage around it, then copies it into a vector. After the collection the survivors sit about a hundred words apart across the whole heap: 60 MiB is free, but the biggest hole is 1 KiB, and the vector needs 470 KiB. The error message says exactly that. Mark-sweep needs a 96 MiB heap for a program the other three run in 5.5 to 11 MiB.

### 5. Copying

Cheney's algorithm: copy each root's object to the empty half, leave a forwarding header behind, then scan the copies left to right and copy whatever they point to. The scan pointer chasing the free pointer is the whole work queue, so it needs no stack and no recursion. Work is proportional to live data only, and dead objects cost nothing, which is why it collects binary-trees 20 times faster than mark-sweep. The price is half the heap sitting empty, so it needs about twice the memory of the others.

### 6. Mark-compact with a bitmap

Marking sets one bit for every word of each live object. Then:

1. For each 64-word block, count the live words in all the blocks before it (a prefix sum).
2. The new address of a live object at word p is the bottom of the heap, plus the count for its block, plus the popcount of the bits below p in its own block.
3. Rewrite every root and every pointer field with that formula.
4. Slide each object down to its new address in address order.

So it needs no forwarding pointers inside objects and keeps objects in their original order. The cost is visible in the results: the walk is over the whole heap, not just live data, so its pauses are the longest of the four (70 to 90 ms in a 128 MiB heap with only a few MiB live) and grow with heap size. But it runs in the smallest heaps.

### 7. Generational

The heap is one region: the old generation grows up from the bottom and the nursery sits at the top. New objects are bump-allocated in the nursery, which costs a pointer compare and an add.

When the nursery fills, a minor collection copies its survivors to the end of the old generation with Cheney's algorithm. Its roots are the real roots plus the remembered set: every old object that might point into the nursery. The write barrier (`gc_write`) finds those. Storing a young pointer into an old object sets the object's remembered bit and adds it to the set once. Survivors are promoted at their first collection, so after a minor collection there are no young objects and the set starts empty.

When the old generation can no longer take a full nursery of survivors, a major collection runs the bitmap compactor over both generations. If live data then reaches into the nursery's space, the nursery shrinks for a while instead of failing. Objects bigger than a quarter of the nursery are allocated straight into the old generation and remembered.

### 8. Checking it all

- **Verifier:** after a collection it walks every space, checks every header, checks that every pointer from a root or a field lands on the start of a live object, checks that no mark bit is left set, and for gen checks that every old object pointing at a young one is remembered.
- **Stress mode:** `--stress N` collects every N allocations, and every seventh of those is a full collection, so code that forgot a root fails quickly.
- **Poison:** `--poison` fills freed memory with `0xdeadbeef`, so a dangling pointer gives a wrong answer or a crash instead of quietly reading old data.
- **Planted bugs:** a write barrier that does nothing, a shadow stack the collector skips, a copier that never leaves forwarding pointers, and a sweep that leaves mark bits set. `tgc bugs` builds each one in and runs a program twice.

## Results

From `bench/results.md` (best of three runs; the numbers vary by machine, the ratios do not much):

| | marksweep | copy | compact | gen |
|---|---:|---:|---:|---:|
| binary-trees, run s (128 MiB) | 4.76 | 2.76 | 5.32 | 2.60 |
| binary-trees, gc s | 1.34 | 0.06 | 2.52 | 0.04 |
| binary-trees, max pause ms | 38.0 | 3.8 | 69.7 | 1.2 |
| smallest heap, binary-trees | 1616 KiB | 3200 KiB | 1600 KiB | 1648 KiB |
| smallest heap, cache | 96 MiB | 11 MiB | 5.5 MiB | 6.3 MiB |

- **Generations win when most objects die young.** gen spends 0.04 s collecting binary-trees against 1.3 s for mark-sweep and 2.5 s for mark-compact, because each minor collection only touches the few survivors in the nursery.
- **Copying is fast but needs double the memory.** It never runs in less than about twice what compact needs, and just above that it thrashes: binary-trees takes 12.2 s in a 3.2 MiB heap and 2.9 s in a 9.6 MiB one.
- **gen keeps working in a small heap.** At 1.5 times the smallest heap any collector managed, gen ran binary-trees in 3.0 s, mark-sweep in 8.3 s and compact in 7.7 s, and copy could not run at all.
- **The nursery size matters.** Between 1 and 16 MiB it barely changes the run time. Half the heap is too much: there is no room left to promote into, so 157 of 158 collections are major ones and gc time goes from 0.03 s to 2.4 s.
- **Mark-sweep fragments.** See section 4: 60 MiB free and no hole big enough for a 470 KiB vector.
- **The verifier catches every planted bug.** Without it, the missing write barrier and the leftover mark bits ran nqueens to the right answer and went unnoticed. With `--verify --stress 50`, all five are caught: three by the verifier and two as crashes.

## What I learned

- Precise collection is mostly about roots. The collectors were the easy part; making the interpreter safe at every allocation was where the bugs were, and stress mode with the verifier found every one of them within a few collections.
- A CEK machine with heap continuations makes deep recursion and `call/cc` almost free and turns all of the interpreter's state into a few rooted registers, which suits a moving collector well.
- Cheney's algorithm is beautifully small: the to-space itself is the work queue.
- Sliding compaction with a bitmap and popcount needs no extra word per object, but its cost follows the heap size, not the live data.
- The weak generational hypothesis is real: binary-trees allocates 5 GiB and gen promotes only 24 MiB of it, so its collections cost almost nothing.
- Non-moving collectors can fail with most of the heap free. That one result explains why most production runtimes move objects.
- A missing write barrier gives right answers most of the time. Without a verifier I would have shipped it.

## Ideas to extend

- Incremental or concurrent marking with a tri-color invariant and a snapshot-at-the-beginning barrier
- A separate large-object space for mark-sweep so big vectors stop failing on fragmentation
- Immix-style line and block allocation (mark-region)
- Aging in the nursery instead of promoting at the first collection
- Weak references and finalizers, then ephemerons
- Card marking instead of a remembered set, and a comparison of the barrier costs

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
