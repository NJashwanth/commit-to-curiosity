# Day 033: tiny-crdt

**Date:** 2026-12-12

## What it does

Conflict-free replicated data types written from scratch in TypeScript: the data structures behind collaborative editors and local-first apps, where every replica edits its own copy offline and all copies still end up the same once they sync, with no server deciding who wins.

It has two families. The state-based ones (counters, registers, an add-wins set, a map) merge whole states. The operation-based ones are three text CRDTs: **RGA**, **Logoot** and **Fugue**, all on the same block list so they can replay a few hundred thousand keystrokes quickly. Real **Yjs** sits behind the same interface as an independent reference.

Around them sit the tools to find out whether they are right and how they differ: property tests of the lattice laws, a causal broadcast layer with vector clocks, a seeded network simulator that drops, duplicates, delays and partitions messages while it checks strong eventual consistency, an interleaving experiment, and a 260,000-keystroke editing trace.

In 20 hostile runs per algorithm (about 24,000 edits and 160,000 messages, 17% of them lost, 79 partitions), all four text CRDTs converged and no two replicas that had seen the same ops ever showed different text. Without causal delivery, RGA and Fugue crash, Logoot silently diverges and only Yjs, which buffers on its own, copes. On concurrent typing, RGA shuffles backward typing into `[HhGgFfEeDdCcBbAa]`, Logoot shuffles even forward typing, and Fugue keeps every run whole, matching real Yjs character for character in every scenario.

## Why I built it

Google Docs works because a server puts every keystroke in one order. The local-first apps I keep reading about promise something harder: edit offline on two devices and merge later, with no central order at all. I wanted to know what actually makes that work, why there are so many competing algorithms, and what "interleaving" means when the papers say an algorithm has it.

## Tech used

- TypeScript 5.9 on Node 22, run directly with Node's type stripping (no build step)
- vitest and `@vitest/coverage-v8` for tests and coverage
- fast-check for property tests
- Yjs 13.6 as an independent reference, used only in the comparisons

## How to run

```bash
cd day-033-tiny-crdt
npm install

node src/cli.ts demo                     # two people edit "Hello world" offline, then sync
node src/cli.ts interleave               # do concurrent runs of typing stay in one piece?
node src/cli.ts sim --seeds 20           # hostile network, all four algorithms
node src/cli.ts sim --seeds 20 --no-causal
node src/cli.ts state                    # PN counter and OR-Set gossip with lost states
node src/cli.ts trace                    # replay a 260k-keystroke trace
node src/cli.ts trace --file paper.json  # or a real trace (josephg or automerge-perf format)

npm test
npm run test:cov                         # fails under 85% coverage
npm run typecheck
```

`sim` also takes `--algo` (`RGA`, `Logoot`, `Fugue`, `Yjs`, a comma list or `all`), `--ticks`, `--replicas`, `--drop` and `--dup`. `trace` takes `--keystrokes`, `--seed` and `--algo`.

The library is small:

```ts
import { Fugue } from "./src/seq/fugue.ts";
import { ORSet } from "./src/state.ts";

const alice = new Fugue("alice");
const bob = new Fugue("bob");
const op = alice.insertChar(0, "h"); // apply locally, get an op to send
bob.apply(op);                        // remote ops must arrive in causal order

const s = new ORSet();
s.add("alice", "milk");
otherReplica.merge(s);                // state-based: merge in any order, any number of times
```

## Layout

```
src/clock.ts          dots, Lamport stamps, vector clocks
src/prng.ts           seeded mulberry32
src/state.ts          G/PN counters, LWW and multi-value registers, OR-Set, LWW map
src/seq/blocklist.ts  ordered blocks with visible counts
src/seq/rga.ts        RGA
src/seq/logoot.ts     Logoot and its identifier allocation
src/seq/fugue.ts      Fugue
src/seq/yjs-doc.ts    Yjs behind the same interface
src/net/causal.ts     causal broadcast
src/net/sim.ts        network simulator and state gossip test
src/interleave.ts     the interleaving experiment
src/trace.ts          trace synthesis, loading and replay
src/cli.ts            tcrdt
```

## How tiny-crdt works

### Two ways to agree

A CRDT is a data type designed so that concurrent updates never conflict. There are two classic designs.

**State-based** replicas send each other their whole state, and `merge` combines two states. If merge is commutative, associative and idempotent (a join in a semilattice), it does not matter in which order states arrive, how they are grouped or how many times the same one shows up. Any network that eventually delivers something works, lost and duplicated messages included. The tests check those three laws with random scripts for every type.

- **GCounter** keeps one slot per replica and merges by taking the max of each slot. The value is the sum.
- **PNCounter** is two GCounters, one for increments and one for decrements.
- **LWWRegister** keeps the write with the greatest Lamport stamp, using the replica id to break ties.
- **MVRegister** keeps a vector clock with each value. A write replaces everything it has seen; concurrent writes are all kept, so the reader sees `["red", "blue"]` and can resolve it.
- **ORSet** is the optimized add-wins observed-remove set. Each add gets a fresh dot (replica, counter). A remove deletes the dots it has seen, and a causal context remembers every dot ever seen so a stale copy cannot bring a removed element back. An add concurrent with a remove has a dot the remover never saw, so it survives. With whole-state merges the context stays contiguous per replica, so a version vector holds it.
- **LWWMap** is a map of LWW registers, with deletes as tombstone writes.

**Operation-based** replicas send small ops instead (insert this character here, delete that one). Ops are much smaller than states, but they need a delivery layer that hands every op to every replica exactly once and in causal order.

### Causal broadcast

`CausalReplica` stamps each message with its sender's sequence number and the vector clock it was sent with. A receiver holds a message until it has delivered the sender's previous message and everything the sender had seen, then delivers it exactly once. Duplicates and messages already delivered are dropped. Each replica keeps a log, so anti-entropy can answer "here is my vector clock, what am I missing?".

### Text: the hard case

A shared text is a sequence, and positions shift under concurrent edits. If Alice inserts at index 5 while Bob deletes index 2, Alice's 5 means something else on Bob's copy. Every sequence CRDT fixes this the same way at heart: give every character a unique, immutable identity and order the identities so all replicas agree. The three algorithms differ in how they order them.

**RGA** gives each character a Lamport stamp and the stamp of the character it was inserted after. In the list, later siblings come first. A remote insert finds its reference, then skips every following item with a greater stamp. Those all belong to subtrees of later siblings, because a character always has a bigger stamp than the one it was inserted after. Deletes leave tombstones, because a later insert might still refer to a deleted character.

**Logoot** gives each character a position from a dense total order: a list of (digit, site, counter) levels compared like dictionary words. Inserting between two characters means allocating a fresh position between theirs; when a level has no free digit, the allocator copies the lower neighbour's level and goes one level deeper. (One corner needs care: when the lower neighbour has ended and the upper one has digit 1, a zero level with an empty site fits under it.) Digits are picked at random within 16 of the lower neighbour, Logoot's boundary strategy, which keeps positions short for left-to-right typing. There is no reference to resolve, so deletes remove the character entirely and Logoot keeps no tombstones.

**Fugue** (Weidner and Kleppmann, 2023) puts characters in a tree: each one is a left or right child of another, and the text is an in-order walk (left children, the node, right children, siblings sorted by id). A new character becomes a right child of the character to its left, unless that one already has right children; then it becomes a left child of the next character in the walk, which never has left children at that moment. A remote insert finds its place in the block list from the tree: right after the parent, after the last node of the previous sibling's subtree, or before the first node of the next sibling's subtree. `check()` walks the tree and confirms the list matches it exactly.

### The block list

All three keep their characters, tombstones included, in one ordered list split into blocks of up to 512. Each block counts its visible items, so "the 40,000th visible character" skips whole blocks, and each item points at its block, so "where is this character" is a lookup plus a scan of one block. Blocks split when they fill up. It is far simpler than a B-tree or a rope and fast enough to replay 260,000 keystrokes in well under a second.

### Interleaving

Two people type at the same spot without seeing each other. Alice types `abcdefgh`, Bob types `ABCDEFGH`. Any order of the 16 characters is a correct CRDT result, but only `abcdefghABCDEFGH` or `ABCDEFGHabcdefgh` is a useful one. An algorithm that shuffles them is said to interleave, and the experiment counts how many runs the writers' text ends up in.

- **RGA** keeps forward runs together, because each character is inserted after the previous one. Backward typing (each key goes before the last, like typing with the cursor moved left each time) makes every character a sibling of the same reference, ordered only by stamp, so the two runs zip together.
- **Logoot** shuffles in every direction, because both writers draw their digits at random from the same gap.
- **Fugue** puts each writer's run in its own subtree, so the walk visits one whole run and then the other.
- **Yjs**, an independent implementation of a different algorithm (YATA), produced exactly the same text as Fugue in every scenario here.

### The network simulator

`simulate` runs four replicas for 2,000 ticks. Each tick some replica may edit at random, and its op goes to every peer through a network that drops 10%, duplicates 5%, delays each copy by 1 to 30 ticks (so messages arrive out of order) and now and then splits the replicas into two sides for 200 ticks. Every 25 ticks a random connected pair runs anti-entropy and resends what the other is missing. Every 10 ticks it checks strong eventual consistency: any two replicas that have delivered exactly the same set of ops must show the same text. At the end it heals the network, turns off loss and runs anti-entropy until nothing is in flight, then requires all replicas to agree.

With `--no-causal`, ops go straight to the CRDT in arrival order. RGA and Fugue throw on an insert whose reference has not arrived. Logoot accepts everything, and that is worse: a delete that arrives before its insert is ignored, the insert then lands, and that replica keeps a character everyone else deleted.

`simulateState` runs the same kind of network for the state-based types: replicas gossip a PN counter and an OR-Set, 30% of states are lost and the rest arrive late and out of order, and nothing is buffered.

### Editing traces

A trace is a list of keystrokes `[position, deleteCount, inserted text]`. The well-known one is the automerge-perf trace of a LaTeX paper being written (260k edits). GitHub and the CDNs that mirror it were not reachable from this environment, so `synthTrace` makes a seeded stand-in with the same shape: someone typing prose, with typos fixed by backspace, jumps back to add a thought, selections deleted one key at a time, and pastes. Seed 1 has 260,000 edits (83,527 deletes, 184,518 inserted characters) and ends at 100,991 characters, close to the paper trace's 182k inserts, 77k deletes and 104k final characters. `--file` loads the real trace in josephg's editing-traces JSON or automerge-perf's format when you have it.

`replay` types the whole trace on one replica, recording ops, then applies every op on a second replica as remote ops. Both must end with exactly the trace's final text.

## Results

All numbers are from the commands above on a shared cloud machine, so timings are rough.

### Concurrent typing (`interleave`, 8 characters each, mean runs over 20 seeds)

| Scenario | ideal | RGA | Logoot | Fugue | Yjs |
|----------|------:|----:|-------:|------:|----:|
| forward, two writers | 2 | 2.0 | 4.5 | 2.0 | 2.0 |
| backward, two writers | 2 | **16.0** | 9.8 | 2.0 | 2.0 |
| one forward, one backward | 2 | 2.0 | 3.9 | 2.0 | 2.0 |
| forward, three writers | 3 | 3.0 | 7.9 | 3.0 | 3.0 |

16 is the worst possible: RGA gives `[HhGgFfEeDdCcBbAa]` for backward typing, Logoot gives things like `[abAcdefghBCDEFGH]` for forward typing, and Fugue and Yjs give `[hgfedcbaHGFEDCBA]`.

### Hostile network (`sim --seeds 20`)

| | converged | crashed | SEC broken |
|--|--:|--:|--:|
| RGA, causal | 20/20 | 0 | 0 of 196 checks |
| Logoot, causal | 20/20 | 0 | 0 of 196 |
| Fugue, causal | 20/20 | 0 | 0 of 196 |
| Yjs, causal | 20/20 | 0 | 0 of 196 |
| RGA, no causal | 0/20 | 20 | |
| Logoot, no causal | 0/20 | 0 | **121 of 197** |
| Fugue, no causal | 0/20 | 20 | |
| Yjs, no causal | 20/20 | 0 | 0 of 197 |

With causal delivery the 20 runs held 23,875 edits and 160,506 messages, 27,498 of them dropped, across 79 partitions; one replica held up to 246 early messages back at once. The state-based gossip test converged in 20 of 20 runs with the PN counter exactly equal to the true total every time.

### Trace replay (`trace`, 260,000 keystrokes)

| | local | remote | items kept | notes |
|--|--:|--:|--:|--|
| RGA | 618 ms (434k ops/s) | 216 ms (1.24M ops/s) | 184,518 | |
| Logoot | 872 ms (307k ops/s) | 539 ms (498k ops/s) | 100,991 | mean position 4.98 levels |
| Fugue | 705 ms (380k ops/s) | 214 ms (1.25M ops/s) | 184,518 | tree depth 4,033 |
| Yjs | 3,746 ms (72k ops/s) | 3,100 ms (86k ops/s) | 184,518 | snapshot 266 KiB |

Every replica of every algorithm ended with the exact final text. The Yjs times include encoding every keystroke as its own update and decoding it on the other side, which is the op-by-op path these tests use; Yjs is much faster when it batches edits into one transaction, which is how editors use it. Its 266 KiB snapshot for 184,518 characters, tombstones included, is a reminder of how good its run-length encoding is.

### Tests

75 tests (vitest and fast-check) at 99.5% statement, 97.4% branch and 100% line coverage. They cover the join laws for all six state-based types, string-model property tests for every text CRDT, three-replica convergence over 40 seeds, Logoot allocation corner cases, a check that Fugue's list always equals its tree walk, the interleaving results, the simulator with and without causal delivery, trace loading and the CLI.

## What I learned

- Every text CRDT is the same idea with different ordering rules: give each character a permanent identity, then agree on an order of identities. Index positions are only a view.
- The guarantee that matters is precise: replicas that have seen the same set of updates are in the same state. The simulator checks exactly that, every 10 ticks, and that is what broke for Logoot without causal delivery.
- Op-based CRDTs move the hard part into the network layer. Causal delivery is not a detail; without it RGA and Fugue cannot even apply an op, and Logoot quietly gets a different answer.
- Convergence is not the same as a good result. All four converge on `",wonderful world!!"` in the demo (Bob deleted "Hello " while Alice added a comma after it), and RGA converges on a fully interleaved mess. Fugue's whole contribution is about which convergent answer you get.
- Tombstones are the price of referring to deleted characters. Logoot avoids them, and pays with growing identifiers, interleaving and fragility without causal order.
- A plain block list with counts was enough for 260k edits. Most of the speed came from never walking the document to find an index.

## Ideas to extend

- A browser playground with two editors side by side and an "offline" switch, using Fugue under a textarea
- Run-length encoding of consecutive characters (the trick behind Yjs's and diamond-types' speed and small size) and a binary format to compare with Yjs's 266 KiB
- FugueMax and the right-origin variant, and a tree-based list for Fugue's remote lookups
- Delta-state CRDTs, so state-based replicas send only what changed
- Tombstone collection once every replica has seen a delete
- Rich text (Peritext-style marks) and a JSON CRDT of nested maps and lists
- Replay the real automerge-perf and josephg traces when they are reachable

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
