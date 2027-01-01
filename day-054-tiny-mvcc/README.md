# Day 054: tiny-mvcc

**Date:** 2027-01-01

## What it does

An in-memory transactional key-value store written from scratch in Rust, with multi-version concurrency control and three isolation levels: Read Committed, Snapshot Isolation, and Serializable Snapshot Isolation (SSI). The SSI part is a port of the algorithm PostgreSQL has shipped since 9.1 (Cahill, Röhm and Fekete, SIGMOD 2008, as refined by Ports and Grittner, VLDB 2012), taken rule by rule from PostgreSQL's `predicate.c`.

To check it against the real thing, a small SQL layer runs **PostgreSQL's own isolation test specs, unchanged**, and the runner prints exactly what PostgreSQL's `isolationtester` prints. On 13 ported specs, all **428 of 428 permutations are byte-identical to PostgreSQL's expected output files**, including all 132 serialization failures, each at the same step.

Around it: an Adya-style cycle checker over every recorded history (G0, G1a, G1c, G-single, G2), a multithreaded stress mode that measures throughput, abort rates and SSI's false positive rate, and step-by-step demos of the classic anomalies.

```
$ tiny-mvcc demo write-skew --level si
write-skew at SI
  T1 reads oncall/alice = on
  T1 reads oncall/bob = on
  T1 writes oncall/alice = off
  T2 reads oncall/alice = on
  T2 reads oncall/bob = on
  T2 writes oncall/bob = off
  T1 commits
  T2 commits
  final: alice=off bob=off -> 0 doctor(s) on call
checker: 4 txns, edges ww=2 wr=4 rw=2; G0=0 G1a=0 G1c=0 G-single=0 G2=1
  G2 cycle: T1 -> T2 -> T1

$ tiny-mvcc demo write-skew --level ssi
  ...
  T1 commits
  T2 commit: ERROR could not serialize access due to read/write dependencies among transactions
  final: alice=off bob=on -> 1 doctor(s) on call
checker: 3 txns, edges ww=1 wr=3 rw=0; G0=0 G1a=0 G1c=0 G-single=0 G2=0
  serializable: the committed transactions have an equivalent serial order

$ tiny-mvcc pg-isolation specs/
...
428 of 428 permutations match PostgreSQL; 13 of 13 files byte-identical; 1 non-serializable histories
```

## Why I built it

Snapshot isolation is what most databases give you when you ask for "repeatable read", and it feels serializable: every transaction sees one consistent snapshot, and two writers of the same row can't both commit. But it still allows write skew: two doctors both check that the other is on call, and both go off. Making snapshot isolation truly serializable without going back to two-phase locking was an open problem until Cahill's 2008 paper, and PostgreSQL is the one major database that shipped it. I wanted to understand the "dangerous structure" trick well enough to build it, and then find out whether I had really built PostgreSQL's version by running PostgreSQL's own test suite against it.

## Tech used

- Rust 1.100 (2021 edition), standard library only (no dependencies at all)
- `proptest` 1 for property tests (dev-dependency only)
- PostgreSQL's isolation test suite at commit `8a892d6c` (13 `.spec` files and their expected `.out` files, in `specs/`, under the PostgreSQL License)
- cargo-llvm-cov 0.9.4 for coverage

## How to run

```bash
cargo run --release -- demo write-skew --level si      # both doctors go off call: anomaly allowed
cargo run --release -- demo write-skew --level ssi     # one transaction aborts with a serialization failure
cargo run --release -- demo all                        # 5 anomalies x 3 levels
cargo run --release -- pg-isolation specs/             # replay the ported PostgreSQL isolation specs
cargo run --release -- pg-isolation specs/ --verbose --seq-scans-only   # ablation: no index scans
cargo run --release -- stress --threads 8 --txns 200000 --level ssi --check
cargo run --release -- stress --threads 8 --txns 200000 --check         # every workload at every level

cargo test --release                                   # 81 tests
cargo llvm-cov --summary-only                          # 97.7% line coverage
```

## How MVCC and SSI work

### Versions and snapshots

Every key holds a chain of versions. A committed version carries the commit timestamp of the transaction that wrote it (`begin`, PostgreSQL's xmin) and of the one that replaced it (`end`, xmax). Uncommitted writes sit in a small pending list on the chain.

```
key "oncall/alice"
  committed: [ T7  begin=3  end=9  "on"  ] -> [ T12 begin=9 end=inf "off" ]
  pending:   [ T15 "on" ]

snapshot 5 sees "on"    snapshot 9 sees "off"    T15 sees its own "on"
```

A snapshot is just the clock: the last commit timestamp it can see. A commit takes the commit lock, stamps all of its pending writes with `clock + 1`, and only then advances the clock, so a snapshot never sees half a transaction. Read Committed takes a fresh snapshot for every read; Snapshot Isolation and Serializable take one at begin.

- **First committer wins.** Under SI and SSI, writing a key whose newest version committed after your snapshot fails at once ("could not serialize access due to concurrent update"), and commit re-checks every written key under the commit lock, so of two concurrent writers of a key only the first to commit survives. Read Committed has no such check, so it loses updates.
- **Vacuum.** The horizon is the oldest snapshot of any running transaction. A version that ended at or before it can never be read again and is removed; a key whose only version left is a tombstone everyone can see is dropped.
- **Storage** is 16 shards of `BTreeMap<key, chain>` behind `RwLock`s, so point operations on different keys rarely contend; range scans visit every shard and merge.

### Why snapshot isolation is not serializable

Snapshot isolation stops ww conflicts, so the only cycles it lets through run through rw-antidependencies: "T1 read a version that T2 then replaced". Fekete and colleagues proved that every SI anomaly contains two consecutive rw edges between concurrent transactions, a **dangerous structure**:

```
        rw             rw
 T_in ------> T_pivot ------> T_out       (and T_out commits first)

 write skew:  T1 reads bob,  T2 writes bob      T1 --rw--> T2
              T2 reads alice, T1 writes alice    T2 --rw--> T1
              (T_in = T_out = T1, T_pivot = T2)
```

SSI does not look for cycles. It records every rw edge as it appears and aborts a transaction as soon as one of these structures could complete. That costs some false positives (a dangerous structure is necessary for an anomaly, not sufficient), but it never blocks and never needs the whole graph.

### Finding the rw edges

- **Reader finds the writer.** When a serializable read meets a version it cannot see (a newer one, or a pending one), the reader has an rw edge to that writer (PostgreSQL's `CheckForSerializableConflictOut`). Which versions a read examines follows PostgreSQL's heap access: an index lookup checks the visible version's successor, a sequential scan checks every version.
- **Writer finds the readers.** Reads leave SIREAD locks, which never block anyone. A write looks up the locks on its key and gets an rw edge from every concurrent holder (`CheckForSerializableConflictIn`). There are key locks and three kinds of range lock, matching PostgreSQL's targets:

```
 lock            from                          conflicts with
 Key(k)          reading k                     any write to k
 Predicate[a,b)  range scan / sequential scan  any write in range (phantoms too)
 Gap[a,b)        an index scan (btree page)    inserts of new keys only
 Keys[a,b)       >2 key locks in one "table"   updates and deletes, not inserts
                 promoted (a heap page lock)
```

Promotion works like PostgreSQL's `max_pred_locks_per_page = 2`: the third key lock in a table becomes one `Keys` lock on the table, and too many range locks become one `Predicate` lock.

### Deciding who dies

Each time an edge is added, `OnConflict_CheckForSerializationFailure` checks whether the new edge completes a dangerous structure whose T_out has already committed, using PostgreSQL's commit sequence numbers (each commit takes two, `prepare_seq` and `commit_seq`, and each snapshot remembers `last_commit_before_snapshot`):

1. the writer committed already with an out-conflict to something committed (`CONFLICT_OUT` flag),
2. the writer is a pivot whose T_out committed before the reader and writer finished, or
3. the reader is a pivot between a T_in and a committed writer.

If the transaction doing the check is the one to kill, it fails now; otherwise the victim is marked `DOOMED` and fails at its next read, write or commit. At commit, `PreCommit_CheckForSerializationFailure` looks two edges back and dooms any running pivot whose T_in is also still running. Read-only transactions get PostgreSQL's optimizations: a read-only reader can always be serialized before a writer that committed without conflicts, and once every writer that was running at its snapshot has committed harmlessly, it is **safe**: it drops its locks and stops paying for SSI. `BEGIN ... READ ONLY DEFERRABLE` waits for such a safe snapshot (and takes a new one if the old one turns out unsafe), then can never fail.

### Replaying PostgreSQL's tests

PostgreSQL's isolation specs are SQL, so tiny-mvcc has a small SQL layer: `CREATE TABLE` with primary keys, `INSERT` (with `VALUES` or `SELECT`), `UPDATE`, `DELETE`, `SELECT` with `count(*)`, `SUM`, scalar subqueries, `IN`, `IS NULL`, `ORDER BY`, typed `DATE`/`TIMESTAMP` literals and `numeric(p,s)`. Rows live under `table/<order-preserving primary key>`. It plans reads the way PostgreSQL's planner does for these tiny tables: equality or `IN` on the first primary key column is an index scan (a gap lock on the whole index, since it fits in one btree page, plus key locks on the rows returned), everything else is a sequential scan (a predicate lock on the table). The runner generates permutations in `isolationtester`'s order, prints result tables in libpq's `PQprint` format (numeric-looking columns right-aligned, dates in `Postgres, MDY` style), and handles `<waiting ...>` / `<... completed>` for the DEFERRABLE case. Every permutation also goes through the checker.

### The checker

Every transaction records its reads with the version (writer) it saw and its snapshot timestamp, and its writes. The checker orders each key's versions by commit timestamp and builds Adya's direct serialization graph (ww, wr and rw edges, with range reads counted for every key in the range, so phantoms show up), finds strongly connected components with an iterative Tarjan, and puts each one in the most specific class: **G0** (ww cycle), **G1c** (ww/wr cycle), **G-single** (exactly one rw edge, like a lost update or read skew) or **G2** (two or more rw edges, like write skew). **G1a** (reading an aborted write) is checked separately. For SSI's false positive rate it takes every transaction SSI aborted, pretends it committed at the moment it aborted (with the reads it had done, including the one that failed, and the writes it had staged), and asks whether it would have closed a cycle.

## Results

### PostgreSQL's isolation suite

```
$ tiny-mvcc pg-isolation specs/
spec                           perms     match  checker
classroom-scheduling              20        20  all serializable (identical)
predicate-lock-hot-tuple           1         1  all serializable (identical)
project-manager                   20        20  all serializable (identical)
read-only-anomaly-2                2         2  all serializable (identical)
read-only-anomaly-3                1         1  all serializable (identical)
read-only-anomaly                  1         1  1 non-serializable (identical)
receipt-report                   210       210  all serializable (identical)
referential-integrity             35        35  all serializable (identical)
simple-write-skew                  6         6  all serializable (identical)
temporal-range-integrity          20        20  all serializable (identical)
total-cash                        20        20  all serializable (identical)
two-ids                           90        90  all serializable (identical)
update-conflict-out                2         2  all serializable (identical)

428 of 428 permutations match PostgreSQL; 13 of 13 files byte-identical; 1 non-serializable histories
```

- All 428 permutations match byte for byte: the same query results, and the same 132 serialization failures at the same step (some on a read, some on a write, some at commit). The whole replay takes 35 ms.
- `read-only-anomaly` runs at REPEATABLE READ, where PostgreSQL (and tiny-mvcc) let Fekete's read-only anomaly through on purpose; the checker flags that one history as G2. Every SERIALIZABLE history is serializable.
- `read-only-anomaly-3` exercises DEFERRABLE: the reader blocks, its first snapshot turns out unsafe, and it completes with a new one after the writer commits, exactly as in PostgreSQL's output.
- Ablation: planning every read as a sequential scan (`--seq-scans-only`) still matches 426 of 428, but the two read-only-anomaly specs then fail a transaction PostgreSQL commits. Key-level locks from index scans are what let PostgreSQL avoid that false positive. Turning off lock promotion changes nothing on these small specs.
- Not ported (details in `specs/README.md`): `ri-trigger` (PL/pgSQL triggers), the `read-write-unique` specs (they need a second insert of the same key to block on the first, and tiny-mvcc never blocks writers), `multiple-row-versions` (a million-row `generate_series` load), `prepared-transactions` (two-phase commit), and the specs for GIN, GiST, hash and BRIN indexes, index-only scans and parallel query.

### Stress: 200,000 attempts per run, 8 threads

On a shared 4-core cloud machine, no retries, full history recording and checking (41 s for all 12 runs):

```
workload    level attempts  commit/s     ww%    ssi%  G-single     G2  G0+1   broken    FP%
write-skew  RC      200000    922192    0.00    0.00      6496   1801     0        0      -
write-skew  SI      200000    931410    5.58    0.00         0   2950     0        0      -
write-skew  SSI     200000     69069    5.97    1.66         0      0     0        0    5.1
bank        RC      200000    507866    0.00    0.00     14895      0     0    19769      -
bank        SI      200000    389537   32.80    0.00         0      0     0        0      -
bank        SSI     200000     28764   25.89    6.76         0      0     0        0    0.0
phantom     RC      200000    375109    0.00    0.00       796  20372     0        0      -
phantom     SI      200000    351496    3.77    0.00         0  20712     0        0      -
phantom     SSI     200000     28581    2.85    9.64         0      0     0        0    0.0
mixed       RC      200000    387180    0.00    0.00       483    576     0        0      -
mixed       SI      200000    405928    2.10    0.00         0    627     0        0      -
mixed       SSI     200000     35179    2.68    1.18         0      0     0        0   26.5
```

(`ww%` write-write aborts, `ssi%` serialization failures, G-single and G2 count non-serializable components found by the checker, `broken` counts audits that saw a wrong bank total plus final-state violations, FP% is the share of SSI aborts that would not have closed a cycle.)

- **SSI produced zero anomalies** of any class on all four workloads, 800,000 attempts in all. SI shows only G2 (2,950 write skews, 20,712 overbooked-room phantoms) and never G-single, exactly as Adya's theory says; Read Committed shows G-single too: 14,895 lost updates and torn reads in the bank workload, with 19,769 broken checks (audits that saw a wrong total, plus the final total).
- **False positives:** 0% on bank and phantom (every one of 13,529 and 19,273 SSI aborts prevented a real cycle), 5.1% on write skew, 26.5% on the random mixed workload, where many transactions end up as pivots between others that never close the loop.
- **The price:** SSI commits 11 to 14 times fewer transactions per second than SI here. That is mostly my simplification: every serializable operation takes one global SSI mutex (PostgreSQL also has one central lock for this, but partitions its lock table), and every commit does the dangerous-structure bookkeeping.
- Beyond stress: a property test runs random interleavings of up to five transactions; 100,000 cases in 9 s, all serializable under SSI and never worse than G2 under SI. It found one real bug on the way: a key inserted and then deleted by the same concurrent transaction was not reported as a conflict.

## What I learned

- SSI is a lot of small rules, and almost all of them are about commit order. Which transaction dies depends on which of three sequence-number comparisons fires, and PostgreSQL's expected outputs record every one of those decisions. Porting `predicate.c` rule by rule, including its odd-looking cases (two sequence numbers per commit, releasing your own tuple lock when you write that tuple), is what made the output match on the first full run.
- Predicate lock granularity is where the false positives live: PostgreSQL's btree page locks and tuple locks are why `read-only-anomaly-2` commits a transaction that relation locks would abort.
- A history checker is only as good as what it records. Twice the checker was wrong rather than the engine. It reported G-single cycles under SSI because a key whose delete had been vacuumed looked unborn to later readers; recording each read's snapshot timestamp fixed that. And the false positive analysis first said 74% on the phantom workload, because it left out the read that made SSI abort and the readers of keys that never got a committed version. With those in, it is 0%.
- Adya's classes line up exactly with the levels: Read Committed shows G-single, snapshot isolation only G2, SSI nothing.

## Ideas to extend

- Block on row locks like PostgreSQL (first updater waits) so the `read-write-unique` specs can be ported too.
- Partition the SSI lock table and shrink the global mutex, then measure how much of the throughput gap is mine and how much is SSI.
- PostgreSQL's summarization of old committed transactions into the SLRU, so memory stays bounded under long readers.
- Precision Locking or Cahill's later refinements, and a comparison of false positive rates.
- A Jepsen-style network front end so the checker can test other databases.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
