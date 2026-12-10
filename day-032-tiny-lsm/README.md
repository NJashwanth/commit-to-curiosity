# Day 032: tiny-lsm

**Date:** 2026-12-10

## What it does

A log-structured merge-tree key/value store written from scratch in Go with only the standard library, built the way LevelDB and RocksDB are: a write-ahead log, an in-memory skiplist, immutable sorted tables with Bloom filters, leveled compaction and a manifest that lets the store come back after a crash.

Around it sits the machinery to find out whether it is right and what it costs: a model test that compares every read with a Go map through flushes, compactions, snapshots and reopenings; an in-memory filesystem that can cut the power after any single write, sync, rename or delete; crash trials that check the recovered store holds exactly a prefix of the writes; and a `tlsm` CLI with a benchmark and a tradeoffs table for write, read and space amplification.

In 6,000 crash trials (15 million filesystem operations), every recovery held exactly a prefix of the writes, and with sync on not one acknowledged write was lost. 1,000,000 random inserts run at about 182k writes per second with a write amplification of 5.8, and the Bloom filters turn a lookup for a missing key from 2.90 block reads into 0.03.

## Why I built it

Most databases I use every day (RocksDB under a lot of infrastructure, Cassandra, the storage engine inside CockroachDB) are LSM trees. The idea fits on a napkin: never update in place, just append and merge sorted runs in the background. What I could not picture was where the cost goes. How many times is each byte rewritten? How many tables does a read touch? What exactly has to be synced, and in what order, for a crash to never lose a write that was acknowledged? Those answers only come from building one and then trying to break it.

## Tech used

- Go 1.24, standard library only
- `hash/crc32` (Castagnoli) for log fragments and table blocks
- `sync/atomic` for the lock-free skiplist readers and the read counters
- `container/heap` for the merging iterator, `container/list` for the LRU block cache
- `math/rand/v2` (PCG) so every model test, crash trial and benchmark replays from a seed

## How to run

```bash
cd day-032-tiny-lsm

go run ./cmd/tlsm put -db /tmp/demo apple red
go run ./cmd/tlsm put -db /tmp/demo banana yellow
go run ./cmd/tlsm del -db /tmp/demo banana
go run ./cmd/tlsm get -db /tmp/demo apple
seq 1 50000 | awk '{printf "user:%06d\t%d\n",$1,$1}' | go run ./cmd/tlsm load -db /tmp/demo
go run ./cmd/tlsm scan -db /tmp/demo -prefix user:0420 -limit 3
go run ./cmd/tlsm stats -db /tmp/demo          # levels, sizes, write amplification
go run ./cmd/tlsm compact -db /tmp/demo        # merge everything, drop stale entries
go run ./cmd/tlsm sst /tmp/demo/NNNNNN.sst     # blocks, filter and entries of one table

go run ./cmd/tlsm crash -seeds 3000            # power cuts with sync on
go run ./cmd/tlsm crash -seeds 3000 -nosync    # without sync: any prefix is allowed
go run ./cmd/tlsm bloom                        # false positive rate, measured vs theory
go run ./cmd/tlsm tradeoffs -n 500000          # amplification by setting
go run ./cmd/tlsm bench -n 1000000             # fill, read, seek, scan, overwrite, compact
go run ./cmd/tlsm bench -bloom -1 -workloads fillrandom,readrandom,readmissing

# tests and coverage
go test ./...
go test -coverpkg=./... -coverprofile=coverage.out ./... && go tool cover -func=coverage.out | tail -1
```

`bench` takes `-n`, `-value`, `-bloom`, `-batch`, `-sync`, `-mem` (keep the store in memory), `-memtable`, `-cache`, `-nocompact`, `-seed` and `-workloads` (any of `fillseq`, `fillrandom`, `overwrite`, `readrandom`, `readmissing`, `seekrandom`, `scan`, `compact`, `deleteall`, `stats`).

The library API is small:

```go
db, _ := lsm.Open("/tmp/demo", &lsm.Options{Sync: true})
db.Put([]byte("k"), []byte("v"))
v, err := db.Get([]byte("k"))          // lsm.ErrNotFound when missing
var b lsm.Batch                         // atomic: all or nothing after a crash
b.Put([]byte("a"), []byte("1"))
b.Delete([]byte("b"))
db.Write(&b)
snap := db.NewSnapshot()                // a frozen view; compactions keep what it needs
it := db.NewIter(&lsm.IterOptions{Lower: []byte("a"), Upper: []byte("m"), Snapshot: snap})
for it.First(); it.Valid(); it.Next() { /* it.Key(), it.Value() */ }
it.Close()
snap.Release()
db.Close()
```

## Layout

```text
base/       internal keys: user key + 8-byte trailer (sequence << 8 | kind)
vfs/        the filesystem interface, the OS version, and MemFS, which
            simulates power loss and injects I/O errors
wal/        the record log (32 KiB blocks, checksummed fragments), used by
            the write-ahead log and the manifest
memtable/   the skiplist: one writer, lock-free readers
bloom/      the per-table Bloom filter
sstable/    table writer and reader, blocks, the two-level iterator, the
            LRU block cache
lsm/        the store: Open and recovery, writes, flushes, compaction,
            Get, iterators, snapshots, the manifest, crash trials
cmd/tlsm    the CLI
```

## How tiny-lsm works

### Keys and versions

Every write gets a sequence number. Internally a key is the user key followed by 8 bytes holding `sequence << 8 | kind`, where kind is set or delete. Internal keys sort by user key ascending and then by that trailer descending, so for any user key the newest version comes first. A delete is just a version (a tombstone) that says "the key ends here".

Reading at a snapshot is then a seek: to read `k` as of sequence `s`, seek to the internal key `(k, s, set)`. The first entry at or after it is the newest version of `k` with a sequence of at most `s`, or a different key, which means `k` has no visible version.

### The write path

1. The batch is encoded as one record (first sequence number, count, entries) and appended to the write-ahead log. With `Sync` on, the log is fsynced before the write returns.
2. Each entry goes into the memtable, a skiplist ordered by internal key. Only the writer modifies it. A new node is fully built before it is linked in with atomic stores, bottom level first, so readers walk it without locks.
3. When the memtable passes 4 MiB, the log is synced, a new log is started, and the memtable is written out as one sorted table in level 0. A manifest record then says "table N is in L0, and logs older than M are no longer needed". Only after that is the old log deleted.
4. If any level is now over its target, a compaction runs (below).

### The log format

The write-ahead log and the manifest share one format, LevelDB's: the file is a sequence of 32 KiB blocks, and each record is split into fragments that never cross a block boundary. Each fragment has a 7-byte header: a CRC-32C over the type and payload, a 2-byte length and a type (whole record, first, middle or last piece). The leftover bytes at the end of a block are zeros.

Because every fragment is checksummed, the reader can tell three endings apart. A clean end of file. A torn tail, where the file stops inside a record or the last bytes are zeros or garbage, which is exactly what a crash during an unsynced write leaves. And corruption in the middle, which should never happen and makes Open fail loudly instead of silently dropping data. A test cuts a log at every offset, with and without a run of zeros after the cut, and checks that the reader always returns a prefix of the records and never a wrong one.

### Tables

An SSTable is immutable and sorted:

```text
data block | trailer      entries: shared prefix len, suffix len, value len, key suffix, value
data block | trailer      every 16 keys a full key and its offset (a restart point)
...
filter block | trailer    Bloom filter over every user key in the table
index block | trailer     last key of each data block -> (offset, size)
footer (48 bytes)         filter handle, index handle, entry count, magic
```

Keys inside a block are prefix compressed against the previous key, so `user:000041` after `user:000040` stores one byte. A seek binary searches the restart points, then scans at most 15 entries. Each block trailer is a type byte and a CRC-32C, checked on every read from disk. In a test that flips a random byte of a table 300 times, all 300 flips are caught as checksum or format errors. The test would also accept a flip that cannot change an answer (one in the filter only adds false positives, and the footer's entry count is informational), but none of the 300 slipped through.

A reader keeps the index and filter in memory and caches data blocks in a shared LRU cache, so a point lookup costs at most one block read per table it has to search.

### The Bloom filter

Each user key is hashed once to 64 bits (FNV-1a with the MurmurHash3 finalizer). The filter sets `k = round(bits_per_key * ln 2)` bits at positions `h1 + i*h2` (double hashing, which Kirsch and Mitzenmacher showed is as good as k independent hashes). At 10 bits per key, `k = 7` and the theoretical false positive rate is `(1 - e^(-7/10))^7 = 0.82%`; the measured rate over a million absent keys is 0.83%.

### The read path

`Get` grabs the current memtable and version under the lock, takes a reference on the version and releases the lock. Then it checks:

1. the memtable,
2. every L0 table whose key range covers the key, newest first (L0 tables can overlap),
3. at most one table in each deeper level, found by binary search, since tables in a sorted level cover disjoint key ranges.

For each candidate table the Bloom filter is consulted first. Only on a "maybe" does it read the index entry's data block. The first version found decides the answer, and a tombstone means not found.

Iterators merge a memtable iterator, one iterator per L0 table and one concatenating iterator per deeper level with a min-heap. On top of that, the user-facing iterator skips versions newer than its snapshot, keeps only the newest visible version of each user key, and hides keys whose newest version is a tombstone. An iterator holds a reference to its version, so a compaction that replaces the tables it is reading cannot delete them until it is closed.

### Leveled compaction

Each level `L >= 1` has a target size: 10 MiB for L1 and ten times more for each level below. L0 is measured in files instead (4). The level with the highest `size / target` above 1 is compacted:

- **L0 to L1:** all L0 tables (they overlap each other) plus every L1 table they overlap.
- **L to L+1:** one table, picked round robin by a compaction pointer that moves through the key space, plus the tables it overlaps in L+1.

If the inputs do not overlap anything in the next level, and not each other, they are moved down by a manifest edit alone. That is a trivial move and costs no I/O. A sequential load is almost entirely trivial moves. Otherwise the inputs are merged into new tables of about 2 MiB, always cut between user keys so a key never spans two tables in a sorted level.

While merging, an entry is dropped if:

- a newer version of the same key has a sequence number at or below the oldest live snapshot, so no reader can ever see this one, or
- it is a tombstone at or below the oldest snapshot and no deeper level holds that key, so there is nothing left for it to hide.

The second rule is the subtle one. Drop a tombstone while an older value still sits in a deeper level and the deleted key comes back. Removing the "no deeper level holds that key" check makes the model test fail at step 927 with exactly that: a deleted key reappears in a scan.

### The manifest and recovery

The manifest is a log of version edits: tables added and removed per level, the oldest log still needed, the next file number, the last sequence number and the compaction pointers. `CURRENT` names the live manifest and is replaced atomically: write `CURRENT.tmp`, sync it, rename it over `CURRENT`.

Open replays the manifest to rebuild the set of tables, replays every log at or after the one the manifest says is still needed into a fresh memtable, writes that memtable to an L0 table, starts a new log, and writes a fresh manifest that holds the whole state. Only then are old logs, old manifests and orphaned tables (left by a crash mid-compaction) deleted. A torn record at the end of a log or the manifest is dropped. Corruption anywhere else stops Open with an error.

The ordering rules that make this safe:

- a table is synced before any manifest record names it,
- a manifest record is synced before the log it makes obsolete is deleted,
- the old log is synced before a new one is started,
- `CURRENT` only ever points at a fully synced manifest.

### How the crash trials work

MemFS keeps, for every file, its bytes and how many of them have been synced. A crash image keeps the synced bytes, a random prefix of the unsynced ones, and sometimes a run of zeros after that (a page that never made it to disk). Creates, renames and removes are treated as durable when they return, as they are after a directory fsync.

A trial runs a seeded workload of 1,000 writes (puts, deletes and batches of up to 6, with occasional flushes, full compactions and close-and-reopen), first once to count its filesystem operations and then again with the power cut after a random one of them: maybe in the middle of a log append, a table write, a compaction or a manifest switch. The workload records an order-independent hash of the expected state after every write. Recovery passes if the reopened store's contents hash to the state after some write `k`, with `k` at least the number of writes that had returned when the power went (sync on) or anything from 0 (sync off). Then it writes, compacts and reads once more to show the recovered store still works.

### What is simplified

- One mutex serializes writers, and flushes and compactions run inline on the write that triggers them, so a write can stall for a compaction. Reads take the same mutex for a moment to grab a reference, so a read that arrives during a compaction waits for it too.
- No compression, no range deletes, no reverse iteration, no column families.
- L0 compactions take every L0 table at once rather than LevelDB's one-at-a-time expansion.
- The manifest is rewritten in full on every Open and when it passes 4 MiB.

## Results

All numbers are from a 4-core cloud container writing to its local disk, so they are noisy. Keys are 16 bytes and values 100 random bytes.

### Crash trials

| Trials | Sync | Filesystem ops | Recovered to a prefix | Log ended torn | Write in flight survived | Returned writes lost |
|---:|:---:|---:|---:|---:|---:|---:|
| 3,000 | on | 9,042,037 | 3,000 | 948 | 1,208 | 0 |
| 3,000 | off | 6,054,971 | 3,000 | 1,464 | 1,441 | 12,047 writes in 1,476 trials (allowed) |

To check that the trials can actually catch durability bugs, I planted three by hand:

| Planted bug | Caught |
|---|---|
| Tables are not fsynced before the manifest names them | 977 of 1,000 trials fail (`bad magic`: the table is a torn prefix) |
| The old log is deleted before the flush that replaces it is recorded | 337 of 3,000 trials lose acknowledged writes |
| Tombstones are dropped even when a deeper level still holds the key | the model test fails at step 927 (a deleted key comes back) |
| The old log is not synced before a new one starts | 0 of 3,000, correctly: flushes happen inline, so nothing reaches the new log before the flush is recorded. With background flushes this sync would be required. |

### Benchmark: 1,000,000 keys (`tlsm bench`)

| Workload | Ops/s | Notes |
|---|---:|---|
| fillrandom | 181,735 | write amplification 5.82, 55 compactions |
| readrandom | 108,591 | 0.93 blocks read per get |
| readmissing | 393,372 | 0.03 blocks read per get: filters skipped 454k tables |
| seekrandom (seek + 10 nexts) | 35,359 | |
| scan | 4,263,867 keys/s | |
| overwrite (1M random keys) | 140,747 | write amplification 8.46 |
| compact | | tables 135.3 MiB to 110.8 MiB, 243,297 stale entries dropped |
| readrandom after compact | 170,469 | 1.00 tables searched per get |

The same fill without Bloom filters: readrandom 59,330 per second (2.54 blocks per get) and readmissing 48,471 per second (2.90 blocks per get), so the filters make missing-key lookups 8x faster here. A sequential load (`fillseq`) runs at 404,640 writes per second with write amplification 2.11, since 37 of 37 compactions are trivial moves: each byte is written once to the log and once to its table. Before disjoint L0 tables could move down together it was 3.00. Batching 100 writes per log record gives 214,647 per second; syncing every write gives 10,840.

After the whole run the tree is 55 tables in L3, 110.8 MiB for 110.6 MiB of live data, and 1.31 GiB had been written by compactions for 221 MiB written by the caller (write amplification 8.20 over the run).

### Bloom filter (`tlsm bloom`, 100,000 keys, 1,000,000 absent probes)

| Bits/key | k | Measured FPR | Theory |
|---:|---:|---:|---:|
| 2 | 1 | 39.44% | 39.35% |
| 4 | 3 | 14.69% | 14.69% |
| 6 | 4 | 5.62% | 5.61% |
| 8 | 6 | 2.18% | 2.16% |
| 10 | 7 | 0.83% | 0.82% |
| 12 | 8 | 0.31% | 0.31% |
| 16 | 11 | 0.043% | 0.046% |
| 20 | 14 | 0.0074% | 0.0067% |

### Tradeoffs (`tlsm tradeoffs -n 500000`)

500,000 keys written twice in random order, with a 1 MiB memtable, 4 MiB L1 and 1 MiB tables to get a deeper tree:

| Setting | Write amp | Space amp | Tables | Blocks/get (hit) | Blocks/get (miss) | Tables searched per miss |
|---|---:|---:|---:|---:|---:|---:|
| no compaction | 2.14 | 2.02 | 143 | 1.26 | 1.17 | 142.97 |
| leveled, no filter | 9.34 | 1.41 | 80 | 3.61 | 4.29 | 5.08 |
| leveled, 5 bits/key | 9.39 | 1.42 | 80 | 1.27 | 0.39 | 5.08 |
| leveled, 10 bits/key | 9.42 | 1.43 | 79 | 1.01 | 0.04 | 5.08 |
| leveled, 16 bits/key | 9.46 | 1.44 | 80 | 0.98 | 0.00 | 5.08 |
| fanout 4 | 8.66 | 1.38 | 77 | 1.01 | 0.04 | 5.22 |
| sequential keys | 2.84 | 1.82 | 114 | 0.98 | 0.02 | 1.82 |

This is the RUM tradeoff in one table. Skipping compaction gives the cheapest writes, doubles the space (every overwrite is still on disk) and makes a miss check 143 tables. Leveling pays about 4x more in writes to keep the space close to 1x and a miss down to 5 tables. The filters are what make those 5 tables cheap: with 10 bits per key a miss reads 0.04 blocks instead of 4.29.

### Tests

39 tests across 8 packages at 93.5% statement coverage, including the model test (6 seeds x 4,000 random operations against a map; a longer local run of 30 seeds x 20,000 also passed), 301 crash trials, the race detector over concurrent readers and a writer, every truncation of a log, and corrupted tables, logs and manifests.

## What I learned

- Write amplification is the price of everything else. Leveling rewrote each byte about 8 times on a random workload, and that is the cost of keeping space near 1x and every lookup to a handful of tables. Turn compaction off and writes get 4x cheaper while reads and space fall apart.
- Bloom filters are what make an LSM tree's reads reasonable. Without them a missing key costs a block read in nearly every level. With 10 bits per key it costs almost nothing, and the measured false positive rate lands on the formula to two significant figures.
- Durability is about ordering, not just fsync. Each of the rules (sync the table before naming it, record the flush before deleting the log, switch CURRENT with a rename) took one planted bug to really believe in, and the crash trials found the first two within seconds.
- A torn tail and corruption are different things and deserve different responses: the first is the normal result of a crash and is dropped quietly, the second should stop the store from opening.
- Tombstones cannot be dropped as soon as they are compacted. They have to reach the bottom of the key's range first, or an older value comes back from the dead.
- Sequential inserts are the best case by far. Tables that do not overlap anything can move down a level for free, so the store only writes each byte twice.

## Ideas to extend

- Background flushes and compactions with an immutable memtable, so writes do not stall
- Snappy or LZ4 block compression
- Range deletes and reverse iteration
- Universal (tiered) compaction as a second strategy, to compare against leveling on the same workloads
- Partitioned filters and a per-key-prefix filter for range scans
- A Jepsen-style test that kills a real process mid-write instead of simulating the crash

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
