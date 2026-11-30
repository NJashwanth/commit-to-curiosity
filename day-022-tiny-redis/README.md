# Day 022: tiny-redis

**Date:** 2026-11-30

## What it does

`tiny-redis` is a Redis-compatible in-memory server written in Rust on tokio. The real `redis-cli` and `redis-benchmark` talk to it without knowing the difference. It speaks RESP2, handles pipelining and many concurrent clients, supports strings, lists, hashes, key expiry, pub/sub and MULTI/EXEC transactions, and can persist everything to an append-only file that is replayed on startup.

```bash
cargo run --release -- --port 6380 --aof data/appendonly.aof
redis-cli -p 6380 SET greeting "hello" EX 60
redis-cli -p 6380 LPUSH days 22 21 20
cargo run --release --bin bench -- --clients 50 --requests 100000
```

## Why I built it

I have used Redis for years as a black box that answers `GET` very fast. The question: how much of that is protocol, how much is data structures, and how much is just not doing anything clever? And what does it take to survive a restart, or a crash in the middle of a write? The test I set myself was that unmodified `redis-cli` must be able to use it, and that a real Redis server must agree with it on every reply I check.

## Tech used

- Rust 2021, tokio (multi-threaded runtime, `TcpListener`, `watch` and `mpsc` channels, `JoinSet`)
- `bytes` for the read buffer, `indexmap` for insertion-ordered hashes, `rand` for expiry sampling
- A hand-written RESP2 parser and serializer (no protocol crates)
- An append-only file in RESP, with `always`, `everysec` and `no` fsync policies
- `cargo test`, `cargo-llvm-cov`, `tempfile`, and the real `redis-cli` and `redis-server` as oracles

## How to run

```bash
cd day-022-tiny-redis

# server (data/ is created if missing and is git-ignored)
cargo run --release -- --port 6380 --aof data/appendonly.aof --fsync everysec

# talk to it with any Redis client
redis-cli -p 6380 PING

# benchmark (runs redis-benchmark afterwards if it is installed)
cargo run --release --bin bench -- --clients 50 --requests 100000

# tests and coverage
cargo test
cargo llvm-cov --summary-only
```

| Server flag | Meaning | Default |
|---|---|---|
| `--port`, `-p` | TCP port (0 picks a free one) | `6379` |
| `--bind` | address to listen on | `127.0.0.1` |
| `--aof PATH` | replay this file at startup and append every write to it | off (memory only) |
| `--fsync` | `always`, `everysec` or `no` | `everysec` |

| Bench flag | Meaning | Default |
|---|---|---|
| `--host`, `--port` | server to hit | `127.0.0.1:6380` |
| `--clients`, `-c` | concurrent connections | `50` |
| `--requests`, `-n` | total commands | `100000` |
| `--pipeline`, `-P` | commands per round trip | `1` |
| `--data-size`, `-d` | bytes per SET value | `64` |
| `--keyspace` | distinct keys | `10000` |
| `--set-ratio` | fraction of SETs, the rest are GETs | `0.5` |
| `--no-redis-benchmark` | skip the `redis-benchmark` comparison | off |

Ctrl+C (or SIGTERM) stops accepting connections, closes the open ones, fsyncs the append-only file and exits with status 0.

## How Redis works

### A request, from socket to reply

```
 redis-cli                         tiny-redis (one tokio task per connection)
 ---------                         -------------------------------------------------------------
 SET greeting hello EX 60

 *5\r\n$3\r\nSET\r\n...   TCP     +---------------+
 ----------------------------->  | read_buf into |   partial frame? parse returns None,
                                  | BytesMut      |   the task waits for the next read
                                  +-------+-------+
                                          | bytes
                                          v
                                  +---------------+   array of bulk strings or an inline line
                                  | RESP parser   |   -> ["SET","greeting","hello","EX","60"]
                                  | parse_request |   malformed? "-ERR Protocol error" then close
                                  +-------+-------+
                                          | args
                                          v
                                  +---------------+   1. look up "set" in the command table
                                  | Session       |   2. arity check  -> "wrong number of arguments"
                                  | ::execute     |   3. subscriber mode? only (UN)SUBSCRIBE/PING/QUIT
                                  +-------+-------+   4. inside MULTI?   -> queue it, reply +QUEUED
                                          |
                                          v
                                  +---------------+   lock the database, run the handler:
                                  | commands::set |   lazy expiry check, type check (WRONGTYPE),
                                  | on Db         |   store value, compute the deadline from the clock
                                  +-------+-------+
                                          | Value::Simple("OK")
                                          v
                                  +---------------+   write commands that succeeded are rewritten
                                  | AOF append    |   (EX 60 -> PXAT <absolute ms>) and appended,
                                  | (under lock)  |   fsync'd right away if the policy is "always"
                                  +-------+-------+
                                          | Value
                                          v
                                  +---------------+   every complete request in the buffer is run
 +OK\r\n               TCP        | RESP encoder  |   before anything is written, so a pipeline of
 <-----------------------------   | one write()   |   1,000 commands gets one write() back
                                  +---------------+
```

Pub/sub adds a second way into the same socket. `PUBLISH` does not write to subscribers directly. It drops the message into each subscriber's channel, and the subscriber's own connection task wakes up (`select!` between reading the socket and receiving pushes) and writes it, so a slow subscriber never blocks a publisher.

### Keys that expire

```
 lazy      GET k  ->  deadline passed?  yes: delete k, reply nil      (every access path checks)

 active    every 100 ms:   +--> sample 20 random keys that have a TTL
                           |    delete the expired ones
                           |    more than 25% expired?  --yes--+
                           +-----------------------------------+   (at most 256 rounds per cycle)
                           no: stop until the next tick
```

The set of keys with a TTL is a `Vec` plus a `HashMap` of positions, so inserting, removing and picking a random key are all O(1). A key is alive exactly at its deadline and gone one millisecond later, like Redis. All of it runs off a `Clock` trait, so tests move time by hand with a `ManualClock`.

### How the append-only file restores state

```
 while running                                  at startup
 -------------                                  ----------
 SET k v EX 60   -> SET k v PXAT 1796006293173   +--------------------+
 EXPIRE k 10     -> PEXPIREAT k <abs ms>         | read the whole file |
 key expired     -> DEL k                        +---------+----------+
 MULTI..EXEC     -> MULTI ... EXEC (one block)             |
 GET, errors,    -> not logged                             v
 failed NX                                      +---------------------------+
                                                | parse one entry at a time |
 appendonly.aof                                 +------+--------------+-----+
 *5 SET greeting hello PXAT 17960...                   |              |
 *3 INCRBY counter 5                              complete        ran out of bytes
 *2 DEL session:42                                     |              |
 *1 MULTI                                              v              v
 *3 SET a 1                                     apply with       stop: the rest is a torn write
 *2 INCR a                                      db.loading       valid_len = end of the last
 *1 EXEC                                        = true           complete entry or EXEC
                                                (expired keys    -> truncate the file there,
                                                 are kept)          then open it for appending
```

The details that make the replay exact:

- Relative times become absolute (`PXAT`, `PEXPIREAT`), using the deadline the database really stored, so a key does not get a fresh 60 seconds on every restart.
- A key removed by expiry is logged as `DEL`. Without it, "SET k v PX 100, wait, RPUSH k x" would replay as a list push onto a string and fail.
- While replaying, expired keys are kept (`loading` mode), so a command that ran when the key was alive replays against the same state. They disappear on first access afterwards.
- A transaction is logged as one `MULTI ... EXEC` block, and a block with no `EXEC` at the end of the file is dropped whole. Half a transaction never applies.
- A partial last entry is skipped and the file is trimmed to the last complete entry, so new writes never land after garbage. Damage anywhere else (an entry that is complete but invalid, text where an entry should start) is a startup error, not something to guess about.

## Supported commands

| Group | Commands |
|---|---|
| Connection | `PING [msg]`, `ECHO`, `QUIT`, `INFO [section]` (uptime, clients, keys, memory estimate, commands processed, AOF settings) |
| Strings | `GET`, `SET key value [NX\|XX] [EX s\|PX ms\|EXAT s\|PXAT ms]`, `DEL`, `EXISTS`, `INCR`, `DECR`, `INCRBY`, `DECRBY`, `MGET`, `MSET`, `APPEND`, `STRLEN` |
| Keys | `EXPIRE`, `PEXPIRE`, `EXPIREAT`, `PEXPIREAT`, `TTL`, `PTTL`, `PERSIST`, `KEYS` (glob: `*` `?` `[a-z]` `[^x]` `\x`), `TYPE`, `DBSIZE`, `FLUSHDB`, `FLUSHALL` |
| Lists | `LPUSH`, `RPUSH`, `LPOP [count]`, `RPOP [count]`, `LRANGE`, `LLEN`, `LINDEX` |
| Hashes | `HSET` (several pairs), `HGET`, `HDEL`, `HGETALL`, `HEXISTS`, `HLEN`, `HINCRBY` |
| Pub/Sub | `SUBSCRIBE`, `UNSUBSCRIBE`, `PUBLISH`. A subscribed client may only run `SUBSCRIBE`, `UNSUBSCRIBE`, `PING` and `QUIT` |
| Transactions | `MULTI`, `EXEC`, `DISCARD`. Errors found while queueing abort the whole `EXEC`; errors while running are reported in their own slot and the rest still run |

Errors use Redis wording: `WRONGTYPE Operation against a key holding the wrong kind of value`, `ERR wrong number of arguments for 'get' command`, `ERR value is not an integer or out of range`, `ERR syntax error`, `EXECABORT Transaction discarded because of previous errors.`, and so on. Also supported: inline commands (`printf 'PING\r\n' | nc localhost 6380`).

Not implemented: sets, sorted sets, streams, `PSUBSCRIBE`, `WATCH`, blocking pops, `SELECT` (there is one database), `CONFIG`, authentication, replication, RESP3, and AOF rewriting.

## Demo with redis-cli

This is a real session. The server was started with `cargo run --release -- --port 6380 --aof data/appendonly.aof`, and `redis-cli --no-raw` formats the replies.

```
### strings and expiry
127.0.0.1:6380> SET greeting hello EX 60
OK
127.0.0.1:6380> GET greeting
"hello"
127.0.0.1:6380> TTL greeting
(integer) 60
127.0.0.1:6380> SET session:42 token PX 300
OK
127.0.0.1:6380> INCRBY counter 5          (counter was set to 10)
(integer) 15
127.0.0.1:6380> APPEND greeting " world"
(integer) 11
127.0.0.1:6380> GET session:42            (half a second later)
(nil)

### lists
127.0.0.1:6380> LPUSH days 22 21 20
(integer) 3
127.0.0.1:6380> RPUSH days 23
(integer) 4
127.0.0.1:6380> LRANGE days 0 -1
1) "20"
2) "21"
3) "22"
4) "23"
127.0.0.1:6380> LPOP days
"20"
127.0.0.1:6380> GET days
(error) WRONGTYPE Operation against a key holding the wrong kind of value

### hashes
127.0.0.1:6380> HSET user:1 name Ada lang Rust
(integer) 2
127.0.0.1:6380> HINCRBY user:1 visits 3
(integer) 3
127.0.0.1:6380> HGETALL user:1
1) "name"
2) "Ada"
3) "lang"
4) "Rust"
5) "visits"
6) "3"

### pub/sub between two clients
(client A) 127.0.0.1:6380> SUBSCRIBE news
(client B) 127.0.0.1:6380> PUBLISH news "hello subscribers"
(integer) 1
(client A received)
1) "subscribe"
2) "news"
3) (integer) 1
1) "message"
2) "news"
3) "hello subscribers"

### MULTI / EXEC (greeting holds a string, so INCR fails inside the block)
MULTI                        OK
SET a 1                      QUEUED
INCR a                       QUEUED
INCR greeting                QUEUED
GET a                        QUEUED
EXEC                         1) OK
                             2) (integer) 2
                             3) (error) ERR value is not an integer or out of range
                             4) "2"

### INFO
uptime_in_seconds:1
connected_clients:1
used_memory:716
used_memory_human:716B
aof_enabled:1
aof_fsync:everysec
total_connections_received:25
total_commands_processed:30
expired_keys:1
db0:keys=5,expires=1
```

Then Ctrl+C. The server prints `tiny-redis stopped` and the file holds one RESP entry per write (arguments only, the `$n` length lines left out). Note the absolute `PXAT` deadlines, the `DEL` for the key that expired, and the transaction kept together:

```
*5 SET greeting hello PXAT 1796006293173
*5 SET session:42 token PXAT 1796006233487
*3 SET counter 10
*3 INCRBY counter 5
*3 APPEND greeting " world"
*2 DEL session:42
*5 LPUSH days 22 21 20
*3 RPUSH days 23
*2 LPOP days
*6 HSET user:1 name Ada lang Rust
*4 HINCRBY user:1 visits 3
*1 MULTI
*3 SET a 1
*2 INCR a
*1 EXEC
```

### Restart, then a simulated crash

```
$ cargo run --release -- --port 6380 --aof data/appendonly.aof
aof: replayed 12 commands from data/appendonly.aof
tiny-redis ready to accept connections on 127.0.0.1:6380

127.0.0.1:6380> GET greeting
"hello world"
127.0.0.1:6380> TTL greeting               (the original deadline, still counting down)
(integer) 55
127.0.0.1:6380> EXISTS session:42          (expired before the restart, stays gone)
(integer) 0
127.0.0.1:6380> LRANGE days 0 -1
1) "21"
2) "22"
3) "23"
127.0.0.1:6380> GET a                      (the MULTI/EXEC block replayed)
"2"
```

Stop it, then append half an entry to the file to look like a crash in the middle of a write (`*3 SET lost` with a 10 byte value of which only 8 arrived) and start again:

```
$ ls -l data/appendonly.aof
-rw-r--r-- 1 root root 613 Nov 30 02:37 data/appendonly.aof
$ cargo run --release -- --port 6380 --aof data/appendonly.aof
aof: replayed 12 commands from data/appendonly.aof (skipped 36 bytes of a truncated last entry)
tiny-redis ready to accept connections on 127.0.0.1:6380
$ ls -l data/appendonly.aof                (trimmed back to the last complete entry)
-rw-r--r-- 1 root root 577 Nov 30 02:37 data/appendonly.aof

127.0.0.1:6380> EXISTS lost
(integer) 0
127.0.0.1:6380> GET greeting
"hello world"
127.0.0.1:6380> SET after-crash ok
OK
```

One more restart: `aof: replayed 13 commands`, and `GET after-crash` returns `"ok"`.

## Benchmark results

Machine: a shared 4 core Linux container, with the load generator and the server on the same box, so they compete for the same cores. Release build, 50 clients, 64 byte values, 10,000 keys, a 50/50 SET/GET mix. Each row is the median of 3 runs of the `bench` binary (client side latency in milliseconds; with `--pipeline 16` a latency is the round trip of a whole batch of 16).

| Server | Mode | Throughput (ops/sec) | avg | p50 | p99 |
|---|---|---|---|---|---|
| tiny-redis | memory only | 217,900 | 0.226 | 0.211 | 0.622 |
| tiny-redis | AOF `everysec` | 142,932 | 0.347 | 0.311 | 0.957 |
| tiny-redis | AOF `always` (20,000 requests) | 9,110 | 5.441 | 5.270 | 11.804 |
| tiny-redis | memory only, pipeline 16 (400,000 requests) | 1,356,454 | 0.580 | 0.552 | 1.518 |
| Redis 7.0.15 | memory only | 142,095 | 0.350 | 0.250 | 1.379 |
| Redis 7.0.15 | memory only, pipeline 16 (400,000 requests) | 1,464,407 | 0.538 | 0.526 | 0.902 |

The exact command from the brief, with the server started as `--port 6380 --aof data/appendonly.aof` (so `everysec`), followed by `redis-benchmark` against the same server:

```
$ cargo run --release --bin bench -- --clients 50 --requests 100000
tiny-redis benchmark: 50 clients, 100,000 requests, pipeline 1, 64 byte values, 10,000 keys, 50% SET / 50% GET
  completed:  100,000 ops in 0.54 s
  throughput: 184,809 ops/sec
  latency:    avg 0.268 ms   p50 0.253 ms   p99 0.636 ms   max 5.858 ms
  errors:     0

redis-benchmark (--csv, requests per second):
"test","rps","avg_latency_ms","min_latency_ms","p50_latency_ms","p95_latency_ms","p99_latency_ms","max_latency_ms"
"SET","139860.14","0.254","0.008","0.223","0.423","0.615","21.727"
"GET","136612.02","0.214","0.008","0.191","0.311","1.151","3.231"
```

How to read these numbers honestly:

- They are noisy. Three runs of the same configuration varied by 20% to 30% for some tiny-redis rows (the AOF `everysec` row ran from 131k to 156k, the pipelined row from 1.07M to 1.37M) and by more than 2x for Redis itself (104k to 238k ops/sec) on this shared machine. Do not read the table as "tiny-redis is faster than Redis". Read it as "the same order of magnitude", which is the interesting part.
- With one request in flight per client, the cost is mostly syscalls and scheduling, not the data structure. Pipelining 16 commands per round trip lifts both servers to over a million ops/sec.
- The two servers do different work. Redis is single threaded and does a lot more per command (memory accounting, replication hooks, many more checks). tiny-redis spreads connections across tokio worker threads but serializes commands on one `Mutex<Db>`, and writes the AOF while holding it.
- `always` is roughly 15 times slower than `everysec` because every write waits for an fsync, which is exactly the durability you are paying for. Writes under `everysec` can lose about a second of data in a crash.
- `bench` times one round trip per sample and prefills the keyspace first so the GETs hit. `redis-benchmark` runs its own mix, so its SET and GET rows are not directly comparable to the combined `bench` number.

## Tests and coverage

`cargo test` runs 266 tests: 218 unit tests and 48 integration tests. Line coverage from `cargo llvm-cov` is **97.5%** (98.0% of regions, 97.1% of functions) across the whole crate. The only file with no coverage is `bin/bench.rs`, a thin wrapper around the tested `bench` module.

| Area | What is checked |
|---|---|
| RESP | every type, nested arrays, binary payloads, a frame cut at every possible byte, partial frames reassembled across reads, malformed lengths and type bytes, runaway nesting, inline commands with quotes |
| Commands | happy path, WRONGTYPE, wrong argument counts and bad arguments for every command, integer overflow, empty collections deleting their key |
| Expiry | `SET` with `EX`, `PX`, `NX`, `XX`, `EXAT`, `PXAT` and `TTL`/`PTTL` against a `ManualClock`; active expiry removes expired keys and leaves live ones alone; a background sweeper test |
| Pub/Sub | several subscribers each receive every message in order, subscriber mode rejects other commands with the Redis error, a dropped connection is unsubscribed |
| Transactions | queued until `EXEC`, `DISCARD` clears, queue-time errors give `EXECABORT`, runtime errors are reported per command, and two concurrency tests show that no reader ever sees half a transaction |
| AOF | replay restores the dump of the database exactly (values and deadlines); a file cut at every byte of its last entry loads the earlier entries; a half written `MULTI` block is dropped; damage elsewhere is an error; all three fsync policies |
| TCP | many concurrent clients, pipelines of 500 commands, a 300 KB value arriving in pieces, graceful shutdown, restart over a real socket |
| Binary | the real executable: exit status 0 on SIGINT and SIGTERM, flag errors, a damaged AOF refused with a message, restart restores data |
| Oracle | scripted `redis-cli` sessions compared with the output of a real Redis 7.0 server (stored in `tests/oracle/`), and also compared live against `redis-server` when it is installed; pub/sub between two `redis-cli` processes; `redis-cli --pipe` loading 2,000 keys |

The oracle tests skip themselves if `redis-cli` is not installed. They found a real difference while I was writing them: `LPOP key abc` must say `value is out of range, must be positive`, not `value is not an integer`.

## What I learned

- Redis is mostly honest bookkeeping. The protocol is a page of rules, and the command set is small functions over a hash map. The real work is in the corners: which error wording, whether `LPUSH a b c` reverses, whether an emptied list still exists (it does not), what `TTL` rounds to.
- Persistence is a replay problem, and replay needs determinism. `EX 60` cannot be logged as written, because replaying it next week would grant 60 fresh seconds. Logging expiry as `DEL` and replaying with expiry switched off were the two things that turned "mostly restores" into "restores exactly".
- A test that hangs is a gift. `INFO` inside `EXEC` deadlocked because `EXEC` holds the database lock and `INFO` tried to take it again, and `std::sync::Mutex` is not reentrant. The hang pointed straight at it.
- Real Redis as an oracle is far better than my memory of Redis. Diffing scripted sessions against `redis-server` caught a wrong error message in minutes.
- Benchmarks on a shared box are mostly weather. Running everything three times and showing the spread kept me from claiming a win that was only noise.

## Ideas to extend

- AOF rewrite (`BGREWRITEAOF`): compact the file by writing one command per key so it stops growing forever.
- `WATCH` for optimistic locking, `PSUBSCRIBE` patterns, blocking pops (`BLPOP`), sets and sorted sets.
- Shard the keyspace across several locks (or one thread per shard) so commands from different connections stop queueing on a single mutex.
- RDB-style snapshots, `maxmemory` with an eviction policy, and `CONFIG GET/SET`.
- RESP3 and `HELLO`.

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
