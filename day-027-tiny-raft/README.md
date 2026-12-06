# Day 027: tiny-raft

**Date:** 2026-12-06

## What it does

The Raft consensus algorithm written from scratch in Go with only the standard library, plus everything needed to find out whether it is actually right: a replicated key/value store with client sessions on top, a deterministic simulator that runs a whole cluster through crashes, restarts, partitions and a lossy, duplicating, reordering network, safety checks on every simulated millisecond, and a linearizability checker that decides whether the history the clients saw could have come from one correct server.

A `raftsim` CLI runs one seed with a lane chart of who led when, sweeps a thousand seeds across all cores, replays the "cut-off follower comes back" problem with and without pre-vote, and injects known Raft bugs to show which check catches them. 1,000 chaotic 20-second runs (2.1 million client operations, 7,560 crashes, 7,083 partitions) pass in 18 seconds.

## Why I built it

Raft is the algorithm under etcd, Consul and CockroachDB, and the paper is famous for being understandable. Reading it, every rule makes sense. What I could not tell from reading is which rules carry the weight: what breaks if a voter ignores how up to date the candidate's log is, why a new leader appends an empty entry, why a server that was cut off for a few seconds can knock over a healthy leader. Consensus bugs hide in schedules nobody thinks to try, so the plan was to build the algorithm and an adversary for it in the same day, then break the algorithm on purpose and watch the adversary catch it.

## Tech used

- Go 1.24, standard library only
- `math/rand/v2` (PCG) for every random choice, so a seed replays a run exactly
- `container/heap` for the in-flight message queue
- `encoding/json` for commands and snapshots (it sorts map keys, so equal states give equal bytes)

## How to run

```bash
cd day-027-tiny-raft

# one chaotic run: lane chart, summary, linearizability verdict
go run ./cmd/raftsim run -seed 7 -duration 10
go run ./cmd/raftsim run -seed 7 -events          # every election, crash and partition

# many seeds on all cores; exits 1 if any run breaks a safety property
go run ./cmd/raftsim sweep -seeds 1000
go run ./cmd/raftsim sweep -seeds 300 -nodes 7 -drop 0.2

# a follower is cut off for 3 seconds, with and without pre-vote
go run ./cmd/raftsim rejoin

# inject bugs and count how often each is caught
go run ./cmd/raftsim bugs -seeds 300
go run ./cmd/raftsim run -bug no-dedup -seed 3 -no-lanes

# tests and coverage
go test ./...
go test -coverpkg=./... -coverprofile=coverage.out ./... && go tool cover -func=coverage.out | tail -1
```

Every command takes the same cluster flags: `-seed`, `-nodes`, `-duration` (simulated seconds), `-clients`, `-keys`, `-drop`, `-dup`, `-max-delay`, `-fault-every`, `-snapshot-every`, `-calm` (no crashes or partitions), `-no-prevote`, `-no-checkquorum` and `-bug vote-any-log|commit-prior-term|no-dedup`. `run` adds `-events` and `-no-lanes`; `sweep` adds `-seeds`, `-workers` and `-v`.

## Layout

```text
raft/       the algorithm: Node (Tick, Step, Propose, Ready, Compact),
            elections and pre-vote, replication and the commit rule,
            snapshots, the compacted Log and durable Storage
kv/         the replicated state machine: get, put, append, client sessions
linz/       linearizability checker (Wing and Gong search with memoization)
sim/        deterministic cluster simulator: network, clients, chaos,
            safety invariants, lane charts
cmd/raftsim run, sweep, rejoin and bugs
```

## How tiny-raft works

### A node that never touches the outside world

A `raft.Node` has no goroutines, no clock and no sockets. The caller advances its logical clock with `Tick()`, feeds it messages with `Step(m)`, offers new commands with `Propose(data)`, and drains its output with `Ready()`, which returns the messages to send, a snapshot to load if one arrived, and the newly committed entries to apply. This is the shape etcd's raft library uses, and it is what makes the rest of the project possible: the simulator owns time, the network and failures, so a run is a pure function of its seed.

What must survive a crash lives in `Storage`: the current term, who the node voted for in that term, the log and the latest snapshot. The node writes to it before it lets any message out (a vote it forgets after a reboot could elect two leaders), and the simulator hands the same `Storage` to the node it builds when a crashed server restarts. Everything else (who leads, the commit index, the leader's per-follower progress) is volatile and relearned.

### Elections

Every server is a follower, a pre-candidate, a candidate or the leader, and time is divided into numbered terms with at most one leader each. A follower that hears nothing from a leader for its election timeout, a random value between 10 and 20 ticks so that two servers rarely time out together, starts an election: it bumps its term, votes for itself and asks everyone else. A server grants at most one vote per term, and only to a candidate whose log is at least as up to date as its own (a later last term wins; with equal last terms the longer log wins). A majority of votes makes a leader; seeing a higher term on any message makes anyone step down.

Two refinements from Diego Ongaro's thesis are on by default:

- **Pre-vote.** Before bumping its term, a would-be candidate asks "would you vote for me in term t+1?". Servers that heard from a leader within the last election timeout say no, and nothing is persisted, so a server that was cut off cannot come back with an inflated term and depose a leader that was doing fine.
- **Check-quorum.** A leader that has not heard from a majority within an election timeout steps down, so the old leader on the minority side of a partition stops believing it leads.

### Replication and the commit rule

The leader appends each command to its log and sends `AppendEntries` carrying the entry before the new ones (`PrevIndex`, `PrevTerm`). A follower accepts only if its own log has that same entry, which by induction means the two logs agree on everything up to there. On a conflict it truncates its log and takes the leader's entries.

When a follower rejects, it sends hints: if its log is too short, its length; otherwise the term of its conflicting entry and the first index of that term. The leader uses them to skip a whole term per round trip instead of one entry. Per follower the leader keeps `Match` (known replicated) and `Next` (next to send), and a probe or replicate mode: while probing it sends one message per heartbeat and waits, and after the first success it streams entries and advances `Next` before replies arrive. A lost message shows up as a rejected `PrevIndex` and sends it back to probing.

An entry is committed once it is on a majority, with one subtle exception that is the heart of the safety proof: a leader only commits by counting replicas for an entry from **its own term**; older entries commit along with it. Figure 8 of the paper shows why. A leader can get an entry from an earlier term onto a majority, count it as committed, then crash, and a server holding a different entry at that index can still win the next election, because its last log term is newer, and overwrite the "committed" entry everywhere. To make sure there is always an entry of its own term to commit, a new leader appends an empty no-op entry the moment it wins. `TestFigure8` replays the paper's exact schedule on five nodes and shows the entry being applied on one server and overwritten on the rest with the rule switched off, and nothing applied at all with it on.

### Snapshots

The key/value store snapshots itself every 64 applied entries; the node keeps the snapshot and drops the log entries it covers. A follower that needs one of those entries gets an `InstallSnapshot` instead: it loads the state, keeps any log suffix after the snapshot that still matches, and carries on with normal replication. A snapshot that goes unanswered is resent once per election timeout rather than on every heartbeat. The first demo runs showed leaders resending snapshots on every heartbeat to followers that were down; over 100 seeds that was 57,907 snapshots sent for 11,421 taken. Waiting an election timeout between tries cut it to 15,084 sent for 11,760 taken.

### Exactly once on top of at least once

Raft only promises an agreed order of log entries. A client that times out has no idea whether its command made it, so it retries, and the same append can land in the log twice. The key/value store keeps a session per client (the highest command number applied and its result) inside the replicated state, so a duplicate is answered from the session instead of running again. Sessions are part of the snapshot, so they survive compaction and restarts. Reads go through the log too, which makes them linearizable without any lease tricks.

### The simulator

`sim.Run` builds N servers and a set of clients and advances simulated milliseconds. Each millisecond it ticks every live node on tick boundaries, delivers due messages from a priority queue (each sent message gets a random 1 to 8 ms delay, 5% are dropped and 2% duplicated, so reordering is common), processes every node's `Ready` output, lets clients act, and maybe injects a fault: crash a random server or the leader (never more than a minority at once), restart one, split the cluster into two random sides, isolate the leader, or heal. At the end of the run faults stop, everything restarts and heals, and in-flight operations get time to finish.

Clients pick a key from a small set (so they fight over them), send the command to whoever they think leads, follow "not me, try n3" hints, and wait until the server applies the entry at the index they were given. If something else shows up at that index, the leader was deposed and they retry; if the server crashes or 400 ms pass, they retry elsewhere with the same command number.

Four checks run during the run, and the first failure stops it:

- **Election safety:** no two servers ever lead the same term.
- **Leader completeness:** when a server first leads a term, its log holds every entry any server has applied.
- **State machine safety:** no two servers ever apply different entries at the same index.
- **Monotonic commit:** a server's commit index never goes backwards (until it reboots).

After the run, every live server that applied up to the same index must hold byte-identical state, and the whole client history goes to the linearizability checker.

### Checking linearizability

Each operation becomes an interval from call to return on a logical clock. The history is linearizable if each operation can be given one instant inside its interval such that running them one at a time in that order reproduces every read. Operations on different keys never interact, so the checker splits by key. Then it walks a linked list of call and return events in time order: at a call whose effect fits the current state it tentatively linearizes the operation (removing its call and return from the list) and starts over; at a return whose call has not been linearized it backtracks. A cache of (set of linearized operations, state) pairs it has already explored, kept as a bitset plus the value, stops it from repeating work, which is what keeps it near-linear on real histories. Operations that never got an answer are pending: they may be placed anywhere after their call, including after everything else, which is the same as never having happened.

When a history fails, `linz.FirstFailure` binary searches for the shortest prefix (by call time) that cannot be linearized, so the CLI can point at the operation where things went wrong.

## Results

All numbers come from the demo runs below on a 4-core cloud machine; simulated time is free, so a 20-second run takes about 20 ms of real time.

**One run** (`raftsim run -seed 7 -duration 10`):

```text
     0s                                                5s                                                10s
n1   .............cc.......pppppppppppppppppppppppppppppppppppLLLLL.pppppppppppppppppppppp...........ppppp.
n2   ...............LLLLLLxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx..
n3   ..............ppppppppppppppppppp..ppppxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx.......xxxxxxxxxxxxxxxxxxxxxxx..
n4   ......................ppppppppppppppppppppppppppppppppppp.....ppppppppp........ppppppLLLLLLLLLL..pppp.
n5   ..LLLLLLLLLLL.ppppppppppppppppppp.ppppppppppppppppppppppp.....pppppppppLLLLLLLL.ppppp............ppppL
     L leader  . follower  p pre-candidate  c candidate  x down

seed 7: ok, 550 ops (0 pending), 6 leaders, max term 7, p50 12ms p99 1087ms
  client ops    550 completed, 20 retries, latency p50 12ms p90 20ms p99 1087ms
  network       8393 messages, 432 dropped, 171 duplicated, 678 lost to crashes and partitions
  faults        3 crashes, 6 partitions
  raft          6 leaders up to term 7, 2274 entries applied, 1906 durable writes
  snapshots     27 taken, 49 sent to lagging followers
  linearizable  yes (3 keys, 551 search steps)
```

The long `p` stretches are servers on the minority side of a partition: with pre-vote they keep asking and never get a yes, so their term never moves. Median latency is about one network round trip (one-way delays are 1 to 8 ms); the p99 is the operations that were in flight when a leader crashed and had to wait out an election.

**Sweeps** (`raftsim sweep`, 20 simulated seconds per seed, all with chaos, 5% loss and 2% duplication):

| Cluster | Seeds | Passed | Client ops checked | Leaders elected | Crashes | Partitions | Median p99 | Wall time |
|---------|-------|--------|--------------------|-----------------|---------|------------|------------|-----------|
| 3 nodes | 300 | 300 | 613,322 | 2,650 | 1,836 | 2,937 | 699 ms | 3.5 s |
| 5 nodes | 1,000 | 1,000 | 2,115,315 | 8,139 | 7,560 | 7,083 | 340 ms | 18.4 s |
| 7 nodes | 300 | 300 | 685,587 | 2,337 | 2,520 | 1,795 | 178 ms | 9.7 s |

Bigger clusters had better tail latency here. My guess is that one crash or a small partition is less likely to cut a 7-node leader off from its majority than a 3-node one, since the chaos picks its victims at random.

**Pre-vote** (`raftsim rejoin`): a follower is cut off from 1 s to 4 s.

```text
pre-vote off: n1 reached term 21 while cut off; 2 leaders, max term 22, p99 20ms
n1   ............ccccccccccccccccccccccccccccc...................
n5   .cLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL.LLLLLLLLLLLLLLLLLL

pre-vote on: n1 reached term 1 while cut off; 1 leader, max term 1, p99 19ms
n1   ............ppppppppppppppppppppppppppppp...................
n5   .pLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL
```

Without pre-vote the isolated server campaigns 20 times on its own; when it returns its term 21 forces the healthy leader to step down and the cluster holds a needless election (the gap in n5's lane). With pre-vote nobody notices it was gone.

**Injected bugs** (`raftsim bugs -seeds 300`):

| Bug | Caught | By |
|-----|--------|----|
| none | 0/300 | |
| `vote-any-log`: voters skip the "is your log up to date" check | 165/300 | leader completeness |
| `commit-prior-term`: count replicas for old-term entries, no no-op | 0/300 | |
| `no-dedup`: client sessions off | 281/300 | linearizability |

The election restriction bug is caught in more than half the seeds, always first by the leader completeness check, before any client could see wrong data. The missing sessions are invisible to every Raft invariant (the log is perfectly consistent; it just contains the same append twice) and only the linearizability checker sees it, as a read like `...4.91;4.91;`:

```text
key k0 has 597 ops; the history first becomes impossible at op 126:
   125  c4 append(k0, "4.91;") [773,777]
   126  c3 get(k0) -> "2.92;3.89;3.91;1.98;4.89;2.100;4.91;4.91;" [774,783]   <- no order of the operations explains this
```

The Figure 8 bug was caught in 0 of 300 random seeds even with the no-op removed, yet `TestFigure8` reproduces it deterministically in one short scripted test. The schedule needs a specific crash order across three terms, and random chaos almost never produces it. Random simulation finds a lot, but a scripted test for each known-dangerous schedule is still worth writing.

**Tests:** 60 tests, 98.5% statement coverage across all packages. They include unit tests for every message handler, the Figure 8 replay, 30 chaos seeds checked for safety and linearizability, a same-seed-same-run determinism test, and randomized histories for the linearizability checker (built from a real sequential execution, which must pass, and then corrupted, which must fail).

## What I learned

- The commit rule is the subtle part, not elections. "Committed means on a majority" is almost right, and the gap between that and "on a majority, in the leader's own term" is a whole figure of the paper. The no-op entry a new leader appends is what makes the strict rule practical.
- Duplicated and reordered messages are where hand-written handlers go wrong. Every reply has to be judged by its term and by what it says rather than by when it arrives: a late vote reply from a previous term, a stale `AppendEntries` rejection, a second copy of a success that already advanced `Match`.
- A Raft log being perfectly consistent says nothing about exactly-once semantics. Client retries plus no sessions produced a linearizability failure in 94% of seeds while every Raft invariant stayed green.
- A pure state machine plus a seeded simulator is an incredibly productive way to test distributed code. The first bug I hit (every node in the simulator thinking it was in a one-node cluster) took one seed and one printout to find, because the run replays identically every time.
- Building the cluster's peer list while still constructing the servers is an easy way to make every node elect itself. Order of initialization matters as much in simulators as in real systems.

## Ideas to extend

- ReadIndex reads, so a get does not need a log entry, and leader leases on top
- Membership changes (joint consensus or one-at-a-time) and leadership transfer
- A persistent `Storage` backed by a write-ahead file, crash-tested by truncating it at random points
- A network layer over real TCP to run three `raftsim` processes on one machine
- Shrinking: when a seed fails, automatically drop faults and operations until the smallest failing run remains
- Port the Jepsen-style nemesis schedules (clock skew does not apply here, but flapping partitions and bridge topologies do)

## Author

**Jashwanth Neela** · [GitHub](https://github.com/NJashwanth)
