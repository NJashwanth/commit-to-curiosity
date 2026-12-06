// Package sim runs a whole Raft cluster inside one deterministic simulation:
// simulated milliseconds, a network that delays, drops, duplicates and
// reorders messages, crashes and restarts that keep only what a node
// persisted, partitions that heal, and clients that time out and retry. It
// checks Raft's safety properties at every step and, at the end, whether the
// history the clients saw is linearizable. The same seed always gives the same
// run, so any failure can be replayed exactly.
package sim

import (
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/kv"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/linz"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

// Options describes one simulated run. Times are simulated milliseconds.
type Options struct {
	Nodes    int
	Seed     uint64
	Duration int64 // clients start new operations until this time
	Settle   int64 // after Duration: faults stop and in-flight operations get this long to finish

	Clients int
	Keys    int
	// ThinkTime is the most a client waits between operations.
	ThinkTime     int64
	ClientTimeout int64

	MinDelay, MaxDelay int64
	DropRate, DupRate  float64

	// Chaos turns on crashes, restarts and partitions. FaultEvery is the
	// mean time between faults.
	Chaos      bool
	FaultEvery int64

	TickMs        int64
	ElectionTick  int
	HeartbeatTick int
	PreVote       bool
	CheckQuorum   bool
	SnapshotEvery int // compact once this many entries are applied past the last snapshot
	Unsafe        raft.Unsafe
	NoDedup       bool

	LaneMs int64 // one character of the lane chart per this many ms
}

// Defaults returns a 5-node cluster with a lossy network and chaos on.
func Defaults() Options {
	return Options{
		Nodes: 5, Seed: 1, Duration: 20_000, Settle: 5_000,
		Clients: 4, Keys: 3, ThinkTime: 20, ClientTimeout: 400,
		MinDelay: 1, MaxDelay: 8, DropRate: 0.05, DupRate: 0.02,
		Chaos: true, FaultEvery: 800,
		TickMs: 10, ElectionTick: 10, HeartbeatTick: 2,
		PreVote: true, CheckQuorum: true, SnapshotEvery: 64,
		LaneMs: 100,
	}
}

// Report is what happened in a run.
type Report struct {
	Seed uint64
	// Violation is the first safety property that broke, or "".
	Violation string
	// Linearizable is the verdict on the client history.
	Linearizable linz.Result

	Ops, Completed, Pending, Retries int
	Latencies                        []int64 // ms, completed operations

	Leaders       int // distinct (term, leader) pairs
	MaxTerm       uint64
	Messages      int
	Dropped, Lost int
	Duplicated    int
	Snapshots     int // taken by state machines
	SnapsSent     int
	Crashes       int
	Partitions    int
	Writes        int // durable writes across all servers
	Applied       int // entries applied across all servers
	SimMs         int64

	Lanes   []string // per node: L leader, c candidate, p pre-candidate, . follower, x down
	Events  []string
	History []linz.Operation
}

// OK reports whether the run broke nothing.
func (r *Report) OK() bool { return r.Violation == "" && r.Linearizable.OK }

// Percentile returns the p-th percentile of completed-operation latency.
func (r *Report) Percentile(p float64) int64 {
	if len(r.Latencies) == 0 {
		return 0
	}
	l := slices.Clone(r.Latencies)
	slices.Sort(l)
	return l[min(len(l)-1, int(p*float64(len(l))))]
}

type server struct {
	id      raft.NodeID
	node    *raft.Node
	st      *raft.Storage
	store   *kv.Store
	up      bool
	gen     int
	group   int
	applied map[uint64]kv.Applied // what this incarnation applied, by index
	commit  uint64                // last commit seen this incarnation
}

type entryID struct {
	term uint64
	hash uint64
}

// Sim is one run in progress.
type Sim struct {
	opts    Options
	rng     *rand.Rand
	now     int64
	seq     int64
	clock   int64 // logical clock for history call/return stamps
	wire    wire
	servers []*server
	clients []*client
	rep     *Report

	leaders   map[uint64]raft.NodeID // term -> leader seen
	committed map[uint64]entryID     // index -> what was applied there
	nextFault int64
}

// Run simulates opts and reports.
func Run(opts Options) *Report {
	s := New(opts)
	s.run()
	return s.rep
}

// New builds a simulation without running it.
func New(opts Options) *Sim {
	if opts.Nodes < 1 || opts.MaxDelay < opts.MinDelay || opts.TickMs < 1 || opts.LaneMs < 1 {
		panic(fmt.Sprintf("sim: bad options %+v", opts))
	}
	s := &Sim{
		opts:      opts,
		rng:       rand.New(rand.NewPCG(opts.Seed, 0x5eed)),
		rep:       &Report{Seed: opts.Seed, Lanes: make([]string, opts.Nodes)},
		leaders:   map[uint64]raft.NodeID{},
		committed: map[uint64]entryID{},
	}
	for i := 1; i <= opts.Nodes; i++ {
		s.servers = append(s.servers, &server{id: raft.NodeID(i), st: raft.NewStorage()})
	}
	for _, srv := range s.servers {
		s.start(srv)
	}
	for i := 1; i <= opts.Clients; i++ {
		s.clients = append(s.clients, &client{id: uint64(i), nextAt: s.rng.Int64N(opts.ThinkTime + 1)})
	}
	s.nextFault = s.faultGap()
	return s
}

func (s *Sim) peers() []raft.NodeID {
	ids := make([]raft.NodeID, len(s.servers))
	for i := range ids {
		ids[i] = raft.NodeID(i + 1)
	}
	return ids
}

func (s *Sim) server(id raft.NodeID) *server { return s.servers[id-1] }

// start boots (or reboots) a server from whatever it persisted.
func (s *Sim) start(srv *server) {
	srv.gen++
	srv.node = raft.NewNode(raft.Config{
		ID: srv.id, Peers: s.peers(),
		ElectionTick: s.opts.ElectionTick, HeartbeatTick: s.opts.HeartbeatTick,
		PreVote: s.opts.PreVote, CheckQuorum: s.opts.CheckQuorum,
		Seed: s.opts.Seed*1_000_003 + uint64(srv.gen), Unsafe: s.opts.Unsafe,
	}, srv.st)
	srv.store = kv.New()
	srv.store.NoDedup = s.opts.NoDedup
	srv.applied = map[uint64]kv.Applied{}
	srv.commit = 0
	srv.up = true
}

func (s *Sim) event(format string, args ...any) {
	s.rep.Events = append(s.rep.Events, fmt.Sprintf("%7.3fs  ", float64(s.now)/1000)+fmt.Sprintf(format, args...))
}

func (s *Sim) violate(format string, args ...any) {
	if s.rep.Violation == "" {
		s.rep.Violation = fmt.Sprintf("t=%.3fs: ", float64(s.now)/1000) + fmt.Sprintf(format, args...)
		s.event("VIOLATION %s", s.rep.Violation)
	}
}

func (s *Sim) run() {
	end := s.opts.Duration + s.opts.Settle
	for ; s.now < end && s.rep.Violation == ""; s.now++ {
		s.stepGuarded()
		if s.now >= s.opts.Duration && s.allIdle() {
			break
		}
	}
	s.Finish()
}

// Advance runs the simulation up to simulated millisecond t, for scripted
// scenarios that crash or partition servers at chosen moments.
func (s *Sim) Advance(t int64) {
	for ; s.now < t && s.rep.Violation == ""; s.now++ {
		s.stepGuarded()
	}
}

// Now is the current simulated millisecond.
func (s *Sim) Now() int64 { return s.now }

// Node returns server id's current Raft node.
func (s *Sim) Node(id raft.NodeID) *raft.Node { return s.server(id).node }

// Leader returns the live leader with the highest term, or None.
func (s *Sim) Leader() raft.NodeID { return s.leader() }

// stepGuarded runs one millisecond; a panic inside Raft (which the unsafe
// switches can cause) is reported as a violation rather than crashing.
func (s *Sim) stepGuarded() {
	defer func() {
		if r := recover(); r != nil {
			s.violate("panic: %v", r)
		}
	}()
	s.step()
}

func (s *Sim) step() {
	if s.now%s.opts.TickMs == 0 {
		for _, srv := range s.servers {
			if srv.up {
				srv.node.Tick()
			}
		}
	}
	s.deliver()
	for _, srv := range s.servers {
		if srv.up {
			s.processReady(srv)
		}
	}
	s.checkLeaders()
	for _, c := range s.clients {
		s.stepClient(c)
	}
	if s.opts.Chaos {
		s.chaos()
	}
	if s.now%s.opts.LaneMs == 0 {
		s.sampleLanes()
	}
}

func (s *Sim) processReady(srv *server) {
	rd := srv.node.Ready()
	for _, m := range rd.Messages {
		if m.Type == raft.MsgSnap {
			s.rep.SnapsSent++
		}
		s.send(m)
	}
	if rd.Snapshot != nil {
		if err := srv.store.Restore(rd.Snapshot.Data); err != nil {
			s.violate("n%d: %v", srv.id, err)
			return
		}
		if srv.store.Index() != rd.Snapshot.Index {
			s.violate("n%d: snapshot at %d holds state for %d", srv.id, rd.Snapshot.Index, srv.store.Index())
		}
	}
	for _, e := range rd.Committed {
		a, err := srv.store.Apply(e)
		if err != nil {
			s.violate("n%d: %v", srv.id, err)
			return
		}
		srv.applied[e.Index] = a
		s.rep.Applied++
		s.checkApplied(srv, e)
	}
	if c := srv.node.Commit(); c < srv.commit {
		s.violate("n%d commit went backwards %d -> %d", srv.id, srv.commit, c)
	} else {
		srv.commit = c
	}
	if s.opts.SnapshotEvery > 0 && srv.store.Index()-srv.node.Log().SnapIndex() >= uint64(s.opts.SnapshotEvery) {
		idx := srv.store.Index()
		srv.node.Compact(idx, srv.store.Snapshot())
		s.rep.Snapshots++
		for i := range srv.applied {
			if i+256 < idx {
				delete(srv.applied, i)
			}
		}
	}
}

func hashData(b []byte) uint64 {
	h := fnv.New64a()
	if b == nil {
		h.Write([]byte{0xff}) // distinguish a no-op from an empty command
	}
	h.Write(b)
	return h.Sum64()
}

// checkApplied is State Machine Safety: no two servers ever apply different
// entries at the same index.
func (s *Sim) checkApplied(srv *server, e raft.Entry) {
	id := entryID{e.Term, hashData(e.Data)}
	if prev, ok := s.committed[e.Index]; ok && prev != id {
		s.violate("state machine safety: n%d applied term %d at index %d, another server applied term %d", srv.id, e.Term, e.Index, prev.term)
		return
	}
	s.committed[e.Index] = id
}

// checkLeaders is Election Safety (one leader per term) and Leader
// Completeness (a new leader holds every committed entry).
func (s *Sim) checkLeaders() {
	for _, srv := range s.servers {
		if !srv.up || srv.node.State() != raft.Leader {
			continue
		}
		term := srv.node.Term()
		if other, ok := s.leaders[term]; ok {
			if other != srv.id {
				s.violate("election safety: n%d and n%d both lead term %d", other, srv.id, term)
			}
			continue
		}
		s.leaders[term] = srv.id
		s.rep.Leaders++
		s.rep.MaxTerm = max(s.rep.MaxTerm, term)
		s.event("n%d leads term %d", srv.id, term)
		log := srv.node.Log()
		for i := log.SnapIndex() + 1; ; i++ {
			want, ok := s.committed[i]
			if !ok {
				break
			}
			t, ok := log.Term(i)
			if !ok || t != want.term {
				s.violate("leader completeness: n%d leads term %d without committed entry %d", srv.id, term, i)
				return
			}
		}
	}
}

func (s *Sim) allIdle() bool {
	for _, c := range s.clients {
		if c.cur != nil {
			return false
		}
	}
	return true
}

func (s *Sim) sampleLanes() {
	for i, srv := range s.servers {
		ch := "x"
		if srv.up {
			ch = map[raft.State]string{raft.Leader: "L", raft.Candidate: "c", raft.PreCandidate: "p", raft.Follower: "."}[srv.node.State()]
		}
		s.rep.Lanes[i] += ch
	}
}

// Finish ends the run and checks the client history. It returns the report.
func (s *Sim) Finish() *Report {
	s.rep.SimMs = s.now
	for _, srv := range s.servers {
		s.rep.Writes += srv.st.Writes
	}
	for _, c := range s.clients {
		if c.cur != nil {
			s.rep.History[c.cur.op].Pending = true
			s.rep.Pending++
		}
	}
	if s.rep.Violation == "" {
		s.checkConvergence()
	}
	s.rep.Linearizable = linz.Check(s.rep.History)
	if !s.rep.Linearizable.OK {
		s.event("NOT LINEARIZABLE on key %s", s.rep.Linearizable.BadKey)
	}
	return s.rep
}

// checkConvergence compares the state of every live server that applied up to
// the same index: they must be byte-identical.
func (s *Sim) checkConvergence() {
	seen := map[uint64]string{}
	for _, srv := range s.servers {
		if !srv.up {
			continue
		}
		snap := string(srv.store.Snapshot())
		if prev, ok := seen[srv.store.Index()]; ok && prev != snap {
			s.violate("replicas diverged at index %d", srv.store.Index())
			return
		}
		seen[srv.store.Index()] = snap
	}
}

// Summary is a one-line description of the run.
func (r *Report) Summary() string {
	verdict := "ok"
	switch {
	case r.Violation != "":
		verdict = "VIOLATION"
	case !r.Linearizable.OK:
		verdict = "NOT LINEARIZABLE"
	case r.Linearizable.Unknown:
		verdict = "ok (checker budget hit)"
	}
	return fmt.Sprintf("seed %d: %s, %d ops (%d pending), %s, max term %d, p50 %dms p99 %dms",
		r.Seed, verdict, r.Completed, r.Pending, Plural(r.Leaders, "leader"), r.MaxTerm, r.Percentile(0.5), r.Percentile(0.99))
}

// Plural formats a count with its noun, adding an s unless the count is 1.
func Plural(n int, noun string) string {
	if n == 1 {
		return "1 " + noun
	}
	return fmt.Sprintf("%d %ss", n, noun)
}

// LaneChart renders the lanes with a time ruler every second.
func (r *Report) LaneChart(laneMs int64) string {
	var b strings.Builder
	width := 0
	for _, l := range r.Lanes {
		width = max(width, len(l))
	}
	per := int(1000 / laneMs)
	b.WriteString("     ")
	for i := 0; i < width; i += per * 5 {
		label := fmt.Sprintf("%ds", i/per)
		b.WriteString(label + strings.Repeat(" ", max(1, per*5-len(label))))
	}
	b.WriteString("\n")
	for i, l := range r.Lanes {
		fmt.Fprintf(&b, "n%-3d %s\n", i+1, l)
	}
	return strings.TrimRight(b.String(), "\n")
}
