package sim

import (
	"slices"
	"strings"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

func short(seed uint64) Options {
	o := Defaults()
	o.Seed = seed
	o.Duration = 8_000
	return o
}

func TestChaosSeedsStaySafe(t *testing.T) {
	for seed := uint64(1); seed <= 30; seed++ {
		r := Run(short(seed))
		if !r.OK() {
			t.Fatalf("%s\n%s\nbad key %s: %v", r.Summary(), r.Violation, r.Linearizable.BadKey, r.Linearizable.BadOps)
		}
		if r.Completed < 200 || r.Pending != 0 || r.Leaders < 2 || r.Crashes == 0 || r.Snapshots == 0 {
			t.Fatalf("seed %d did too little: %+v", seed, r.Summary())
		}
	}
}

func TestSameSeedSameRun(t *testing.T) {
	a, b := Run(short(9)), Run(short(9))
	if !slices.Equal(a.Events, b.Events) || !slices.Equal(a.History, b.History) || a.Messages != b.Messages {
		t.Fatal("a seed must replay exactly")
	}
	if c := Run(short(10)); slices.Equal(a.Events, c.Events) {
		t.Fatal("different seeds should differ")
	}
}

func TestCalmNetwork(t *testing.T) {
	o := short(1)
	o.Chaos, o.DropRate, o.DupRate = false, 0, 0
	r := Run(o)
	if !r.OK() || r.Leaders != 1 || r.MaxTerm != 1 || r.Retries != 0 || r.Percentile(0.99) > 30 {
		t.Fatalf("%s retries %d", r.Summary(), r.Retries)
	}
	if r.Dropped != 0 || r.Lost != 0 || r.Crashes != 0 {
		t.Fatal("nothing should be lost")
	}
}

// TestRejoinWithAndWithoutPreVote isolates a follower for three seconds. Without
// pre-vote it bumps its term over and over and deposes the leader when it
// returns; with pre-vote the cluster never notices.
func TestRejoinWithAndWithoutPreVote(t *testing.T) {
	for _, pv := range []bool{false, true} {
		o := short(3)
		o.Chaos, o.DropRate, o.DupRate = false, 0, 0
		o.PreVote, o.CheckQuorum = pv, pv
		s := New(o)
		s.Advance(1000)
		lead := s.Leader()
		victim := raft.NodeID(1)
		if victim == lead {
			victim = 2
		}
		s.Isolate(victim)
		s.Advance(4000)
		s.Heal()
		s.Advance(6000)
		r := s.Finish()
		if !r.OK() {
			t.Fatal(r.Violation)
		}
		if disrupted := r.Leaders > 1; disrupted == pv {
			t.Fatalf("preVote=%v: %d leaders, max term %d", pv, r.Leaders, r.MaxTerm)
		}
		if pv && r.MaxTerm != 1 {
			t.Fatalf("pre-vote should keep term 1, got %d", r.MaxTerm)
		}
	}
}

func TestInjectedBugsAreCaught(t *testing.T) {
	cases := []struct {
		name  string
		tweak func(*Options)
		check func(*Report) bool
	}{
		{"vote for any log", func(o *Options) { o.Unsafe.VoteAnyLog = true }, func(r *Report) bool { return r.Violation != "" }},
		{"no client sessions", func(o *Options) { o.NoDedup = true }, func(r *Report) bool { return !r.Linearizable.OK }},
	}
	for _, c := range cases {
		caught := 0
		for seed := uint64(1); seed <= 20; seed++ {
			o := short(seed)
			c.tweak(&o)
			if c.check(Run(o)) {
				caught++
			}
		}
		if caught < 5 {
			t.Errorf("%s: caught in only %d of 20 seeds", c.name, caught)
		}
	}
}

func TestReportsAndCharts(t *testing.T) {
	o := short(2)
	o.Duration = 2_000
	r := Run(o)
	if !strings.HasPrefix(r.Summary(), "seed 2: ok,") {
		t.Fatal(r.Summary())
	}
	chart := r.LaneChart(o.LaneMs)
	lines := strings.Split(chart, "\n")
	if len(lines) != 6 || !strings.HasPrefix(lines[0], "     0s") || !strings.HasPrefix(lines[1], "n1   ") || !strings.Contains(chart, "L") {
		t.Fatalf("chart:\n%s", chart)
	}
	if (&Report{}).Percentile(0.5) != 0 {
		t.Fatal("empty percentile")
	}
	bad := &Report{Violation: "x"}
	if !strings.Contains(bad.Summary(), "VIOLATION") {
		t.Fatal(bad.Summary())
	}
	bad = &Report{}
	bad.Linearizable.OK = true
	bad.Linearizable.Unknown = true
	if !strings.Contains(bad.Summary(), "budget") {
		t.Fatal(bad.Summary())
	}
	bad.Linearizable.OK = false
	if !strings.Contains(bad.Summary(), "NOT LINEARIZABLE") {
		t.Fatal(bad.Summary())
	}
}

func TestBadOptionsPanic(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic")
		}
	}()
	o := Defaults()
	o.Nodes = 0
	New(o)
}

func TestCorruptSnapshotIsAViolation(t *testing.T) {
	for _, data := range []string{"junk", `{"i":7}`} {
		o := short(1)
		o.Chaos = false
		s := New(o)
		s.Crash(1)
		s.Crash(1) // already down
		s.server(1).st.Snapshot = raft.Snapshot{Index: 1, Term: 1, Data: []byte(data)}
		s.Restart(1)
		s.Restart(1) // already up
		s.Advance(5)
		if r := s.Finish(); r.Violation == "" {
			t.Fatalf("snapshot %q was accepted", data)
		}
	}
}

func TestPanicsBecomeViolations(t *testing.T) {
	s := New(short(1))
	s.server(2).node = nil
	s.Advance(100)
	if !strings.Contains(s.rep.Violation, "panic") || s.Now() != 1 {
		t.Fatalf("%q at %d", s.rep.Violation, s.Now())
	}
}

func TestPartitionHelpers(t *testing.T) {
	o := short(4)
	o.Chaos = false
	s := New(o)
	s.Advance(500)
	if s.Node(s.Leader()).State() != raft.Leader {
		t.Fatal("leader lookup")
	}
	s.Partition([]raft.NodeID{1, 2})
	s.Heal()
	s.Heal() // nothing to heal: no event
	r := s.Finish()
	healed := 0
	for _, e := range r.Events {
		if strings.Contains(e, "healed") {
			healed++
		}
	}
	if r.Partitions != 1 || healed != 1 {
		t.Fatalf("partitions %d healed %d", r.Partitions, healed)
	}
	s.Crash(s.Leader())
	if s.Leader() != None && s.Node(s.Leader()).State() != raft.Leader {
		t.Fatal("crashed leader still reported")
	}
}
