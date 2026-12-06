package raft

import (
	"strings"
	"testing"
)

func TestConfigValidation(t *testing.T) {
	mustPanic(t, "HeartbeatTick", func() {
		NewNode(Config{ID: 1, Peers: []NodeID{1}, ElectionTick: 2, HeartbeatTick: 2}, NewStorage())
	})
	mustPanic(t, "not in peers", func() { NewNode(Config{ID: 4, Peers: []NodeID{1, 2}}, NewStorage()) })
	n := NewNode(Config{ID: 1, Peers: []NodeID{1}}, NewStorage())
	if n.cfg.ElectionTick != 10 || n.cfg.HeartbeatTick != 1 || n.cfg.MaxEntriesPerMsg != 64 {
		t.Fatalf("defaults %+v", n.cfg)
	}
	if n.Progress(1) != nil || n.ID() != 1 || n.Lead() != None {
		t.Fatal("fresh follower")
	}
	if State(9).String() != "State(9)" || PreCandidate.String() != "pre-candidate" {
		t.Fatal("state names")
	}
}

func TestSingleNodeElectsItselfAndCommits(t *testing.T) {
	tn := newTestNet(t, 1, nil)
	tn.campaign(1)
	n := tn.nodes[1]
	if n.State() != Leader || n.Term() != 1 {
		t.Fatalf("%v", n)
	}
	tn.propose(1, "x")
	if n.Commit() != 2 || tn.data(1) != "x" {
		t.Fatalf("commit %d data %q", n.Commit(), tn.data(1))
	}
	if !strings.Contains(n.String(), "leader t1") {
		t.Fatal(n.String())
	}
}

func TestThreeNodeElection(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	if tn.nodes[1].State() != Leader {
		t.Fatalf("n1 %v", tn.nodes[1])
	}
	for _, id := range []NodeID{2, 3} {
		n := tn.nodes[id]
		if n.State() != Follower || n.Term() != 1 || n.Lead() != 1 || n.Storage().Vote != 1 {
			t.Fatalf("n%d %v vote %d", id, n, n.Storage().Vote)
		}
	}
	if tn.nodes[1].Elections != 1 {
		t.Fatal("election count")
	}
	// The leader's no-op commits everywhere.
	tn.tick(1)
	for _, id := range tn.ids {
		if tn.nodes[id].Commit() != 1 {
			t.Fatalf("n%d commit %d", id, tn.nodes[id].Commit())
		}
	}
}

func TestRandomizedTimeoutsElectALeader(t *testing.T) {
	for seed := uint64(1); seed <= 20; seed++ {
		tn := newTestNet(t, 5, func(c *Config) { c.Seed = seed })
		l := tn.mustLeader()
		tn.tick(5)
		if tn.leader() != l {
			t.Fatalf("seed %d: leader changed with a healthy network", seed)
		}
	}
}

func TestVoteOncePerTermSurvivesRestart(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	n3 := tn.nodes[3]
	n3.Step(Message{Type: MsgVote, From: 1, To: 3, Term: 1})
	tn.nodes[3].Ready()
	tn.crash(3)
	tn.start(3) // same storage, fresh node
	n3 = tn.nodes[3]
	if n3.Term() != 1 || n3.Storage().Vote != 1 {
		t.Fatalf("restart lost hard state: %v vote %d", n3, n3.Storage().Vote)
	}
	n3.Step(Message{Type: MsgVote, From: 2, To: 3, Term: 1})
	rd := n3.Ready()
	if len(rd.Messages) != 1 || !rd.Messages[0].Reject {
		t.Fatalf("second vote in a term must be rejected: %+v", rd.Messages)
	}
	n3.Step(Message{Type: MsgVote, From: 1, To: 3, Term: 1})
	rd = n3.Ready()
	if rd.Messages[0].Reject {
		t.Fatal("re-voting for the same candidate is fine")
	}
}

// buildStaleNode makes n1 leader, isolates n3, and commits entries that n3 misses.
func buildStaleNode(t *testing.T, tweak func(*Config)) *testNet {
	tn := newTestNet(t, 3, tweak)
	tn.campaign(1)
	tn.isolate(3)
	tn.propose(1, "a")
	tn.propose(1, "b")
	tn.heal()
	tn.crash(1)
	return tn
}

func TestElectionRestriction(t *testing.T) {
	tn := buildStaleNode(t, nil)
	tn.campaign(3)
	if tn.nodes[3].State() == Leader {
		t.Fatal("n3 is missing committed entries and must not win")
	}
	if tn.nodes[2].Storage().Vote == 3 {
		t.Fatal("n2 voted for a stale log")
	}
	tn.campaign(2)
	if tn.nodes[2].State() != Leader {
		t.Fatalf("n2 should win: %v", tn.nodes[2])
	}
	tn.tick(2)
	if tn.data(3) != "ab" {
		t.Fatalf("n3 applied %q", tn.data(3))
	}
}

func TestUnsafeVoteAnyLogLosesCommittedEntries(t *testing.T) {
	tn := buildStaleNode(t, func(c *Config) { c.Unsafe.VoteAnyLog = true })
	tn.campaign(3)
	if tn.nodes[3].State() != Leader {
		t.Fatal("with the bug the stale node wins")
	}
	// n2 had committed a and b at index 2 and 3; the new leader has neither.
	if tn.nodes[2].Commit() != 3 || tn.nodes[3].Log().LastIndex() != 2 {
		t.Fatalf("n2 %v, n3 %v", tn.nodes[2], tn.nodes[3])
	}
	if term, _ := tn.nodes[3].Log().Term(2); term != 2 {
		t.Fatal("index 2 on the new leader is its own no-op, not the committed entry")
	}
}

func TestPreVoteStopsADisruptiveRejoin(t *testing.T) {
	for _, preVote := range []bool{false, true} {
		tn := newTestNet(t, 3, func(c *Config) { c.PreVote = preVote })
		tn.campaign(1)
		tn.isolate(3)
		tn.tick(100) // n3 keeps timing out on its own
		tn.heal()
		tn.tick(30)
		n1 := tn.nodes[1]
		disrupted := n1.Term() > 2 || tn.nodes[3].Term() > 2
		if disrupted == preVote {
			t.Fatalf("preVote=%v: n1 %v, n3 %v", preVote, n1, tn.nodes[3])
		}
		if preVote && (n1.State() != Leader || tn.nodes[3].Term() != n1.Term()) {
			t.Fatalf("with pre-vote n1 stays leader: %v / %v", n1, tn.nodes[3])
		}
	}
}

func TestPreVoteRespectsLeaderStickiness(t *testing.T) {
	tn := newTestNet(t, 3, func(c *Config) { c.PreVote = true })
	tn.campaign(1)
	// n2 just heard from the leader, so it refuses to help n3.
	tn.nodes[2].Step(Message{Type: MsgPreVote, From: 3, To: 2, Term: 2, LastIndex: 9, LastTerm: 9})
	rd := tn.nodes[2].Ready()
	if !rd.Messages[0].Reject || rd.Messages[0].Term != 1 {
		t.Fatalf("got %+v", rd.Messages[0])
	}
	if tn.nodes[2].Term() != 1 {
		t.Fatal("a pre-vote must not change the term")
	}
	// A pre-vote from an older term is refused with our term.
	tn.nodes[2].Step(Message{Type: MsgPreVote, From: 3, To: 2, Term: 0})
	if rd := tn.nodes[2].Ready(); len(rd.Messages) != 1 || !rd.Messages[0].Reject {
		t.Fatalf("stale pre-vote %+v", rd.Messages)
	}
}

func TestPreCandidateIgnoresLateAndLosesOnRejects(t *testing.T) {
	tn := newTestNet(t, 3, func(c *Config) { c.PreVote = true })
	n := tn.nodes[1]
	for n.State() != PreCandidate {
		n.Tick()
	}
	n.Ready()
	// A real vote reply means nothing to a pre-candidate.
	n.Step(Message{Type: MsgVoteResp, From: 2, To: 1, Term: 0})
	if n.State() != PreCandidate {
		t.Fatal("late vote reply changed state")
	}
	n.Step(Message{Type: MsgPreVoteResp, From: 2, To: 1, Term: 0, Reject: true})
	n.Step(Message{Type: MsgPreVoteResp, From: 3, To: 1, Term: 0, Reject: true})
	if n.State() != Follower || n.Term() != 0 {
		t.Fatalf("lost pre-vote should leave term alone: %v", n)
	}
	// A rejection carrying a newer term moves us to that term.
	n.Step(Message{Type: MsgPreVoteResp, From: 2, To: 1, Term: 5, Reject: true})
	if n.Term() != 5 {
		t.Fatal("newer term in a reject")
	}
}

func TestCandidateLosesAndStepsDown(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	n := tn.nodes[1]
	for n.State() != Candidate {
		n.Tick()
	}
	n.Ready()
	n.Step(Message{Type: MsgVoteResp, From: 2, To: 1, Term: 1, Reject: true})
	n.Step(Message{Type: MsgVoteResp, From: 3, To: 1, Term: 1, Reject: true})
	if n.State() != Follower || n.Term() != 1 {
		t.Fatalf("%v", n)
	}
	// A candidate that hears from the term's leader becomes its follower.
	for n.State() != Candidate {
		n.Tick()
	}
	n.Step(Message{Type: MsgApp, From: 2, To: 1, Term: n.Term()})
	if n.State() != Follower || n.Lead() != 2 {
		t.Fatalf("%v", n)
	}
}

func TestCheckQuorumDeposesAPartitionedLeader(t *testing.T) {
	for _, cq := range []bool{false, true} {
		tn := newTestNet(t, 3, func(c *Config) { c.CheckQuorum = cq })
		tn.campaign(1)
		tn.isolate(1)
		tn.tick(25)
		if stillLeads := tn.nodes[1].State() == Leader; stillLeads == cq {
			t.Fatalf("checkQuorum=%v: n1 %v", cq, tn.nodes[1])
		}
	}
}

func TestStaleLeaderLearnsNewTerm(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.isolate(1)
	tn.campaign(2)
	if tn.nodes[2].State() != Leader {
		t.Fatal("n2 should lead term 2")
	}
	tn.heal()
	tn.tick(1) // n1's heartbeat reaches n3, which answers with term 2
	if tn.nodes[1].State() != Follower || tn.nodes[1].Term() != 2 {
		t.Fatalf("n1 %v", tn.nodes[1])
	}
}

func TestReplicationAndProposeOnFollower(t *testing.T) {
	tn := newTestNet(t, 5, nil)
	tn.campaign(1)
	for _, s := range []string{"a", "b", "c"} {
		tn.propose(1, s)
	}
	tn.tick(1)
	for _, id := range tn.ids {
		if got := tn.data(id); got != "abc" {
			t.Fatalf("n%d applied %q", id, got)
		}
	}
	if _, _, ok := tn.nodes[2].Propose([]byte("x")); ok {
		t.Fatal("followers must refuse proposals")
	}
	idx, term, _ := tn.nodes[1].Propose(nil)
	tn.flush()
	if e := tn.nodes[1].Log().Entry(idx); e.Data == nil || e.Term != term {
		t.Fatal("a nil proposal is stored as empty data, not a no-op")
	}
}

func TestDivergentLogIsRepaired(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.propose(1, "a")
	tn.isolate(1)
	// n1 accepts entries it can never commit.
	for _, s := range []string{"x", "y", "z"} {
		tn.nodes[1].Propose([]byte(s))
	}
	tn.flush()
	tn.campaign(2)
	tn.propose(2, "b")
	tn.propose(2, "c")
	tn.heal()
	tn.tick(3)
	for _, id := range tn.ids {
		if got := tn.data(id); got != "abc" {
			t.Fatalf("n%d applied %q", id, got)
		}
	}
	l1, l2 := tn.nodes[1].Log(), tn.nodes[2].Log()
	if l1.LastIndex() != l2.LastIndex() || l1.LastTerm() != l2.LastTerm() {
		t.Fatal("logs should match after repair")
	}
}

func TestConflictHintsSkipWholeTerms(t *testing.T) {
	// The follower has 50 entries from a term the leader never saw. One
	// reject is enough to skip them all.
	st := NewStorage()
	st.Term = 3
	st.append(Entry{Term: 1, Index: 1})
	for i := uint64(2); i <= 51; i++ {
		st.append(Entry{Term: 2, Index: i})
	}
	f := NewNode(Config{ID: 2, Peers: []NodeID{1, 2}}, st)
	f.Step(Message{Type: MsgApp, From: 1, To: 2, Term: 3, PrevIndex: 60, PrevTerm: 3})
	r := f.Ready().Messages[0]
	if !r.Reject || r.ConflictIndex != 52 || r.ConflictTerm != 0 {
		t.Fatalf("short log hint %+v", r)
	}
	f.Step(Message{Type: MsgApp, From: 1, To: 2, Term: 3, PrevIndex: 51, PrevTerm: 3})
	r = f.Ready().Messages[0]
	if !r.Reject || r.ConflictIndex != 2 || r.ConflictTerm != 2 {
		t.Fatalf("conflict hint %+v", r)
	}
	f.Step(Message{Type: MsgApp, From: 1, To: 2, Term: 3, PrevIndex: 1, PrevTerm: 1,
		Entries: []Entry{{Term: 3, Index: 2, Data: []byte("n")}}, Commit: 2})
	r = f.Ready().Messages[0]
	if r.Reject || r.Match != 2 || f.Log().LastIndex() != 2 || f.Commit() != 2 {
		t.Fatalf("after repair %+v, %v", r, f)
	}
	// An append below the commit index is answered with the commit index.
	f.Step(Message{Type: MsgApp, From: 1, To: 2, Term: 3, PrevIndex: 0, PrevTerm: 0})
	if r := f.Ready().Messages[0]; r.Reject || r.Match != 2 {
		t.Fatalf("below commit %+v", r)
	}
}

func TestLeaderBacksOffUsingHints(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.crash(3)
	for i := 0; i < 200; i++ {
		tn.nodes[1].Propose([]byte{'a'})
	}
	tn.flush()
	tn.start(3)
	tn.sent = nil
	tn.tick(10)
	if got := len(tn.data(3)); got != 200 {
		t.Fatalf("n3 applied %d entries", got)
	}
	// 201 entries at 64 per message is 4 appends with entries; the reject
	// costs one more round trip, not 200.
	if rejects := countRejects(tn.sent); rejects > 2 {
		t.Fatalf("%d rejects", rejects)
	}
	pr := tn.nodes[1].Progress(3)
	if pr.Match != 201 || pr.Probe {
		t.Fatalf("progress %+v", pr)
	}
}

func countRejects(ms []Message) int {
	c := 0
	for _, m := range ms {
		if m.Type == MsgAppResp && m.Reject {
			c++
		}
	}
	return c
}

func TestLostAppendsAreResent(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.tick(1)
	dropped := 0
	tn.drop = func(m Message) bool {
		if m.Type == MsgApp && m.To == 3 && len(m.Entries) > 0 && dropped < 3 {
			dropped++
			return true
		}
		return false
	}
	for _, s := range []string{"a", "b", "c"} {
		tn.propose(1, s)
	}
	tn.tick(5)
	if tn.data(3) != "abc" {
		t.Fatalf("n3 applied %q after drops", tn.data(3))
	}
}

func TestCommitOnlyCountsCurrentTerm(t *testing.T) {
	for _, unsafe := range []bool{false, true} {
		st := NewStorage()
		st.Term = 2
		st.append(Entry{Term: 1, Index: 1}, Entry{Term: 2, Index: 2})
		n := NewNode(Config{ID: 1, Peers: []NodeID{1, 2, 3}, Unsafe: Unsafe{CommitPriorTerm: unsafe}}, st)
		n.becomeCandidate() // term 3
		n.becomeLeader()    // appends a term-3 no-op at index 3
		n.Ready()
		// n2 acknowledges index 2 (term 2) but not the no-op yet.
		n.Step(Message{Type: MsgAppResp, From: 2, To: 1, Term: 3, Match: 2})
		if committed := n.Commit() == 2; committed != unsafe {
			t.Fatalf("unsafe=%v: commit %d", unsafe, n.Commit())
		}
		n.Step(Message{Type: MsgAppResp, From: 2, To: 1, Term: 3, Match: 3})
		if n.Commit() != 3 {
			t.Fatal("own-term entry commits and carries the rest")
		}
		n.Step(Message{Type: MsgAppResp, From: 9, To: 1, Term: 3}) // unknown peer
	}
}

func TestCrashRestartReplays(t *testing.T) {
	tn := newTestNet(t, 3, nil)
	tn.campaign(1)
	tn.propose(1, "a")
	tn.propose(1, "b")
	tn.tick(1)
	tn.crash(2)
	tn.start(2)
	if tn.nodes[2].Commit() != 0 || tn.nodes[2].Log().LastIndex() != 3 {
		t.Fatalf("restarted %v", tn.nodes[2])
	}
	tn.tick(2)
	if tn.data(2) != "ab" {
		t.Fatalf("replayed %q", tn.data(2))
	}
}

// TestFigure8 replays Figure 8 of the Raft paper. A leader that counts
// replicas of an entry from an earlier term and commits it can see that entry
// overwritten by a later leader. The real rule (only commit entries from the
// current term by counting) makes the same schedule harmless.
func TestFigure8(t *testing.T) {
	for _, buggy := range []bool{false, true} {
		tn := newTestNet(t, 5, func(c *Config) {
			c.Unsafe = Unsafe{SkipNoop: true, CommitPriorTerm: buggy}
		})
		elect := func(id NodeID) {
			for tn.nodes[id].State() != Leader {
				tn.campaign(id)
			}
		}
		elect(1)
		tn.propose(1, "x")
		tn.tick(1) // index 1 is committed everywhere

		// (a) S1 leads and gets entry 2 only as far as S2.
		tn.isolate(1)
		tn.cut[[2]NodeID{1, 2}], tn.cut[[2]NodeID{2, 1}] = false, false
		tn.propose(1, "a")
		tn.crash(1)
		tn.heal()
		// (b) S5 wins with votes from S3 and S4 and takes a different entry 2.
		elect(5)
		tn.isolate(5)
		tn.propose(5, "b")
		tn.crash(5)
		tn.heal()
		// (c) S1 comes back, wins a later term and spreads its old entry 2 to
		// a majority, but none of its commit messages get out.
		tn.start(1)
		tn.drop = func(m Message) bool { return m.From == 1 && m.Type == MsgApp && m.Commit >= 2 }
		elect(1)
		tn.flush()
		s1Commit := tn.nodes[1].Commit()
		tn.drop = nil
		tn.crash(1)
		// (d) S5 restarts and wins: its last term beats the term of S1's entry.
		tn.start(5)
		elect(5)
		tn.propose(5, "c")
		tn.tick(2)

		a1, a2 := tn.data(1), tn.data(2)
		if buggy {
			if s1Commit != 2 || a1 != "xa" || a2 != "xbc" {
				t.Fatalf("bug should commit entry 2 on S1 and lose it: commit %d, S1 %q, S2 %q", s1Commit, a1, a2)
			}
		} else if s1Commit != 0 || a1 != "" || a2 != "xbc" {
			// S1 restarted with commit 0 and, without an entry of its own
			// term, may not commit anything, so entry 2 was never applied.
			t.Fatalf("safe rule: commit %d, S1 %q, S2 %q", s1Commit, a1, a2)
		}
	}
}
