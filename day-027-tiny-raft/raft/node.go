package raft

import (
	"fmt"
	"math/rand/v2"
	"slices"
)

// State is a node's role.
type State int

const (
	Follower State = iota
	PreCandidate
	Candidate
	Leader
)

func (s State) String() string {
	switch s {
	case Follower:
		return "follower"
	case PreCandidate:
		return "pre-candidate"
	case Candidate:
		return "candidate"
	case Leader:
		return "leader"
	}
	return fmt.Sprintf("State(%d)", int(s))
}

// Unsafe switches deliberately break Raft. They exist so the simulator can
// show that its checks catch real bugs; never set them otherwise.
type Unsafe struct {
	// VoteAnyLog drops the election restriction: voters ignore whether the
	// candidate's log is at least as up to date as theirs.
	VoteAnyLog bool
	// CommitPriorTerm lets a leader commit an entry from an earlier term just
	// because a majority stores it (the Figure 8 bug in the Raft paper).
	CommitPriorTerm bool
	// SkipNoop stops a new leader from appending a no-op entry in its own
	// term. On its own that only delays commits; together with
	// CommitPriorTerm it opens the window Figure 8 describes.
	SkipNoop bool
}

// Config holds a node's identity and timing. Times are in ticks.
type Config struct {
	ID    NodeID
	Peers []NodeID // every member, including ID
	// ElectionTick is the minimum election timeout. Each follower picks a
	// random timeout in [ElectionTick, 2*ElectionTick) so that split votes
	// resolve themselves.
	ElectionTick int
	// HeartbeatTick is how often a leader sends AppendEntries with or
	// without entries.
	HeartbeatTick int
	// PreVote makes a would-be candidate ask "would you vote for me?" before
	// bumping its term, so a node that was cut off cannot depose a healthy
	// leader when it comes back.
	PreVote bool
	// CheckQuorum makes a leader step down when it has not heard from a
	// majority for an election timeout, so a partitioned leader stops
	// believing it leads.
	CheckQuorum bool
	// MaxEntriesPerMsg caps how many entries one AppendEntries carries.
	MaxEntriesPerMsg int
	// Seed seeds the randomized election timeouts.
	Seed   uint64
	Unsafe Unsafe
}

// Progress is the leader's view of one follower.
type Progress struct {
	Match uint64 // highest index known to be replicated there
	Next  uint64 // next index to send
	// Probe means the leader does not know where the follower's log matches
	// its own, so it sends one AppendEntries per heartbeat and waits. Once a
	// reply succeeds it switches to replicate mode and streams entries,
	// advancing Next before replies arrive.
	Probe  bool
	Paused bool // probe message in flight
	// SnapWait counts down the ticks before a snapshot that got no answer is
	// sent again. Snapshots are big, so they are not resent every heartbeat.
	SnapWait int
	Active   bool // heard from since the last quorum check
}

// Node is one Raft server.
type Node struct {
	cfg   Config
	id    NodeID
	peers []NodeID
	st    *Storage
	rng   *rand.Rand

	state  State
	lead   NodeID
	commit uint64
	// applied is how far the application has been handed entries.
	applied uint64

	electionElapsed   int
	heartbeatElapsed  int
	randomizedTimeout int

	votes map[NodeID]bool
	prs   map[NodeID]*Progress

	msgs        []Message
	pendingSnap *Snapshot

	// Stats.
	Elections int // campaigns that got as far as a real vote
}

// NewNode builds a node on top of st, which is empty for a new server or holds
// what a crashed server had persisted.
func NewNode(cfg Config, st *Storage) *Node {
	if cfg.ElectionTick <= 0 {
		cfg.ElectionTick = 10
	}
	if cfg.HeartbeatTick <= 0 {
		cfg.HeartbeatTick = 1
	}
	if cfg.HeartbeatTick >= cfg.ElectionTick {
		panic("raft: HeartbeatTick must be less than ElectionTick")
	}
	if cfg.MaxEntriesPerMsg <= 0 {
		cfg.MaxEntriesPerMsg = 64
	}
	peers := slices.Clone(cfg.Peers)
	slices.Sort(peers)
	if !slices.Contains(peers, cfg.ID) || cfg.ID == None {
		panic(fmt.Sprintf("raft: id %d is not in peers %v", cfg.ID, peers))
	}
	n := &Node{
		cfg:   cfg,
		id:    cfg.ID,
		peers: peers,
		st:    st,
		rng:   rand.New(rand.NewPCG(cfg.Seed, uint64(cfg.ID))),
	}
	n.becomeFollower(st.Term, None)
	// Everything in the snapshot is committed; the rest of the commit index
	// is relearned from the leader.
	n.commit = st.Snapshot.Index
	n.applied = st.Snapshot.Index
	if st.Snapshot.Index > 0 {
		snap := st.Snapshot
		n.pendingSnap = &snap
	}
	return n
}

// ID returns the node's id.
func (n *Node) ID() NodeID { return n.id }

// State returns the node's current role.
func (n *Node) State() State { return n.state }

// Term returns the current term.
func (n *Node) Term() uint64 { return n.st.Term }

// Lead returns who the node believes leads its term (None if unknown).
func (n *Node) Lead() NodeID { return n.lead }

// Commit returns the commit index.
func (n *Node) Commit() uint64 { return n.commit }

// Applied returns how far entries have been handed to the application.
func (n *Node) Applied() uint64 { return n.applied }

// Storage returns the node's durable state.
func (n *Node) Storage() *Storage { return n.st }

// Log returns the node's log.
func (n *Node) Log() *Log { return &n.st.Log }

// Progress returns the leader's view of peer id (nil unless leader).
func (n *Node) Progress(id NodeID) *Progress {
	if n.prs == nil {
		return nil
	}
	return n.prs[id]
}

func (n *Node) String() string {
	return fmt.Sprintf("n%d %s t%d lead=%d last=%d commit=%d", n.id, n.state, n.st.Term, n.lead, n.st.Log.LastIndex(), n.commit)
}

func (n *Node) quorum() int { return len(n.peers)/2 + 1 }

// Tick advances the node's logical clock by one tick.
func (n *Node) Tick() {
	if n.state == Leader {
		n.tickHeartbeat()
		return
	}
	n.electionElapsed++
	if n.electionElapsed >= n.randomizedTimeout {
		n.electionElapsed = 0
		n.campaign()
	}
}

func (n *Node) tickHeartbeat() {
	n.heartbeatElapsed++
	n.electionElapsed++
	for _, pr := range n.prs {
		if pr.SnapWait > 0 {
			pr.SnapWait--
		}
	}
	if n.cfg.CheckQuorum && n.electionElapsed >= n.cfg.ElectionTick {
		n.electionElapsed = 0
		if !n.quorumActive() {
			n.becomeFollower(n.st.Term, None)
			return
		}
	}
	if n.heartbeatElapsed >= n.cfg.HeartbeatTick {
		n.heartbeatElapsed = 0
		for _, pr := range n.prs {
			if pr.SnapWait == 0 {
				pr.Paused = false
			}
		}
		n.bcastAppend()
	}
}

// quorumActive reports whether a majority (counting the leader) has been heard
// from since the last check, and resets the marks.
func (n *Node) quorumActive() bool {
	active := 0
	for _, id := range n.peers {
		if id == n.id || n.prs[id].Active {
			active++
		}
		n.prs[id].Active = false
	}
	return active >= n.quorum()
}

func (n *Node) reset() {
	n.lead = None
	n.electionElapsed = 0
	n.heartbeatElapsed = 0
	n.randomizedTimeout = n.cfg.ElectionTick + n.rng.IntN(n.cfg.ElectionTick)
	n.votes = map[NodeID]bool{}
	n.prs = nil
}

func (n *Node) becomeFollower(term uint64, lead NodeID) {
	if term != n.st.Term {
		n.st.setHardState(term, None)
	}
	n.reset()
	n.state = Follower
	n.lead = lead
}

func (n *Node) becomePreCandidate() {
	// A pre-candidate keeps its term and its vote: nothing is persisted.
	n.reset()
	n.state = PreCandidate
}

func (n *Node) becomeCandidate() {
	n.st.setHardState(n.st.Term+1, n.id)
	n.reset()
	n.state = Candidate
	n.Elections++
}

func (n *Node) becomeLeader() {
	n.reset()
	n.state = Leader
	n.lead = n.id
	n.prs = map[NodeID]*Progress{}
	last := n.st.Log.LastIndex()
	for _, id := range n.peers {
		n.prs[id] = &Progress{Next: last + 1, Probe: true}
	}
	n.prs[n.id].Match = last
	// A no-op in the new term lets the leader commit whatever earlier terms
	// left behind, since it may only count replicas for its own term.
	if !n.cfg.Unsafe.SkipNoop {
		n.appendEntry(nil)
	}
	n.bcastAppend()
}

// campaign starts a (pre-)election.
func (n *Node) campaign() {
	if n.cfg.PreVote {
		n.becomePreCandidate()
		n.requestVotes(MsgPreVote, n.st.Term+1)
		return
	}
	n.becomeCandidate()
	n.requestVotes(MsgVote, n.st.Term)
}

func (n *Node) requestVotes(t MsgType, term uint64) {
	resp := MsgVoteResp
	if t == MsgPreVote {
		resp = MsgPreVoteResp
	}
	if won, _ := n.poll(n.id, resp, true); won {
		n.wonVote(resp)
		return
	}
	for _, id := range n.peers {
		if id == n.id {
			continue
		}
		n.send(Message{Type: t, To: id, Term: term, LastIndex: n.st.Log.LastIndex(), LastTerm: n.st.Log.LastTerm()})
	}
}

// poll records a vote and reports whether the election is now won or lost.
func (n *Node) poll(from NodeID, t MsgType, granted bool) (won, lost bool) {
	if _, seen := n.votes[from]; !seen {
		n.votes[from] = granted
	}
	yes, no := 0, 0
	for _, g := range n.votes {
		if g {
			yes++
		} else {
			no++
		}
	}
	return yes >= n.quorum(), no >= n.quorum()
}

func (n *Node) wonVote(t MsgType) {
	if t == MsgPreVoteResp {
		n.becomeCandidate()
		n.requestVotes(MsgVote, n.st.Term)
		return
	}
	n.becomeLeader()
}

// Step feeds one message into the node.
func (n *Node) Step(m Message) {
	switch {
	case m.Term > n.st.Term:
		switch {
		case m.Type == MsgPreVote:
			// A pre-vote never changes our term.
		case m.Type == MsgPreVoteResp && !m.Reject:
			// The term on a granted pre-vote is the one we asked about.
		default:
			lead := None
			if m.Type == MsgApp || m.Type == MsgSnap {
				lead = m.From
			}
			n.becomeFollower(m.Term, lead)
		}
	case m.Term < n.st.Term:
		switch m.Type {
		case MsgApp, MsgSnap:
			// Tell a stale leader about the newer term so it steps down.
			n.send(Message{Type: MsgAppResp, To: m.From, Reject: true})
		case MsgPreVote:
			n.send(Message{Type: MsgPreVoteResp, To: m.From, Reject: true})
		}
		return
	}

	if m.Type == MsgPreVote || m.Type == MsgVote {
		n.handleVote(m)
		return
	}
	switch n.state {
	case Follower:
		n.stepFollower(m)
	case PreCandidate, Candidate:
		n.stepCandidate(m)
	case Leader:
		n.stepLeader(m)
	}
}

func (n *Node) handleVote(m Message) {
	canVote := n.st.Vote == m.From ||
		(n.st.Vote == None && n.lead == None) ||
		(m.Type == MsgPreVote && m.Term > n.st.Term)
	// Leader stickiness: while a leader is heard from regularly, refuse to
	// help anyone start an election.
	if m.Type == MsgPreVote && n.lead != None && n.electionElapsed < n.cfg.ElectionTick {
		canVote = false
	}
	logOK := n.cfg.Unsafe.VoteAnyLog || n.st.Log.IsUpToDate(m.LastIndex, m.LastTerm)
	resp := MsgVoteResp
	if m.Type == MsgPreVote {
		resp = MsgPreVoteResp
	}
	if !canVote || !logOK {
		n.send(Message{Type: resp, To: m.From, Reject: true})
		return
	}
	// Answer with the term we were asked about so a pre-candidate counts it.
	n.send(Message{Type: resp, To: m.From, Term: m.Term})
	if m.Type == MsgVote {
		n.electionElapsed = 0
		n.st.setHardState(n.st.Term, m.From)
	}
}

func (n *Node) stepFollower(m Message) {
	switch m.Type {
	case MsgApp:
		n.electionElapsed = 0
		n.lead = m.From
		n.handleAppend(m)
	case MsgSnap:
		n.electionElapsed = 0
		n.lead = m.From
		n.handleSnapshot(m)
	}
}

func (n *Node) stepCandidate(m Message) {
	switch m.Type {
	case MsgApp:
		n.becomeFollower(n.st.Term, m.From)
		n.handleAppend(m)
	case MsgSnap:
		n.becomeFollower(n.st.Term, m.From)
		n.handleSnapshot(m)
	case MsgPreVoteResp, MsgVoteResp:
		if (m.Type == MsgPreVoteResp) != (n.state == PreCandidate) {
			return // a late answer from an earlier phase
		}
		won, lost := n.poll(m.From, m.Type, !m.Reject)
		switch {
		case won:
			n.wonVote(m.Type)
		case lost:
			n.becomeFollower(n.st.Term, None)
		}
	}
}

func (n *Node) send(m Message) {
	m.From = n.id
	if m.Term == 0 {
		m.Term = n.st.Term
	}
	n.msgs = append(n.msgs, m)
}

// Ready is everything the node wants done since the last call.
type Ready struct {
	// Messages to send. Storage is already up to date, so they are safe to
	// send right away.
	Messages []Message
	// Snapshot, if set, must be loaded into the state machine before
	// Committed is applied.
	Snapshot *Snapshot
	// Committed entries to apply, in order.
	Committed []Entry
}

// Ready drains the node's output.
func (n *Node) Ready() Ready {
	rd := Ready{Messages: n.msgs}
	n.msgs = nil
	if n.pendingSnap != nil {
		rd.Snapshot = n.pendingSnap
		n.applied = n.pendingSnap.Index
		n.pendingSnap = nil
	}
	if n.commit > n.applied {
		rd.Committed = n.st.Log.Entries(n.applied+1, n.commit+1)
		n.applied = n.commit
	}
	return rd
}
