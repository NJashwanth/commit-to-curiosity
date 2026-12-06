// Package raft is a deterministic implementation of the Raft consensus
// algorithm. A Node never starts goroutines, reads a clock or touches the
// network: the caller drives it with Tick and Step and drains its output with
// Ready. That makes every run reproducible from a seed, which is what lets the
// simulator in ../sim throw thousands of hostile schedules at it.
package raft

import "fmt"

// NodeID names a member of the cluster. 0 means "nobody".
type NodeID int

// None is the zero NodeID, used for "no leader" and "voted for nobody".
const None NodeID = 0

// Entry is one slot in the replicated log. A nil Data is a no-op entry, which a
// new leader appends so that it can commit entries from earlier terms.
type Entry struct {
	Term  uint64
	Index uint64
	Data  []byte
}

// Snapshot is the state machine's state as of Index, which had term Term.
type Snapshot struct {
	Index uint64
	Term  uint64
	Data  []byte
}

// MsgType is the kind of RPC a Message carries.
type MsgType int

const (
	MsgPreVote MsgType = iota + 1
	MsgPreVoteResp
	MsgVote
	MsgVoteResp
	MsgApp
	MsgAppResp
	MsgSnap
)

var msgNames = map[MsgType]string{
	MsgPreVote:     "PreVote",
	MsgPreVoteResp: "PreVoteResp",
	MsgVote:        "Vote",
	MsgVoteResp:    "VoteResp",
	MsgApp:         "App",
	MsgAppResp:     "AppResp",
	MsgSnap:        "Snap",
}

func (t MsgType) String() string {
	if s, ok := msgNames[t]; ok {
		return s
	}
	return fmt.Sprintf("MsgType(%d)", int(t))
}

// Message is every Raft RPC and its reply, flattened into one struct the way
// etcd does it. Only the fields that matter for Type are set.
type Message struct {
	Type MsgType
	From NodeID
	To   NodeID
	Term uint64

	// PreVote / Vote: the candidate's last log position.
	LastIndex uint64
	LastTerm  uint64
	// PreVoteResp / VoteResp / AppResp.
	Reject bool

	// App: the entry before Entries, the entries, and the leader's commit.
	PrevIndex uint64
	PrevTerm  uint64
	Entries   []Entry
	Commit    uint64

	// AppResp on success: the highest index known to match the leader.
	Match uint64
	// AppResp on reject: hints that let the leader skip a whole term at a
	// time instead of one entry per round trip.
	ConflictIndex uint64
	ConflictTerm  uint64

	// Snap.
	Snapshot *Snapshot
}

func (m Message) String() string {
	return fmt.Sprintf("%s %d->%d t%d", m.Type, m.From, m.To, m.Term)
}
