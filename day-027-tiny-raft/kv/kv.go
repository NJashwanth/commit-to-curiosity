// Package kv is the replicated state machine that runs on top of Raft: a
// string key/value store with get, put and append, plus client sessions so
// that a command retried after a timeout is applied exactly once.
package kv

import (
	"encoding/json"
	"fmt"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

// Op is a command kind.
type Op string

const (
	Get    Op = "get"
	Put    Op = "put"
	Append Op = "append"
)

// Command is what a client asks the cluster to do. (Client, Seq) names the
// command uniquely: a client numbers its commands 1, 2, 3, ... and reuses the
// same Seq when it retries.
type Command struct {
	Client uint64 `json:"c"`
	Seq    uint64 `json:"s"`
	Op     Op     `json:"o"`
	Key    string `json:"k"`
	Value  string `json:"v,omitempty"`
}

// Encode serializes a command for the Raft log.
func Encode(c Command) []byte {
	b, _ := json.Marshal(c) // a struct of strings and ints always marshals
	return b
}

// Decode parses a command from a log entry.
func Decode(b []byte) (Command, error) {
	var c Command
	if err := json.Unmarshal(b, &c); err != nil {
		return c, fmt.Errorf("kv: bad command %q: %w", b, err)
	}
	switch c.Op {
	case Get, Put, Append:
	default:
		return c, fmt.Errorf("kv: unknown op %q", c.Op)
	}
	if c.Client == 0 || c.Seq == 0 {
		return c, fmt.Errorf("kv: command needs a client and a seq")
	}
	return c, nil
}

type session struct {
	Seq    uint64 `json:"s"`
	Result string `json:"r"`
}

// Applied describes what applying one log entry did.
type Applied struct {
	Index   uint64
	Term    uint64
	Command *Command // nil for a no-op
	Result  string   // value read (get) or value after the write
	// Duplicate is true when the command had already been applied and the
	// cached result was returned instead of running it again.
	Duplicate bool
}

// Store is the state machine. It is deterministic: every replica that
// applies the same entries in the same order ends in the same state.
type Store struct {
	data     map[string]string
	sessions map[uint64]session
	index    uint64
	// NoDedup turns client sessions off, so a retried append runs twice.
	// It exists to show that the linearizability checker notices.
	NoDedup bool
}

// New returns an empty store.
func New() *Store {
	return &Store{data: map[string]string{}, sessions: map[uint64]session{}}
}

// Index is the last log index applied.
func (s *Store) Index() uint64 { return s.index }

// Len is the number of keys.
func (s *Store) Len() int { return len(s.data) }

// Read returns a key's value without going through the log (for tests and
// the CLI only: a real read must go through Raft to be linearizable).
func (s *Store) Read(key string) string { return s.data[key] }

// Apply runs one committed entry.
func (s *Store) Apply(e raft.Entry) (Applied, error) {
	if e.Index != s.index+1 {
		return Applied{}, fmt.Errorf("kv: apply index %d after %d", e.Index, s.index)
	}
	s.index = e.Index
	a := Applied{Index: e.Index, Term: e.Term}
	if e.Data == nil {
		return a, nil
	}
	c, err := Decode(e.Data)
	if err != nil {
		return a, err
	}
	a.Command = &c
	if sess, ok := s.sessions[c.Client]; ok && !s.NoDedup && c.Seq <= sess.Seq {
		a.Duplicate = true
		if c.Seq == sess.Seq {
			a.Result = sess.Result
		}
		return a, nil
	}
	switch c.Op {
	case Put:
		s.data[c.Key] = c.Value
	case Append:
		s.data[c.Key] += c.Value
	}
	a.Result = s.data[c.Key]
	s.sessions[c.Client] = session{Seq: c.Seq, Result: a.Result}
	return a, nil
}

type snapshot struct {
	Index    uint64             `json:"i"`
	Data     map[string]string  `json:"d"`
	Sessions map[uint64]session `json:"s"`
}

// Snapshot serializes the whole state. encoding/json sorts map keys, so equal
// states give byte-identical snapshots.
func (s *Store) Snapshot() []byte {
	b, _ := json.Marshal(snapshot{Index: s.index, Data: s.data, Sessions: s.sessions})
	return b
}

// Restore replaces the state with a snapshot.
func (s *Store) Restore(b []byte) error {
	var snap snapshot
	if err := json.Unmarshal(b, &snap); err != nil {
		return fmt.Errorf("kv: bad snapshot: %w", err)
	}
	if snap.Data == nil {
		snap.Data = map[string]string{}
	}
	if snap.Sessions == nil {
		snap.Sessions = map[uint64]session{}
	}
	s.index, s.data, s.sessions = snap.Index, snap.Data, snap.Sessions
	return nil
}
