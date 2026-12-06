package raft

// Storage is everything a node must keep across a crash: its current term, who
// it voted for in that term, its log and its latest snapshot. Raft is only safe
// if these are on disk before the node answers anyone, so the node writes them
// here synchronously and the simulator hands the same Storage to the node it
// builds when a crashed server restarts. Writes counts how many of those
// "fsyncs" happened.
type Storage struct {
	Term     uint64
	Vote     NodeID
	Log      Log
	Snapshot Snapshot
	Writes   int
}

// NewStorage returns empty storage for a brand new server.
func NewStorage() *Storage { return &Storage{} }

func (s *Storage) setHardState(term uint64, vote NodeID) {
	if term == s.Term && vote == s.Vote {
		return
	}
	s.Term, s.Vote = term, vote
	s.Writes++
}

func (s *Storage) append(ents ...Entry) {
	if len(ents) == 0 {
		return
	}
	s.Log.Append(ents...)
	s.Writes++
}

func (s *Storage) truncateFrom(i uint64) {
	s.Log.TruncateFrom(i)
	s.Writes++
}

// saveSnapshot records a snapshot taken by the local state machine and drops
// the log entries it covers.
func (s *Storage) saveSnapshot(snap Snapshot) {
	s.Snapshot = snap
	s.Log.CompactTo(snap.Index)
	s.Writes++
}

// installSnapshot records a snapshot received from the leader. If the log
// already holds the snapshot's last entry the suffix after it is kept, since
// it may hold entries the snapshot does not; otherwise the log is discarded.
func (s *Storage) installSnapshot(snap Snapshot) {
	s.Snapshot = snap
	if t, ok := s.Log.Term(snap.Index); ok && t == snap.Term && snap.Index > s.Log.SnapIndex() {
		s.Log.CompactTo(snap.Index)
	} else {
		s.Log.ResetTo(snap.Index, snap.Term)
	}
	s.Writes++
}
