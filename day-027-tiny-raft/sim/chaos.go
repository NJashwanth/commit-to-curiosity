package sim

import (
	"fmt"
	"strings"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

func (s *Sim) faultGap() int64 {
	f := s.opts.FaultEvery
	if f < 2 {
		f = 2
	}
	return s.now + f/2 + s.rng.Int64N(f)
}

// chaos injects a fault now and then until Duration, then repairs everything
// so the run can settle.
func (s *Sim) chaos() {
	if s.now >= s.opts.Duration {
		if s.now == s.opts.Duration {
			s.repairAll()
		}
		return
	}
	if s.now < s.nextFault {
		return
	}
	s.nextFault = s.faultGap()
	var down, up []*server
	for _, srv := range s.servers {
		if srv.up {
			up = append(up, srv)
		} else {
			down = append(down, srv)
		}
	}
	maxDown := (len(s.servers) - 1) / 2
	switch r := s.rng.IntN(100); {
	case len(down) > 0 && r < 35:
		s.Restart(down[s.rng.IntN(len(down))].id)
	case r < 55 && len(down) < maxDown:
		s.Crash(up[s.rng.IntN(len(up))].id)
	case r < 70 && len(down) < maxDown:
		if l := s.leader(); l != None {
			s.Crash(l)
		}
	case r < 82:
		s.randomPartition()
	case r < 90:
		if l := s.leader(); l != None {
			s.Isolate(l)
		}
	default:
		s.Heal()
	}
}

// leader returns the live leader with the highest term, if any.
func (s *Sim) leader() raft.NodeID {
	var best *server
	for _, srv := range s.servers {
		if srv.up && srv.node.State() == raft.Leader && (best == nil || srv.node.Term() > best.node.Term()) {
			best = srv
		}
	}
	if best == nil {
		return None
	}
	return best.id
}

// Crash stops a server. It loses everything but its Storage.
func (s *Sim) Crash(id raft.NodeID) {
	srv := s.server(id)
	if !srv.up {
		return
	}
	srv.up = false
	s.rep.Crashes++
	s.event("n%d crashed (was %s)", id, srv.node.State())
}

// Restart boots a crashed server from its Storage.
func (s *Sim) Restart(id raft.NodeID) {
	srv := s.server(id)
	if srv.up {
		return
	}
	s.start(srv)
	s.event("n%d restarted (term %d, log %d..%d)", id, srv.st.Term, srv.st.Log.FirstIndex(), srv.st.Log.LastIndex())
}

// Partition splits the cluster: servers in side can only reach each other.
func (s *Sim) Partition(side []raft.NodeID) {
	for _, srv := range s.servers {
		srv.group = 0
	}
	for _, id := range side {
		s.server(id).group = 1
	}
	s.rep.Partitions++
	var a, b []string
	for _, srv := range s.servers {
		name := fmt.Sprintf("n%d", srv.id)
		if srv.group == 1 {
			a = append(a, name)
		} else {
			b = append(b, name)
		}
	}
	s.event("partition {%s} | {%s}", strings.Join(a, " "), strings.Join(b, " "))
}

// Isolate cuts one server off from everyone.
func (s *Sim) Isolate(id raft.NodeID) { s.Partition([]raft.NodeID{id}) }

// Heal removes any partition.
func (s *Sim) Heal() {
	healed := false
	for _, srv := range s.servers {
		if srv.group != 0 {
			healed = true
		}
		srv.group = 0
	}
	if healed {
		s.event("partition healed")
	}
}

func (s *Sim) randomPartition() {
	n := len(s.servers)
	size := 1 + s.rng.IntN(n/2+n%2) // 1 .. half, rounded up
	perm := s.rng.Perm(n)
	side := make([]raft.NodeID, size)
	for i := range side {
		side[i] = raft.NodeID(perm[i] + 1)
	}
	s.Partition(side)
}

func (s *Sim) repairAll() {
	s.Heal()
	for _, srv := range s.servers {
		if !srv.up {
			s.Restart(srv.id)
		}
	}
	s.event("faults stop; settling")
}
