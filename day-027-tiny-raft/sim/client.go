package sim

import (
	"fmt"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/kv"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/linz"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

// attempt is one client operation from first try to final answer.
type attempt struct {
	cmd     kv.Command
	op      int // index into Report.History
	started int64

	// The try in flight, if any.
	target  raft.NodeID
	gen     int
	index   uint64
	term    uint64
	waiting bool
	retryAt int64
	timeout int64
}

type client struct {
	id     uint64
	seq    uint64
	hint   raft.NodeID // who we think leads
	nextAt int64
	cur    *attempt
}

func (s *Sim) stamp() int64 {
	s.clock++
	return s.clock
}

func (s *Sim) stepClient(c *client) {
	if c.cur == nil {
		if s.now < c.nextAt || s.now >= s.opts.Duration {
			return
		}
		s.newOp(c)
	}
	a := c.cur
	if !a.waiting {
		if s.now >= a.retryAt {
			s.try(c)
		}
		return
	}
	srv := s.server(a.target)
	if !srv.up || srv.gen != a.gen {
		s.retry(c, None)
		return
	}
	if rec, ok := srv.applied[a.index]; ok {
		if rec.Term == a.term && rec.Command != nil && rec.Command.Client == c.id && rec.Command.Seq == a.cmd.Seq {
			s.complete(c, rec.Result)
			return
		}
		// Something else was committed in our slot: that leader was deposed.
		s.retry(c, srv.node.Lead())
		return
	}
	if srv.store.Index() >= a.index || s.now >= a.timeout {
		// Skipped over by a snapshot, or just too slow. Retrying is safe:
		// the session table answers a duplicate with the first result.
		s.retry(c, srv.node.Lead())
	}
}

// None aliases raft.None for readability here.
const None = raft.None

func (s *Sim) newOp(c *client) {
	c.seq++
	cmd := kv.Command{Client: c.id, Seq: c.seq, Key: fmt.Sprintf("k%d", s.rng.IntN(s.opts.Keys))}
	switch r := s.rng.IntN(10); {
	case r < 4:
		cmd.Op = kv.Get
	case r < 6:
		cmd.Op, cmd.Value = kv.Put, fmt.Sprintf("%d.%d;", c.id, c.seq)
	default:
		cmd.Op, cmd.Value = kv.Append, fmt.Sprintf("%d.%d;", c.id, c.seq)
	}
	s.rep.History = append(s.rep.History, linz.Operation{
		Client: int(c.id), Op: string(cmd.Op), Key: cmd.Key, Value: cmd.Value, Call: s.stamp(),
	})
	s.rep.Ops++
	c.cur = &attempt{cmd: cmd, op: len(s.rep.History) - 1, started: s.now}
}

// try sends the command to whoever the client thinks leads.
func (s *Sim) try(c *client) {
	a := c.cur
	target := c.hint
	if target == None {
		target = raft.NodeID(1 + s.rng.IntN(len(s.servers)))
	}
	srv := s.server(target)
	if !srv.up {
		c.hint = None
		a.retryAt = s.now + 10
		return
	}
	idx, term, ok := srv.node.Propose(kv.Encode(a.cmd))
	if !ok {
		c.hint = srv.node.Lead()
		if c.hint == target {
			c.hint = None
		}
		a.retryAt = s.now + 5
		if c.hint == None {
			a.retryAt = s.now + 20 // nobody knows a leader: let the election finish
		}
		return
	}
	c.hint = target
	a.target, a.gen, a.index, a.term = target, srv.gen, idx, term
	a.waiting, a.timeout = true, s.now+s.opts.ClientTimeout
}

func (s *Sim) retry(c *client, hint raft.NodeID) {
	s.rep.Retries++
	c.hint = hint
	c.cur.waiting = false
	c.cur.retryAt = s.now + 1
}

func (s *Sim) complete(c *client, result string) {
	a := c.cur
	op := &s.rep.History[a.op]
	op.Return = s.stamp()
	if a.cmd.Op == kv.Get {
		op.Output = result
	} else {
		op.Output = a.cmd.Value
	}
	s.rep.Completed++
	s.rep.Latencies = append(s.rep.Latencies, s.now-a.started)
	c.cur = nil
	c.nextAt = s.now + 1 + s.rng.Int64N(s.opts.ThinkTime+1)
}
