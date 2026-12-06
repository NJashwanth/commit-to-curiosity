package sim

import (
	"container/heap"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
)

// inflight is a message on the wire, due at a simulated millisecond.
type inflight struct {
	at  int64
	seq int64 // tie-break so equal times deliver in send order
	msg raft.Message
}

// wire is a min-heap of in-flight messages.
type wire []inflight

func (w wire) Len() int { return len(w) }
func (w wire) Less(i, j int) bool {
	if w[i].at != w[j].at {
		return w[i].at < w[j].at
	}
	return w[i].seq < w[j].seq
}
func (w wire) Swap(i, j int) { w[i], w[j] = w[j], w[i] }
func (w *wire) Push(x any)   { *w = append(*w, x.(inflight)) }
func (w *wire) Pop() any {
	old := *w
	it := old[len(old)-1]
	*w = old[:len(old)-1]
	return it
}

// send puts a message on the wire with a random delay, or loses it.
func (s *Sim) send(m raft.Message) {
	s.rep.Messages++
	if s.rng.Float64() < s.opts.DropRate {
		s.rep.Dropped++
		return
	}
	copies := 1
	if s.rng.Float64() < s.opts.DupRate {
		copies = 2
		s.rep.Duplicated++
	}
	for i := 0; i < copies; i++ {
		s.seq++
		delay := s.opts.MinDelay + s.rng.Int64N(s.opts.MaxDelay-s.opts.MinDelay+1)
		heap.Push(&s.wire, inflight{at: s.now + delay, seq: s.seq, msg: m})
	}
}

// deliver hands every due message to its destination, if the destination is
// up and on the same side of any partition as the sender.
func (s *Sim) deliver() {
	for s.wire.Len() > 0 && s.wire[0].at <= s.now {
		it := heap.Pop(&s.wire).(inflight)
		from, to := s.server(it.msg.From), s.server(it.msg.To)
		if !to.up || from.group != to.group {
			s.rep.Lost++
			continue
		}
		to.node.Step(it.msg)
	}
}
