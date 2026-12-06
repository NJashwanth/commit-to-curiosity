// Package linz checks whether a history of concurrent key/value operations is
// linearizable: whether every operation can be given a single instant between
// its call and its return such that, run one at a time in that order, the
// operations return exactly what the clients saw.
//
// It is the Wing and Gong search with Lowe's memoization (the algorithm behind
// Porcupine): walk the history in time order, try to linearize any call whose
// effect fits the current state, undo when a return comes up that cannot be
// explained, and remember (linearized set, state) pairs that were already
// explored so the search does not repeat itself. Operations on different keys
// never interact, so the history is split by key first.
package linz

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

// Operation is one client operation as the client saw it.
type Operation struct {
	Client int
	Op     string // "get", "put" or "append"
	Key    string
	Value  string // argument of put or append
	Output string // what the client was told (get: value read)
	Call   int64
	Return int64
	// Pending is set when the client never heard back. Such an operation
	// may or may not have taken effect, so it may be linearized at any
	// point after its call, or treated as never having happened.
	Pending bool
}

func (o Operation) String() string {
	ret := fmt.Sprint(o.Return)
	if o.Pending {
		ret = "?"
	}
	switch o.Op {
	case "get":
		return fmt.Sprintf("c%d get(%s) -> %q [%d,%s]", o.Client, o.Key, o.Output, o.Call, ret)
	default:
		return fmt.Sprintf("c%d %s(%s, %q) [%d,%s]", o.Client, o.Op, o.Key, o.Value, o.Call, ret)
	}
}

// step applies op to state, reporting whether its output is consistent.
func step(state string, o Operation) (bool, string) {
	switch o.Op {
	case "get":
		return o.Pending || o.Output == state, state
	case "put":
		return true, o.Value
	case "append":
		return true, state + o.Value
	}
	return false, state
}

// Result is the verdict on a whole history.
type Result struct {
	OK       bool
	Keys     int
	Explored int // search states visited, summed over keys
	// BadKey and BadOps describe the first key that failed: its operations,
	// sorted by call time.
	BadKey string
	BadOps []Operation
	// Unknown is set if the search hit MaxSteps before deciding.
	Unknown bool
}

// MaxSteps bounds the search per key.
var MaxSteps = 5_000_000

// Check decides whether history is linearizable.
func Check(history []Operation) Result {
	byKey := map[string][]Operation{}
	for _, o := range history {
		if o.Pending && o.Op == "get" {
			continue // a read nobody saw constrains nothing
		}
		byKey[o.Key] = append(byKey[o.Key], o)
	}
	keys := make([]string, 0, len(byKey))
	for k := range byKey {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	res := Result{OK: true, Keys: len(keys)}
	for _, k := range keys {
		ok, explored, unknown := checkKey(byKey[k])
		res.Explored += explored
		if unknown {
			res.Unknown = true
		}
		if !ok {
			ops := slices.Clone(byKey[k])
			slices.SortFunc(ops, func(a, b Operation) int { return int(a.Call - b.Call) })
			res.OK, res.BadKey, res.BadOps = false, k, ops
			return res
		}
	}
	return res
}

// event is one node of the doubly linked list of calls and returns.
type event struct {
	isCall     bool
	id         int
	time       int64
	match      *event // a call's return, or a return's call
	prev, next *event
}

func buildList(ops []Operation) *event {
	evs := make([]*event, 0, 2*len(ops))
	for i, o := range ops {
		ret := o.Return
		if o.Pending {
			ret = math.MaxInt64
		}
		c := &event{isCall: true, id: i, time: o.Call}
		r := &event{id: i, time: ret}
		c.match, r.match = r, c
		evs = append(evs, c, r)
	}
	// Order by time; at equal times returns go first, since an operation that
	// returned at t cannot have overlapped one called at t.
	slices.SortStableFunc(evs, func(a, b *event) int {
		if a.time != b.time {
			if a.time < b.time {
				return -1
			}
			return 1
		}
		if a.isCall == b.isCall {
			return 0
		}
		if !a.isCall {
			return -1
		}
		return 1
	})
	head := &event{}
	prev := head
	for _, e := range evs {
		prev.next, e.prev = e, prev
		prev = e
	}
	return head
}

// lift unlinks a call and its return; unlift puts them back.
func lift(c *event) {
	c.prev.next = c.next
	c.next.prev = c.prev
	r := c.match
	r.prev.next = r.next
	if r.next != nil {
		r.next.prev = r.prev
	}
}

func unlift(c *event) {
	r := c.match
	r.prev.next = r
	if r.next != nil {
		r.next.prev = r
	}
	c.prev.next = c
	c.next.prev = c
}

type bitset []uint64

func (b bitset) set(i int)   { b[i/64] |= 1 << (i % 64) }
func (b bitset) clear(i int) { b[i/64] &^= 1 << (i % 64) }
func (b bitset) key(state string) string {
	var sb strings.Builder
	for _, w := range b {
		fmt.Fprintf(&sb, "%x.", w)
	}
	sb.WriteString(state)
	return sb.String()
}

type frame struct {
	call  *event
	state string
}

func checkKey(ops []Operation) (ok bool, explored int, unknown bool) {
	head := buildList(ops)
	lin := make(bitset, (len(ops)+63)/64)
	seen := map[string]bool{}
	var stack []frame
	state := ""
	e := head.next
	for head.next != nil {
		explored++
		if explored > MaxSteps {
			return true, explored, true
		}
		if e.isCall {
			fits, next := step(state, ops[e.id])
			if fits {
				lin.set(e.id)
				k := lin.key(next)
				if !seen[k] {
					seen[k] = true
					stack = append(stack, frame{e, state})
					state = next
					lift(e)
					e = head.next
					continue
				}
				lin.clear(e.id)
			}
			e = e.next
			continue
		}
		// A return whose call has not been linearized: backtrack.
		if len(stack) == 0 {
			return false, explored, false
		}
		top := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		state = top.state
		lin.clear(top.call.id)
		unlift(top.call)
		e = top.call.next
	}
	return true, explored, false
}

// FirstFailure takes the operations of one key sorted by call time (as in
// Result.BadOps) and returns the index of the operation whose arrival first
// makes the history impossible: the shortest prefix by call time that cannot
// be linearized ends there. It returns -1 if every prefix is fine. A prefix
// leaves out operations that started later, which could in rare cases be what
// justified an earlier read, so treat the answer as a pointer to where to
// look rather than as proof.
func FirstFailure(ops []Operation) int {
	lo, hi := 1, len(ops)
	if ok, _, _ := checkKey(ops); ok {
		return -1
	}
	// Binary search for the shortest failing prefix, assuming failures persist
	// as the prefix grows; confirm with a linear step back at the end.
	for lo < hi {
		mid := (lo + hi) / 2
		if ok, _, _ := checkKey(ops[:mid]); ok {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	for lo > 1 {
		if ok, _, _ := checkKey(ops[:lo-1]); ok {
			break
		}
		lo--
	}
	return lo - 1
}
