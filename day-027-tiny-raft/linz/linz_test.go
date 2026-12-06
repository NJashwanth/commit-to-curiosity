package linz

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
)

func put(c int, k, v string, call, ret int64) Operation {
	return Operation{Client: c, Op: "put", Key: k, Value: v, Output: v, Call: call, Return: ret}
}

func app(c int, k, v string, call, ret int64) Operation {
	return Operation{Client: c, Op: "append", Key: k, Value: v, Call: call, Return: ret}
}

func get(c int, k, out string, call, ret int64) Operation {
	return Operation{Client: c, Op: "get", Key: k, Output: out, Call: call, Return: ret}
}

func TestVerdicts(t *testing.T) {
	cases := []struct {
		name string
		ok   bool
		h    []Operation
	}{
		{"empty", true, nil},
		{"sequential", true, []Operation{put(1, "x", "1", 0, 1), get(2, "x", "1", 2, 3), app(1, "x", "2", 4, 5), get(2, "x", "12", 6, 7)}},
		{"read during write sees new", true, []Operation{put(1, "x", "1", 0, 10), get(2, "x", "1", 2, 3)}},
		{"read during write sees old", true, []Operation{put(1, "x", "1", 0, 10), get(2, "x", "", 2, 3)}},
		{"stale read", false, []Operation{put(1, "x", "1", 0, 1), get(2, "x", "", 2, 3)}},
		{"read goes back in time", false, []Operation{put(1, "x", "1", 0, 10), get(2, "x", "1", 1, 2), get(3, "x", "", 3, 4)}},
		{"concurrent appends either order", true, []Operation{app(1, "x", "a", 0, 5), app(2, "x", "b", 1, 6), get(3, "x", "ba", 7, 8)}},
		{"concurrent appends both orders seen", false, []Operation{app(1, "x", "a", 0, 5), app(2, "x", "b", 1, 6), get(3, "x", "ba", 7, 8), get(3, "x", "ab", 9, 10)}},
		{"append applied twice", false, []Operation{app(1, "x", "a", 0, 5), get(2, "x", "aa", 6, 7)}},
		{"return before call at the same instant", false, []Operation{put(1, "x", "1", 0, 5), get(2, "x", "", 5, 6)}},
		{"keys are independent", true, []Operation{put(1, "x", "1", 0, 1), put(2, "y", "2", 0, 1), get(3, "y", "2", 2, 3), get(3, "x", "1", 4, 5)}},
	}
	for _, c := range cases {
		if got := Check(c.h); got.OK != c.ok {
			t.Errorf("%s: OK=%v want %v (%+v)", c.name, got.OK, c.ok, got)
		}
	}
}

func TestPendingOperations(t *testing.T) {
	pending := app(1, "x", "a", 0, 0)
	pending.Pending = true
	late := app(1, "x", "a", 4, 0)
	late.Pending = true
	for _, c := range []struct {
		h  []Operation
		ok bool
	}{
		{[]Operation{pending, get(2, "x", "", 5, 6)}, true},                          // never happened (yet)
		{[]Operation{pending, get(2, "x", "a", 5, 6)}, true},                         // happened
		{[]Operation{pending, get(2, "x", "a", 5, 6), get(2, "x", "", 7, 8)}, false}, // can't un-happen
		{[]Operation{get(2, "x", "a", 0, 1), late}, false},                           // can't happen before its call
	} {
		if got := Check(c.h); got.OK != c.ok {
			t.Errorf("%v: OK=%v", c.h, got.OK)
		}
	}
	// A pending read is dropped: whatever it would have returned, nobody saw.
	pg := get(9, "x", "garbage", 0, 0)
	pg.Pending = true
	if r := Check([]Operation{pg}); !r.OK || r.Keys != 0 {
		t.Fatalf("%+v", r)
	}
}

func TestFailureReport(t *testing.T) {
	h := []Operation{put(1, "ok", "1", 0, 1), get(2, "ok", "1", 2, 3), put(1, "bad", "1", 5, 6), get(2, "bad", "", 0, 1), get(2, "bad", "2", 7, 8)}
	r := Check(h)
	if r.OK || r.BadKey != "bad" || len(r.BadOps) != 3 || r.BadOps[0].Call != 0 {
		t.Fatalf("%+v", r)
	}
	if s := r.BadOps[0].String(); s != `c2 get(bad) -> "" [0,1]` {
		t.Fatal(s)
	}
	p := app(3, "k", "v", 4, 0)
	p.Pending = true
	if s := p.String(); s != `c3 append(k, "v") [4,?]` {
		t.Fatal(s)
	}
	if ok, _ := step("", Operation{Op: "cas"}); ok {
		t.Fatal("unknown op must not fit")
	}
}

func TestStepBudget(t *testing.T) {
	old := MaxSteps
	MaxSteps = 3
	defer func() { MaxSteps = old }()
	r := Check([]Operation{app(1, "x", "a", 0, 9), app(2, "x", "b", 0, 9), app(3, "x", "c", 0, 9), get(4, "x", "cba", 10, 11)})
	if !r.Unknown || !r.OK {
		t.Fatalf("%+v", r)
	}
}

// TestRandomSequentialHistories builds histories from a real sequential
// execution with random overlap and checks they are always accepted; then it
// corrupts one read and checks that is caught.
func TestRandomSequentialHistories(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for trial := 0; trial < 300; trial++ {
		state := map[string]string{}
		var h []Operation
		var now int64
		for i := 0; i < 40; i++ {
			k := fmt.Sprint(rng.IntN(3))
			call := now - int64(rng.IntN(5)) // starts a little in the past
			now += 2
			var o Operation
			switch rng.IntN(3) {
			case 0:
				o = get(i%5, k, state[k], call, 0)
			case 1:
				state[k] = fmt.Sprint(i)
				o = put(i%5, k, state[k], call, 0)
			default:
				state[k] += string(rune('a' + i%26))
				o = app(i%5, k, string(rune('a'+i%26)), call, 0)
			}
			o.Return = now + int64(rng.IntN(5)) // and ends a little later
			h = append(h, o)
		}
		if r := Check(h); !r.OK {
			t.Fatalf("trial %d: valid history rejected: %+v", trial, r)
		}
		// Corrupt the last read of some key so it returns an impossible value.
		for i := len(h) - 1; i >= 0; i-- {
			if h[i].Op == "get" {
				h[i].Output = "impossible"
				if Check(h).OK {
					t.Fatalf("trial %d: corrupted read accepted", trial)
				}
				break
			}
		}
	}
	if !strings.Contains(fmt.Sprint(Result{}), "false") {
		t.Fatal("zero result")
	}
}

func TestFirstFailure(t *testing.T) {
	ok := []Operation{put(1, "x", "1", 0, 1), get(2, "x", "1", 2, 3)}
	if FirstFailure(ok) != -1 {
		t.Fatal("linearizable history has no failure")
	}
	h := []Operation{
		put(1, "x", "1", 0, 1),
		app(1, "x", "a", 2, 3),
		get(2, "x", "1a", 4, 5),
		get(2, "x", "1aa", 6, 7), // the append showed up twice
		put(1, "x", "2", 8, 9),
		get(2, "x", "2", 10, 11),
	}
	if got := FirstFailure(h); got != 3 {
		t.Fatalf("first failure at %d", got)
	}
	if got := FirstFailure([]Operation{get(1, "x", "?", 0, 1)}); got != 0 {
		t.Fatalf("single bad op at %d", got)
	}
}
