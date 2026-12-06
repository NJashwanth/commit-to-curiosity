package main

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/sim"
)

func call(args ...string) (int, string, string) {
	var out, errb bytes.Buffer
	code := run(args, &out, &errb)
	return code, out.String(), errb.String()
}

func TestUsageAndUnknownCommand(t *testing.T) {
	if code, _, e := call(); code != 2 || !strings.Contains(e, "usage") {
		t.Fatal(e)
	}
	if code, _, e := call("fly"); code != 2 || !strings.Contains(e, `unknown command "fly"`) {
		t.Fatal(e)
	}
	if code, _, _ := call("run", "-nope"); code != 2 {
		t.Fatal("bad flag")
	}
	if code, _, e := call("run", "-bug", "typo"); code != 2 || !strings.Contains(e, "unknown bug") {
		t.Fatal(e)
	}
	if code, _, e := call("run", "-nodes", "0"); code != 2 || !strings.Contains(e, "invalid") {
		t.Fatal(e)
	}
	if code, _, _ := call("sweep", "-seeds", "0"); code != 2 {
		t.Fatal("zero seeds")
	}
	if code, _, _ := call("bugs", "-seeds", "0"); code != 2 {
		t.Fatal("zero seeds")
	}
	if code, _, _ := call("rejoin", "-x"); code != 2 {
		t.Fatal("bad flag")
	}
}

func TestRunPrintsChartAndReport(t *testing.T) {
	code, out, _ := call("run", "-seed", "4", "-duration", "3", "-events")
	if code != 0 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	for _, want := range []string{"n1   ", "L leader", "leads term", "seed 4: ok", "linearizable  yes", "snapshots"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in\n%s", want, out)
		}
	}
	_, out, _ = call("run", "-seed", "4", "-duration", "1", "-calm", "-no-lanes", "-no-prevote", "-no-checkquorum")
	if strings.Contains(out, "L leader") || !strings.Contains(out, "0 crashes") {
		t.Fatal(out)
	}
}

func TestRunShowsFailures(t *testing.T) {
	code, out, _ := call("run", "-seed", "3", "-bug", "no-dedup", "-no-lanes")
	if code != 1 || !strings.Contains(out, "<- no order") {
		t.Fatalf("exit %d\n%s", code, out)
	}
	// The election-restriction bug breaks Leader Completeness on some seeds.
	for seed := 1; ; seed++ {
		code, out, _ = call("run", "-seed", fmt.Sprint(seed), "-bug", "vote-any-log", "-no-lanes")
		if code == 1 {
			if !strings.Contains(out, "SAFETY VIOLATION") {
				t.Fatal(out)
			}
			break
		}
		if seed == 20 {
			t.Fatal("vote-any-log never caught in 20 seeds")
		}
	}
}

func TestSweep(t *testing.T) {
	code, out, _ := call("sweep", "-seeds", "6", "-duration", "3", "-v", "-workers", "3")
	if code != 0 || !strings.Contains(out, "6 of 6 seeds passed") || strings.Count(out, ": ok,") != 6 {
		t.Fatalf("exit %d\n%s", code, out)
	}
	code, out, _ = call("sweep", "-seeds", "4", "-bug", "no-dedup")
	if code != 1 || !strings.Contains(out, "FAIL seed") || !strings.Contains(out, "not linearizable") {
		t.Fatalf("exit %d\n%s", code, out)
	}
}

func TestRejoin(t *testing.T) {
	code, out, _ := call("rejoin", "-seed", "3")
	if code != 0 || !strings.Contains(out, "pre-vote off") || !strings.Contains(out, "pre-vote on: n1 reached term 1") {
		t.Fatalf("exit %d\n%s", code, out)
	}
	code, out, _ = call("rejoin", "-seed", "2", "-bug", "vote-any-log", "-drop", "0.3")
	if code == 2 {
		t.Fatal(out)
	}
}

func TestBugsTable(t *testing.T) {
	code, out, _ := call("bugs", "-seeds", "6", "-duration", "8")
	if code != 0 || !strings.Contains(out, "none               0/6") || !strings.Contains(out, "linearizability") {
		t.Fatalf("exit %d\n%s", code, out)
	}
}

func TestCheckName(t *testing.T) {
	r := &sim.Report{Violation: "t=1.000s: election safety: n1 and n2 both lead term 3"}
	if checkName(r) != "election safety" {
		t.Fatal(checkName(r))
	}
	r.Violation = "no colon"
	if checkName(r) != "no colon" {
		t.Fatal(checkName(r))
	}
}
