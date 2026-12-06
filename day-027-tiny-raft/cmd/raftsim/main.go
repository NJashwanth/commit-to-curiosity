// Command raftsim runs tiny-raft clusters in the deterministic simulator.
//
//	raftsim run    [flags]   one seeded run with a lane chart and summary
//	raftsim sweep  [flags]   many seeds in parallel, reporting any failure
//	raftsim rejoin [flags]   a cut-off follower comes back, with and without pre-vote
//	raftsim bugs   [flags]   inject known Raft bugs and count how often they are caught
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/linz"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/raft"
	"github.com/NJashwanth/commit-to-curiosity/day-027-tiny-raft/sim"
)

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

const usage = `usage: raftsim <command> [flags]

commands:
  run     one seeded run: lane chart, events and a summary
  sweep   many seeds in parallel; exits 1 if any run breaks
  rejoin  isolate a follower for 3s, with and without pre-vote
  bugs    inject known Raft bugs and count how often the checks catch them

run "raftsim <command> -h" for flags`

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, usage)
		return 2
	}
	cmds := map[string]func([]string, io.Writer, io.Writer) int{
		"run": cmdRun, "sweep": cmdSweep, "rejoin": cmdRejoin, "bugs": cmdBugs,
	}
	f, ok := cmds[args[0]]
	if !ok {
		fmt.Fprintf(stderr, "unknown command %q\n\n%s\n", args[0], usage)
		return 2
	}
	return f(args[1:], stdout, stderr)
}

// optionFlags registers the flags shared by every command.
type optionFlags struct {
	o        sim.Options
	seconds  float64
	bug      string
	noChaos  bool
	noPre    bool
	noQuorum bool
}

func newFlags(name string, stderr io.Writer) (*flag.FlagSet, *optionFlags) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	of := &optionFlags{o: sim.Defaults()}
	o := &of.o
	fs.Uint64Var(&o.Seed, "seed", o.Seed, "random seed (same seed, same run)")
	fs.IntVar(&o.Nodes, "nodes", o.Nodes, "cluster size")
	fs.Float64Var(&of.seconds, "duration", float64(o.Duration)/1000, "simulated seconds of client load and faults")
	fs.IntVar(&o.Clients, "clients", o.Clients, "concurrent clients")
	fs.IntVar(&o.Keys, "keys", o.Keys, "distinct keys (fewer keys, more contention)")
	fs.Float64Var(&o.DropRate, "drop", o.DropRate, "message loss rate")
	fs.Float64Var(&o.DupRate, "dup", o.DupRate, "message duplication rate")
	fs.Int64Var(&o.MaxDelay, "max-delay", o.MaxDelay, "max one-way network delay in ms")
	fs.Int64Var(&o.FaultEvery, "fault-every", o.FaultEvery, "mean ms between crashes and partitions")
	fs.IntVar(&o.SnapshotEvery, "snapshot-every", o.SnapshotEvery, "entries applied between snapshots (0 = never)")
	fs.BoolVar(&of.noChaos, "calm", false, "no crashes or partitions")
	fs.BoolVar(&of.noPre, "no-prevote", false, "turn pre-vote off")
	fs.BoolVar(&of.noQuorum, "no-checkquorum", false, "turn check-quorum off")
	fs.StringVar(&of.bug, "bug", "", "inject a bug: vote-any-log, commit-prior-term or no-dedup")
	return fs, of
}

var bugs = []string{"vote-any-log", "commit-prior-term", "no-dedup"}

func (of *optionFlags) finish() (sim.Options, error) {
	o := of.o
	o.Duration = int64(of.seconds * 1000)
	o.Chaos = !of.noChaos
	o.PreVote = !of.noPre
	o.CheckQuorum = !of.noQuorum
	if err := applyBug(&o, of.bug); err != nil {
		return o, err
	}
	if o.Nodes < 1 || o.Clients < 0 || o.Keys < 1 || o.Duration < 0 || o.MaxDelay < o.MinDelay {
		return o, fmt.Errorf("invalid options")
	}
	return o, nil
}

func applyBug(o *sim.Options, bug string) error {
	switch bug {
	case "":
	case "vote-any-log":
		o.Unsafe.VoteAnyLog = true
	case "commit-prior-term":
		o.Unsafe.CommitPriorTerm = true
		o.Unsafe.SkipNoop = true
	case "no-dedup":
		o.NoDedup = true
	default:
		return fmt.Errorf("unknown bug %q (want one of %s)", bug, strings.Join(bugs, ", "))
	}
	return nil
}

func parse(name string, args []string, stderr io.Writer, extra func(*flag.FlagSet)) (sim.Options, bool) {
	fs, of := newFlags(name, stderr)
	if extra != nil {
		extra(fs)
	}
	if err := fs.Parse(args); err != nil {
		return sim.Options{}, false
	}
	o, err := of.finish()
	if err != nil {
		fmt.Fprintln(stderr, "raftsim:", err)
		return o, false
	}
	return o, true
}

func cmdRun(args []string, stdout, stderr io.Writer) int {
	var events, noLanes bool
	o, ok := parse("run", args, stderr, func(fs *flag.FlagSet) {
		fs.BoolVar(&events, "events", false, "print every leader change, crash and partition")
		fs.BoolVar(&noLanes, "no-lanes", false, "skip the lane chart")
	})
	if !ok {
		return 2
	}
	start := time.Now()
	r := sim.Run(o)
	elapsed := time.Since(start)
	if !noLanes {
		fmt.Fprintln(stdout, r.LaneChart(o.LaneMs))
		fmt.Fprintln(stdout, "     L leader  . follower  p pre-candidate  c candidate  x down")
		fmt.Fprintln(stdout)
	}
	if events {
		for _, e := range r.Events {
			fmt.Fprintln(stdout, e)
		}
		fmt.Fprintln(stdout)
	}
	printReport(stdout, r, elapsed)
	if !r.OK() {
		return 1
	}
	return 0
}

func printReport(w io.Writer, r *sim.Report, elapsed time.Duration) {
	fmt.Fprintln(w, r.Summary())
	fmt.Fprintf(w, "  client ops    %d completed, %d retries, latency p50 %dms p90 %dms p99 %dms\n",
		r.Completed, r.Retries, r.Percentile(0.5), r.Percentile(0.9), r.Percentile(0.99))
	fmt.Fprintf(w, "  network       %d messages, %d dropped, %d duplicated, %d lost to crashes and partitions\n",
		r.Messages, r.Dropped, r.Duplicated, r.Lost)
	fmt.Fprintf(w, "  faults        %d crashes, %d partitions\n", r.Crashes, r.Partitions)
	fmt.Fprintf(w, "  raft          %s up to term %d, %d entries applied, %d durable writes\n",
		sim.Plural(r.Leaders, "leader"), r.MaxTerm, r.Applied, r.Writes)
	fmt.Fprintf(w, "  snapshots     %d taken, %d sent to lagging followers\n", r.Snapshots, r.SnapsSent)
	lin := "yes"
	switch {
	case !r.Linearizable.OK:
		lin = "NO, on key " + r.Linearizable.BadKey
	case r.Linearizable.Unknown:
		lin = "unknown (search budget hit)"
	}
	fmt.Fprintf(w, "  linearizable  %s (%d keys, %d search steps)\n", lin, r.Linearizable.Keys, r.Linearizable.Explored)
	fmt.Fprintf(w, "  simulated     %.1fs in %s\n", float64(r.SimMs)/1000, elapsed.Round(time.Millisecond))
	if r.Violation != "" {
		fmt.Fprintf(w, "\nSAFETY VIOLATION %s\n", r.Violation)
	}
	if !r.Linearizable.OK {
		ops := r.Linearizable.BadOps
		f := linz.FirstFailure(ops)
		fmt.Fprintf(w, "\nkey %s has %d ops; the history first becomes impossible at op %d:\n", r.Linearizable.BadKey, len(ops), f+1)
		for i := max(0, f-5); i <= f; i++ {
			mark := ""
			if i == f {
				mark = "   <- no order of the operations explains this"
			}
			fmt.Fprintf(w, "  %4d  %s%s\n", i+1, ops[i], mark)
		}
	}
}

// sweep runs seeds [from, from+n) on all cores and returns reports in seed order.
func sweep(o sim.Options, from uint64, n, workers int) []*sim.Report {
	reports := make([]*sim.Report, n)
	var wg sync.WaitGroup
	next := make(chan int)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				oo := o
				oo.Seed = from + uint64(i)
				reports[i] = sim.Run(oo)
			}
		}()
	}
	for i := 0; i < n; i++ {
		next <- i
	}
	close(next)
	wg.Wait()
	return reports
}

func cmdSweep(args []string, stdout, stderr io.Writer) int {
	var n, workers int
	var verbose bool
	o, ok := parse("sweep", args, stderr, func(fs *flag.FlagSet) {
		fs.IntVar(&n, "seeds", 100, "how many seeds, starting at -seed")
		fs.IntVar(&workers, "workers", runtime.NumCPU(), "parallel runs")
		fs.BoolVar(&verbose, "v", false, "print one line per seed")
	})
	if !ok || n < 1 || workers < 1 {
		return 2
	}
	start := time.Now()
	reports := sweep(o, o.Seed, n, workers)
	var failed []*sim.Report
	ops, leaders, crashes, parts := 0, 0, 0, 0
	var simMs int64
	var p99s []int64
	for _, r := range reports {
		if verbose {
			fmt.Fprintln(stdout, r.Summary())
		}
		if !r.OK() {
			failed = append(failed, r)
		}
		ops += r.Completed
		leaders += r.Leaders
		crashes += r.Crashes
		parts += r.Partitions
		simMs += r.SimMs
		p99s = append(p99s, r.Percentile(0.99))
	}
	sort.Slice(p99s, func(i, j int) bool { return p99s[i] < p99s[j] })
	fmt.Fprintf(stdout, "%d of %d seeds passed (seeds %d..%d, %d nodes)\n", n-len(failed), n, o.Seed, o.Seed+uint64(n)-1, o.Nodes)
	fmt.Fprintf(stdout, "  %d client ops checked for linearizability, %d leaders elected, %d crashes, %d partitions\n", ops, leaders, crashes, parts)
	fmt.Fprintf(stdout, "  median per-seed p99 latency %dms; %.0f simulated seconds in %s\n",
		p99s[len(p99s)/2], float64(simMs)/1000, time.Since(start).Round(time.Millisecond))
	for _, r := range failed {
		why := r.Violation
		if why == "" {
			why = "history not linearizable on key " + r.Linearizable.BadKey
		}
		fmt.Fprintf(stdout, "  FAIL seed %d: %s\n", r.Seed, why)
	}
	if len(failed) > 0 {
		return 1
	}
	return 0
}

func cmdRejoin(args []string, stdout, stderr io.Writer) int {
	o, ok := parse("rejoin", args, stderr, nil)
	if !ok {
		return 2
	}
	o.Chaos = false
	fmt.Fprintln(stdout, "A follower is cut off from 1s to 4s, then the network heals.")
	for _, pv := range []bool{false, true} {
		o.PreVote, o.CheckQuorum = pv, pv
		o.Duration = 6_000
		s := sim.New(o)
		s.Advance(1000)
		victim := raft.NodeID(1)
		if victim == s.Leader() {
			victim = 2
		}
		s.Isolate(victim)
		s.Advance(4000)
		cutTerm := s.Node(victim).Term()
		s.Heal()
		s.Advance(6000)
		r := s.Finish()
		fmt.Fprintf(stdout, "\npre-vote %s: n%d reached term %d while cut off; %s, max term %d, p99 %dms\n",
			map[bool]string{false: "off", true: "on"}[pv], victim, cutTerm, sim.Plural(r.Leaders, "leader"), r.MaxTerm, r.Percentile(0.99))
		fmt.Fprintln(stdout, r.LaneChart(o.LaneMs))
		if !r.OK() {
			fmt.Fprintln(stdout, "VIOLATION:", r.Violation)
			return 1
		}
	}
	return 0
}

func cmdBugs(args []string, stdout, stderr io.Writer) int {
	var n int
	o, ok := parse("bugs", args, stderr, func(fs *flag.FlagSet) {
		fs.IntVar(&n, "seeds", 100, "seeds per bug")
	})
	if !ok || n < 1 {
		return 2
	}
	fmt.Fprintf(stdout, "%-18s %-10s %s\n", "bug", "caught", "first check to fire")
	for _, bug := range append([]string{"none"}, bugs...) {
		oo := o
		if bug != "none" {
			_ = applyBug(&oo, bug) // names come from the list above
		}
		kinds := map[string]int{}
		caught := 0
		for _, r := range sweep(oo, o.Seed, n, runtime.NumCPU()) {
			if r.OK() {
				continue
			}
			caught++
			kinds[checkName(r)]++
		}
		var parts []string
		for k, v := range kinds {
			parts = append(parts, fmt.Sprintf("%s %d", k, v))
		}
		sort.Strings(parts)
		fmt.Fprintf(stdout, "%-18s %-10s %s\n", bug, fmt.Sprintf("%d/%d", caught, n), strings.Join(parts, ", "))
	}
	return 0
}

// checkName names which check caught a failed run.
func checkName(r *sim.Report) string {
	if r.Violation == "" {
		return "linearizability"
	}
	v := r.Violation
	if i := strings.Index(v, ": "); i >= 0 {
		v = v[i+2:]
	}
	if i := strings.Index(v, ":"); i >= 0 {
		v = v[:i]
	}
	return v
}
