// Command tlsm is the command line for tiny-lsm: read and write a store,
// inspect its levels and tables, run the crash trials, measure the Bloom
// filters and benchmark the store.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

func usage(w io.Writer) {
	fmt.Fprint(w, `tlsm: a log-structured merge-tree key/value store

usage:
  tlsm put     -db DIR KEY VALUE
  tlsm get     -db DIR KEY
  tlsm del     -db DIR KEY
  tlsm scan    -db DIR [-from K] [-to K] [-prefix P] [-limit N]
  tlsm load    -db DIR [-sync]          (lines of "key<TAB>value" on stdin)
  tlsm stats   -db DIR                  (levels, sizes, write amplification)
  tlsm compact -db DIR                  (merge everything into one level)
  tlsm sst     FILE [-n N]              (dump a table: blocks, entries, filter)
  tlsm crash   [-seeds N] [-writes N] [-nosync]
  tlsm bloom   [-keys N]                (false positive rate: measured vs theory)
  tlsm tradeoffs [-n N]                (write, read and space amplification by setting)
  tlsm bench   [-n N] [-value B] [-workloads LIST] [-bloom BITS] [-mem] [-sync]
`)
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] == "-h" || args[0] == "help" || args[0] == "--help" {
		usage(stdout)
		if len(args) == 0 {
			return 2
		}
		return 0
	}
	cmds := map[string]func([]string, io.Reader, io.Writer) error{
		"put": cmdPut, "get": cmdGet, "del": cmdDel, "scan": cmdScan, "load": cmdLoad,
		"stats": cmdStats, "compact": cmdCompact, "sst": cmdSST,
		"crash": cmdCrash, "bloom": cmdBloom, "bench": cmdBench, "tradeoffs": cmdTradeoffs,
	}
	f, ok := cmds[args[0]]
	if !ok {
		fmt.Fprintf(stderr, "tlsm: unknown command %q\n", args[0])
		usage(stderr)
		return 2
	}
	if err := f(args[1:], stdin, stdout); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintf(stderr, "tlsm %s: %v\n", args[0], err)
		if errors.Is(err, errNotFound) {
			return 1
		}
		return 1
	}
	return 0
}

var errNotFound = errors.New("not found")

// parse parses flags that may come before or after positional arguments.
func parse(fs *flag.FlagSet, args []string) ([]string, error) {
	fs.SetOutput(io.Discard)
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		args = fs.Args()
		if len(args) == 0 {
			return pos, nil
		}
		pos = append(pos, args[0])
		args = args[1:]
	}
}

func need(pos []string, n int, what string) error {
	if len(pos) != n {
		return fmt.Errorf("expected %s", what)
	}
	return nil
}

func human(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.2f GiB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}

func commas(n int64) string {
	s := fmt.Sprint(n)
	if n < 0 {
		return "-" + commas(-n)
	}
	var b strings.Builder
	for i, c := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(c)
	}
	return b.String()
}
