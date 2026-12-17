// Command t25519 is the command line for tiny-25519: keys, signatures,
// X25519, the edge-case matrix, benchmarks and the timing test.
package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

const usage = `usage: t25519 <command> [flags]

commands:
  cases      print the Ed25519 edge cases and every rule set's verdict (-json for oracles)
`

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "cases":
		err = cmdCases(args[1:], stdout)
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	default:
		fmt.Fprintf(stderr, "t25519: unknown command %q\n%s", args[0], usage)
		return 2
	}
	if err != nil {
		fmt.Fprintln(stderr, "t25519:", err)
		return 1
	}
	return 0
}
