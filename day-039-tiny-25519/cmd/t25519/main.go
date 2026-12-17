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
  keygen     make an Ed25519 key pair (-seed hex for a fixed one)
  sign       sign a message: -seed hex, -msg text or -in file
  verify     verify: -pub hex -sig hex, -msg text or -in file, -rules go|rfc8032|zip215|strict|all
  x25519     X25519: -priv hex prints the public key; with -peer hex, the shared secret
  cases      print the Ed25519 edge cases and every rule set's verdict (-json for oracles)
  bench      time tiny-25519 against Go's crypto/ed25519, crypto/ecdh and crypto/sha512
  timing     dudect-style timing test of the constant-time code and two leaky versions
`

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "keygen":
		err = cmdKeygen(args[1:], stdout)
	case "sign":
		err = cmdSign(args[1:], stdin, stdout)
	case "verify":
		var ok bool
		ok, err = cmdVerify(args[1:], stdin, stdout)
		if err == nil && !ok {
			return 1
		}
	case "x25519":
		err = cmdX25519(args[1:], stdout)
	case "cases":
		err = cmdCases(args[1:], stdout)
	case "bench":
		err = cmdBench(args[1:], stdout)
	case "timing":
		err = cmdTiming(args[1:], stdout)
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
