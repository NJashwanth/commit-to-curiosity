package main

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"tiny25519/ed25519"
	"tiny25519/x25519"
)

func hex32(name, s string) ([]byte, error) {
	b, err := hex.DecodeString(strings.TrimSpace(s))
	if err != nil || len(b) != 32 {
		return nil, fmt.Errorf("-%s must be 32 bytes of hex", name)
	}
	return b, nil
}

func cmdKeygen(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("keygen", flag.ContinueOnError)
	seedHex := fs.String("seed", "", "32-byte seed in hex (default: random)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	seed := make([]byte, 32)
	if *seedHex != "" {
		var err error
		if seed, err = hex32("seed", *seedHex); err != nil {
			return err
		}
	} else if _, err := rand.Read(seed); err != nil {
		return err
	}
	priv := ed25519.NewKeyFromSeed(seed)
	fmt.Fprintf(out, "seed   %x\npublic %x\n", priv.Seed(), priv.Public())
	return nil
}

// message returns -msg as bytes, or the contents of -in ("-" for stdin).
func message(msg, in string, stdin io.Reader) ([]byte, error) {
	switch {
	case msg != "" && in != "":
		return nil, errors.New("use -msg or -in, not both")
	case in == "-":
		return io.ReadAll(stdin)
	case in != "":
		return os.ReadFile(in)
	default:
		return []byte(msg), nil
	}
}

func cmdSign(args []string, stdin io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("sign", flag.ContinueOnError)
	seedHex := fs.String("seed", "", "32-byte seed in hex")
	msg := fs.String("msg", "", "message text")
	in := fs.String("in", "", "message file, - for stdin")
	if err := fs.Parse(args); err != nil {
		return err
	}
	seed, err := hex32("seed", *seedHex)
	if err != nil {
		return err
	}
	m, err := message(*msg, *in, stdin)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "%x\n", ed25519.Sign(ed25519.NewKeyFromSeed(seed), m))
	return nil
}

var ruleSets = map[string]ed25519.Options{
	"go": ed25519.Go, "rfc8032": ed25519.RFC8032, "zip215": ed25519.ZIP215, "strict": ed25519.Strict,
}

func cmdVerify(args []string, stdin io.Reader, out io.Writer) (bool, error) {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	pubHex := fs.String("pub", "", "public key in hex")
	sigHex := fs.String("sig", "", "signature in hex")
	msg := fs.String("msg", "", "message text")
	in := fs.String("in", "", "message file, - for stdin")
	rules := fs.String("rules", "go", "go, rfc8032, zip215, strict or all")
	if err := fs.Parse(args); err != nil {
		return false, err
	}
	pub, err := hex32("pub", *pubHex)
	if err != nil {
		return false, err
	}
	sig, err := hex.DecodeString(strings.TrimSpace(*sigHex))
	if err != nil {
		return false, errors.New("-sig must be hex")
	}
	m, err := message(*msg, *in, stdin)
	if err != nil {
		return false, err
	}
	names := []string{*rules}
	if *rules == "all" {
		names = []string{"go", "rfc8032", "zip215", "strict"}
	}
	allOK := true
	for _, n := range names {
		o, ok := ruleSets[n]
		if !ok {
			return false, fmt.Errorf("unknown rule set %q", n)
		}
		if err := ed25519.VerifyWithOptions(pub, m, sig, o); err != nil {
			fmt.Fprintf(out, "%-8s invalid (%v)\n", n, err)
			allOK = false
		} else {
			fmt.Fprintf(out, "%-8s valid\n", n)
		}
	}
	return allOK, nil
}

func cmdX25519(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("x25519", flag.ContinueOnError)
	privHex := fs.String("priv", "", "32-byte private key in hex")
	peerHex := fs.String("peer", "", "peer public key in hex (prints the shared secret)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	k, err := hex32("priv", *privHex)
	if err != nil {
		return err
	}
	var ka [32]byte
	copy(ka[:], k)
	if *peerHex == "" {
		pub := x25519.PublicKey(&ka)
		fmt.Fprintf(out, "%x\n", pub)
		return nil
	}
	peer, err := hex32("peer", *peerHex)
	if err != nil {
		return err
	}
	s, err := x25519.X25519(k, peer)
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "%x\n", s)
	return nil
}
