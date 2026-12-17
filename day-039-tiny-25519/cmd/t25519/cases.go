package main

import (
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strings"

	"tiny25519/cases"
	"tiny25519/ed25519"
)

type jsonCase struct {
	Name   string          `json:"name"`
	Note   string          `json:"note"`
	Pub    string          `json:"pub"`
	Msg    string          `json:"msg"`
	Sig    string          `json:"sig"`
	Expect map[string]bool `json:"expect"`
}

func cmdCases(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("cases", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "print the cases as JSON for the oracle scripts")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cs := cases.All()
	if *asJSON {
		js := make([]jsonCase, len(cs))
		for i, c := range cs {
			js[i] = jsonCase{c.Name, c.Note, hex.EncodeToString(c.Pub), hex.EncodeToString(c.Msg), hex.EncodeToString(c.Sig), c.Expect}
		}
		e := json.NewEncoder(out)
		e.SetIndent("", "  ")
		return e.Encode(js)
	}
	fmt.Fprintf(out, "%-36s", "case")
	for _, o := range cases.Rules {
		fmt.Fprintf(out, " %-8s", o.Name)
	}
	fmt.Fprintln(out)
	fmt.Fprintln(out, strings.Repeat("-", 36+9*len(cases.Rules)))
	for _, c := range cs {
		fmt.Fprintf(out, "%-36s", c.Name)
		for _, o := range cases.Rules {
			err := ed25519.VerifyWithOptions(c.Pub, c.Msg, c.Sig, o)
			v := "accept"
			if err != nil {
				v = "reject"
			}
			fmt.Fprintf(out, " %-8s", v)
		}
		fmt.Fprintln(out)
	}
	return nil
}
