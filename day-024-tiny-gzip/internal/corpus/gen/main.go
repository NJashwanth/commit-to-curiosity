// Command gen writes the standard corpus into a directory (default
// testdata).
package main

import (
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/corpus"
)

func main() {
	dir := "testdata"
	if len(os.Args) > 1 {
		dir = os.Args[1]
	}
	if err := run(dir, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(dir string, out io.Writer) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, f := range corpus.Standard() {
		if err := os.WriteFile(filepath.Join(dir, f.Name), f.Data, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(out, "%-16s %8d bytes\n", f.Name, len(f.Data))
	}
	return nil
}
