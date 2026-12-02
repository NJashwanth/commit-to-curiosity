// Command tgz compresses, decompresses and inspects gzip files with the
// from-scratch codec in this module.
//
//	tgz compress [-level N] [-o out] [-c] [-f] [file]
//	tgz decompress [-o out] [-c] [-f] [file.gz]
//	tgz inspect [-lengths=false] [-max-blocks N] file.gz
//	tgz bench [-levels 1,6,9] [-min-time 100ms] [paths...]
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/gzipfmt"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/inflate"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/internal/bench"
)

const usage = `usage: tgz <command> [flags] [args]

commands:
  compress    gzip a file (or stdin with no file or "-")
  decompress  gunzip a file made by tgz or any gzip
  inspect     print header fields and every DEFLATE block
  bench       compare ratio and speed with compress/gzip and gzip(1)

run "tgz <command> -h" for flags
`

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "compress", "c":
		err = cmdCompress(args[1:], stdin, stdout, stderr)
	case "decompress", "d":
		err = cmdDecompress(args[1:], stdin, stdout, stderr)
	case "inspect", "i":
		err = cmdInspect(args[1:], stdin, stdout, stderr)
	case "bench", "b":
		err = cmdBench(args[1:], stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usage)
		return 0
	default:
		fmt.Fprintf(stderr, "tgz: unknown command %q\n\n%s", args[0], usage)
		return 2
	}
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	if err != nil {
		fmt.Fprintf(stderr, "tgz %s: %v\n", args[0], err)
		var ue usageError
		if errors.As(err, &ue) {
			return 2
		}
		return 1
	}
	return 0
}

type usageError struct{ msg string }

func (u usageError) Error() string { return u.msg }

func newFlags(name string, stderr io.Writer) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	return fs
}

// input opens the single optional file argument ("-" or none is stdin).
func input(fs *flag.FlagSet, stdin io.Reader) (io.Reader, string, func(), error) {
	switch fs.NArg() {
	case 0:
		return stdin, "-", func() {}, nil
	case 1:
	default:
		return nil, "", nil, usageError{"expected at most one file"}
	}
	name := fs.Arg(0)
	if name == "-" {
		return stdin, "-", func() {}, nil
	}
	f, err := os.Open(name)
	if err != nil {
		return nil, "", nil, err
	}
	return f, name, func() { f.Close() }, nil
}

// writeOutput runs write against path through a temporary file that is
// renamed into place only if write succeeds, so a failed run never leaves a
// half-written file behind.
func writeOutput(path string, force bool, write func(io.Writer) error) error {
	if !force {
		if _, err := os.Stat(path); err == nil {
			return fmt.Errorf("%s already exists (use -f to overwrite)", path)
		}
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".tgz-*")
	if err != nil {
		return err
	}
	// CreateTemp makes the file 0600; give the result normal permissions.
	err = tmp.Chmod(0o644)
	if err == nil {
		err = write(tmp)
	}
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), path)
	}
	if err != nil {
		os.Remove(tmp.Name())
	}
	return err
}

func cmdCompress(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlags("compress", stderr)
	level := fs.Int("level", 6, "compression level 1 (fastest) to 9 (smallest)")
	out := fs.String("o", "", "output file (default: input + .gz)")
	toStdout := fs.Bool("c", false, "write to stdout")
	force := fs.Bool("f", false, "overwrite an existing output file")
	verbose := fs.Bool("v", false, "print the ratio")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *level < 1 || *level > 9 {
		return usageError{fmt.Sprintf("level %d out of range 1..9", *level)}
	}
	r, name, closeIn, err := input(fs, stdin)
	if err != nil {
		return err
	}
	defer closeIn()

	var hdr gzipfmt.Header
	hdr.OS = gzipfmt.OSUnix
	if f, ok := r.(*os.File); ok && name != "-" {
		hdr.Name = filepath.Base(name)
		if st, err := f.Stat(); err == nil {
			hdr.ModTime = st.ModTime()
		}
	}
	var in, outBytes int64
	compress := func(w io.Writer) error {
		cw := &countWriter{w: w}
		z, _ := gzipfmt.NewWriter(cw, *level)
		z.Header = hdr
		n, err := io.Copy(z, r)
		if err != nil {
			return err
		}
		if err := z.Close(); err != nil {
			return err
		}
		in, outBytes = n, cw.n
		return nil
	}
	dest := *out
	switch {
	case *toStdout || (name == "-" && dest == ""):
		dest = "stdout"
		err = compress(stdout)
	default:
		if dest == "" {
			dest = name + ".gz"
		}
		err = writeOutput(dest, *force, compress)
	}
	if err != nil {
		return err
	}
	if *verbose {
		pct := 0.0
		if in > 0 {
			pct = 100 * float64(outBytes) / float64(in)
		}
		fmt.Fprintf(stderr, "%s: %d -> %d bytes (%.2f%%) -> %s\n", name, in, outBytes, pct, dest)
	}
	return nil
}

type countWriter struct {
	w io.Writer
	n int64
}

func (c *countWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

func cmdDecompress(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlags("decompress", stderr)
	out := fs.String("o", "", "output file (default: input without .gz)")
	toStdout := fs.Bool("c", false, "write to stdout")
	force := fs.Bool("f", false, "overwrite an existing output file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	r, name, closeIn, err := input(fs, stdin)
	if err != nil {
		return err
	}
	defer closeIn()
	decompress := func(w io.Writer) error {
		_, err := gzipfmt.Decompress(r, w, nil)
		return err
	}
	if *toStdout || (name == "-" && *out == "") {
		return decompress(stdout)
	}
	dest := *out
	if dest == "" {
		for _, ext := range []string{".gz", ".tgz", ".z"} {
			if strings.HasSuffix(name, ext) && len(name) > len(ext) {
				dest = strings.TrimSuffix(name, ext)
				if ext == ".tgz" {
					dest += ".tar"
				}
				break
			}
		}
		if dest == "" {
			return usageError{fmt.Sprintf("%s: unknown suffix, use -o or -c", name)}
		}
	}
	return writeOutput(dest, *force, decompress)
}

var osNames = map[byte]string{0: "FAT", 3: "Unix", 7: "Macintosh", 11: "NTFS", 255: "unknown"}

func flagNames(f byte) string {
	var s []string
	for bit, n := range []string{"FTEXT", "FHCRC", "FEXTRA", "FNAME", "FCOMMENT"} {
		if f&(1<<bit) != 0 {
			s = append(s, n)
		}
	}
	if len(s) == 0 {
		return "none"
	}
	return strings.Join(s, " ")
}

// lengthRows formats code lengths one hex digit per symbol ("." for an
// unused symbol), 64 symbols per row.
func lengthRows(w io.Writer, title string, lens []uint8) {
	fmt.Fprintf(w, "    %s (%d symbols, \".\" = unused):\n", title, len(lens))
	for i := 0; i < len(lens); i += 64 {
		var sb strings.Builder
		for j := i; j < min(i+64, len(lens)); j++ {
			if j > i && (j-i)%8 == 0 {
				sb.WriteByte(' ')
			}
			if lens[j] == 0 {
				sb.WriteByte('.')
			} else {
				sb.WriteByte("0123456789abcdef"[lens[j]])
			}
		}
		fmt.Fprintf(w, "      %3d  %s\n", i, sb.String())
	}
}

func cmdInspect(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := newFlags("inspect", stderr)
	showLens := fs.Bool("lengths", true, "print dynamic code lengths")
	maxBlocks := fs.Int("max-blocks", 0, "print at most this many blocks per member (0 = all)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	r, _, closeIn, err := input(fs, stdin)
	if err != nil {
		return err
	}
	defer closeIn()

	type memberStats struct {
		blocks  [3]int
		lits    int
		matches int
		mbytes  int64
	}
	var stats []memberStats
	var blockLines strings.Builder
	var perMember []string
	cur := -1
	shown := 0
	onBlock := func(m int, b inflate.BlockInfo) {
		if m != cur {
			if cur >= 0 {
				perMember = append(perMember, blockLines.String())
				blockLines.Reset()
			}
			cur, shown = m, 0
			stats = append(stats, memberStats{})
		}
		st := &stats[m]
		st.blocks[b.Type]++
		st.lits += b.Literals
		st.matches += b.Matches
		st.mbytes += b.MatchBytes
		if *maxBlocks > 0 && shown >= *maxBlocks {
			return
		}
		shown++
		w := &blockLines
		final := ""
		if b.Final {
			final = ", final"
		}
		fmt.Fprintf(w, "  block %d: %s%s, %d bits (header %d), starts at bit %d, %d bytes out\n",
			b.Index, inflate.BlockTypeName(b.Type), final, b.TotalBits, b.HeaderBits, b.StartBit, b.OutBytes)
		if b.Type == inflate.Stored {
			fmt.Fprintf(w, "    stored length %d\n", b.StoredLen)
			return
		}
		fmt.Fprintf(w, "    %d literals, %d matches covering %d bytes\n", b.Literals, b.Matches, b.MatchBytes)
		if b.Type == inflate.Dynamic {
			fmt.Fprintf(w, "    HLIT %d, HDIST %d, HCLEN %d\n", b.HLIT, b.HDIST, b.HCLEN)
			if *showLens {
				lengthRows(w, "code-length code", b.CodeLenLengths)
				lengthRows(w, "literal/length code", b.LitLengths)
				lengthRows(w, "distance code", b.DistLengths)
			}
		}
	}
	members, err := gzipfmt.Decompress(r, io.Discard, onBlock)
	if cur >= 0 {
		perMember = append(perMember, blockLines.String())
	}
	for i, m := range members {
		fmt.Fprintf(stdout, "member %d at byte %d\n", i+1, m.StartByte)
		fmt.Fprintf(stdout, "  method   %d (deflate)\n", m.Method)
		fmt.Fprintf(stdout, "  flags    %s\n", flagNames(m.Flags))
		if m.ModTime.IsZero() {
			fmt.Fprintf(stdout, "  mtime    0 (not set)\n")
		} else {
			fmt.Fprintf(stdout, "  mtime    %d (%s)\n", m.ModTime.Unix(), m.ModTime.UTC().Format(time.RFC3339))
		}
		fmt.Fprintf(stdout, "  xfl      %d\n", m.XFL)
		osName := osNames[m.OS]
		if osName == "" {
			osName = "other"
		}
		fmt.Fprintf(stdout, "  os       %d (%s)\n", m.OS, osName)
		if m.Name != "" {
			fmt.Fprintf(stdout, "  name     %q\n", m.Name)
		}
		if m.Comment != "" {
			fmt.Fprintf(stdout, "  comment  %q\n", m.Comment)
		}
		if m.Extra != nil {
			fmt.Fprintf(stdout, "  extra    %d bytes\n", len(m.Extra))
		}
		pct := 0.0
		if m.Size > 0 {
			pct = 100 * float64(m.DataBits) / 8 / float64(m.Size)
		}
		fmt.Fprintf(stdout, "  data     %d bytes from %d DEFLATE bytes (%.2f%%)\n", m.Size, (m.DataBits+7)/8, pct)
		fmt.Fprintf(stdout, "  crc32    %08x, isize %d\n", m.CRC32, m.ISize)
		if i < len(stats) {
			st := stats[i]
			fmt.Fprintf(stdout, "  blocks   %d stored, %d fixed, %d dynamic\n", st.blocks[0], st.blocks[1], st.blocks[2])
			fmt.Fprintf(stdout, "  symbols  %d literals, %d matches (%d bytes from matches)\n", st.lits, st.matches, st.mbytes)
		}
		if i < len(perMember) {
			fmt.Fprint(stdout, perMember[i])
		}
	}
	return err
}

func parseLevels(s string) ([]int, error) {
	var levels []int
	for _, p := range strings.Split(s, ",") {
		l, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil || l < 1 || l > 9 {
			return nil, usageError{fmt.Sprintf("bad level %q", p)}
		}
		levels = append(levels, l)
	}
	return levels, nil
}

func cmdBench(args []string, stdout, stderr io.Writer) error {
	fs := newFlags("bench", stderr)
	levelsFlag := fs.String("levels", "1,6,9", "comma-separated levels")
	minTime := fs.Duration("min-time", 100*time.Millisecond, "repeat each measurement for at least this long")
	if err := fs.Parse(args); err != nil {
		return err
	}
	levels, err := parseLevels(*levelsFlag)
	if err != nil {
		return err
	}
	paths := fs.Args()
	if len(paths) == 0 {
		paths = []string{"testdata"}
	}
	files, err := bench.Files(paths)
	if err != nil {
		return err
	}
	tools := bench.DefaultTools()
	if len(tools) < 3 {
		fmt.Fprintln(stderr, "note: gzip binary not found, comparing with compress/gzip only")
	}
	results, err := bench.Run(files, levels, tools, *minTime)
	if err != nil {
		return err
	}
	bench.Print(stdout, results)
	fmt.Fprintln(stdout, "\nratio = compressed / original; gzip(1) timings include process start-up")
	return nil
}
