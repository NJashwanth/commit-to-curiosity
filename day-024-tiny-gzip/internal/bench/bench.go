// Package bench measures compression ratio and speed of tiny-gzip next to
// Go's compress/gzip and the system gzip binary. The oracles are only used
// here and in tests, never by the codec itself.
package bench

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/gzipfmt"
)

// Tool is one gzip implementation.
type Tool interface {
	Name() string
	Compress(in []byte, level int) ([]byte, error)
	Decompress(in []byte) ([]byte, error)
}

// TinyGzip is this project's codec.
type TinyGzip struct{}

func (TinyGzip) Name() string { return "tiny-gzip" }

func (TinyGzip) Compress(in []byte, level int) ([]byte, error) {
	var buf bytes.Buffer
	w, err := gzipfmt.NewWriter(&buf, level)
	if err != nil {
		return nil, err
	}
	w.Write(in)
	err = w.Close()
	return buf.Bytes(), err
}

func (TinyGzip) Decompress(in []byte) ([]byte, error) {
	var out bytes.Buffer
	_, err := gzipfmt.Decompress(bytes.NewReader(in), &out, nil)
	return out.Bytes(), err
}

// StdGzip is Go's compress/gzip.
type StdGzip struct{}

func (StdGzip) Name() string { return "compress/gzip" }

func (StdGzip) Compress(in []byte, level int) ([]byte, error) {
	var buf bytes.Buffer
	w, err := gzip.NewWriterLevel(&buf, level)
	if err != nil {
		return nil, err
	}
	w.Write(in)
	err = w.Close()
	return buf.Bytes(), err
}

func (StdGzip) Decompress(in []byte) ([]byte, error) {
	r, err := gzip.NewReader(bytes.NewReader(in))
	if err != nil {
		return nil, err
	}
	return io.ReadAll(r)
}

// SystemGzip runs the gzip binary. Its timings include starting a process.
type SystemGzip struct{ Path string }

func (SystemGzip) Name() string { return "gzip(1)" }

func (s SystemGzip) run(in []byte, args ...string) ([]byte, error) {
	cmd := exec.Command(s.Path, args...)
	cmd.Stdin = bytes.NewReader(in)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("%s: %v: %s", s.Path, err, stderr.String())
	}
	return out, nil
}

func (s SystemGzip) Compress(in []byte, level int) ([]byte, error) {
	return s.run(in, "-c", "-n", "-"+strconv.Itoa(level))
}

func (s SystemGzip) Decompress(in []byte) ([]byte, error) { return s.run(in, "-d", "-c") }

// DefaultTools returns tiny-gzip, compress/gzip and, if found on PATH, the
// gzip binary.
func DefaultTools() []Tool {
	tools := []Tool{TinyGzip{}, StdGzip{}}
	if p, err := exec.LookPath("gzip"); err == nil {
		tools = append(tools, SystemGzip{Path: p})
	}
	return tools
}

// Result is one tool on one input at one level.
type Result struct {
	File       string
	Tool       string
	Level      int
	Size       int
	Compressed int
	CompTime   time.Duration // per run
	DecompTime time.Duration // per run
}

// Ratio is compressed size over original size.
func (r Result) Ratio() float64 {
	if r.Size == 0 {
		return 0
	}
	return float64(r.Compressed) / float64(r.Size)
}

func mbps(n int, d time.Duration) float64 {
	if d <= 0 {
		return 0
	}
	return float64(n) / 1e6 / d.Seconds()
}

// timeIt runs f until minTime has passed (at least once) and returns the
// average duration per run.
func timeIt(minTime time.Duration, f func() error) (time.Duration, error) {
	start := time.Now()
	runs := 0
	for {
		if err := f(); err != nil {
			return 0, err
		}
		runs++
		if el := time.Since(start); el >= minTime {
			return el / time.Duration(runs), nil
		}
	}
}

// Files expands paths: directories contribute their regular files (not
// recursively, skipping .gz files), sorted by name.
func Files(paths []string) ([]string, error) {
	var out []string
	for _, p := range paths {
		st, err := os.Stat(p)
		if err != nil {
			return nil, err
		}
		if !st.IsDir() {
			out = append(out, p)
			continue
		}
		ents, err := os.ReadDir(p)
		if err != nil {
			return nil, err
		}
		for _, e := range ents {
			if e.Type().IsRegular() && filepath.Ext(e.Name()) != ".gz" {
				out = append(out, filepath.Join(p, e.Name()))
			}
		}
	}
	sort.Strings(out)
	if len(out) == 0 {
		return nil, errors.New("bench: no input files")
	}
	return out, nil
}

// Run compresses and decompresses every file with every tool at every level
// and checks that each round trip, and tiny-gzip's output read by every
// other tool, gives back the input.
func Run(files []string, levels []int, tools []Tool, minTime time.Duration) ([]Result, error) {
	var results []Result
	for _, f := range files {
		in, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		for _, level := range levels {
			var ours []byte
			for _, tool := range tools {
				var comp []byte
				ct, err := timeIt(minTime, func() (err error) {
					comp, err = tool.Compress(in, level)
					return err
				})
				if err != nil {
					return nil, err
				}
				if ours == nil {
					ours = comp
				}
				var dec []byte
				dt, err := timeIt(minTime, func() (err error) {
					dec, err = tool.Decompress(comp)
					return err
				})
				if err != nil {
					return nil, err
				}
				if !bytes.Equal(dec, in) {
					return nil, fmt.Errorf("bench: %s round trip of %s differs", tool.Name(), f)
				}
				if cross, err := tool.Decompress(ours); err != nil || !bytes.Equal(cross, in) {
					return nil, fmt.Errorf("bench: %s cannot read tiny-gzip output of %s: %v", tool.Name(), f, err)
				}
				results = append(results, Result{
					File: filepath.Base(f), Tool: tool.Name(), Level: level,
					Size: len(in), Compressed: len(comp), CompTime: ct, DecompTime: dt,
				})
			}
		}
	}
	return results, nil
}

// Totals sums results per (tool, level) into rows named "TOTAL".
func Totals(results []Result) []Result {
	idx := map[string]int{}
	var out []Result
	for _, r := range results {
		key := fmt.Sprintf("%s/%d", r.Tool, r.Level)
		i, ok := idx[key]
		if !ok {
			i = len(out)
			idx[key] = i
			out = append(out, Result{File: "TOTAL", Tool: r.Tool, Level: r.Level})
		}
		t := &out[i]
		t.Size += r.Size
		t.Compressed += r.Compressed
		t.CompTime += r.CompTime
		t.DecompTime += r.DecompTime
	}
	return out
}

// Print writes one table per level: a row per file and tool plus totals.
func Print(w io.Writer, results []Result) {
	all := append(append([]Result{}, results...), Totals(results)...)
	levels := []int{}
	seen := map[int]bool{}
	for _, r := range all {
		if !seen[r.Level] {
			seen[r.Level] = true
			levels = append(levels, r.Level)
		}
	}
	for li, level := range levels {
		if li > 0 {
			fmt.Fprintln(w)
		}
		fmt.Fprintf(w, "level %d\n", level)
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "file\ttool\tsize\tcompressed\tratio\tcompress MB/s\tdecompress MB/s\t")
		for _, r := range all {
			if r.Level != level {
				continue
			}
			fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%.2f%%\t%.1f\t%.1f\t\n", r.File, r.Tool, r.Size, r.Compressed,
				100*r.Ratio(), mbps(r.Size, r.CompTime), mbps(r.Size, r.DecompTime))
		}
		tw.Flush()
	}
}
