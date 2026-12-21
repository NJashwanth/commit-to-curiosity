// Command tbz is a bzip2 compressor and decompressor written from scratch,
// with tools to look inside .bz2 files.
//
//	tbz c [-1..-9] [-j N] [-random] [-o out] file|-   compress
//	tbz d [-o out] file.bz2|-                        decompress
//	tbz t file.bz2...                                test integrity
//	tbz explain file.bz2                             per-block anatomy
//	tbz stages [-1..-9] file                         what each stage does
//	tbz recover [-o out] file.bz2                    salvage undamaged blocks
//	tbz oracle [-levels 1,9] path...                 compare with bzip2 byte for byte
//	tbz bench [-j N] file...                         speed against bzip2 and Go
package main

import (
	"bytes"
	gobz "compress/bzip2"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"tinybzip2/bz"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

const usage = `usage: tbz <command> [options]
  c [-1..-9] [-j N] [-random] [-o out] file|-   compress (writes file.bz2)
  d [-o out] file.bz2|-                        decompress
  t file.bz2...                                test integrity
  explain file.bz2                             show every block's anatomy
  stages [-1..-9] file                         what each stage does to each block
  recover [-o out] file.bz2                    salvage the undamaged blocks
  oracle [-levels 1,9] path...                 compare with bzip2 byte for byte
  bench [-j N] file...                         time against bzip2 and Go
`

var levelArg = regexp.MustCompile(`^-[1-9]$`)

// splitLevel pulls a -1..-9 flag out of args.
func splitLevel(args []string, def int) (int, []string) {
	level := def
	var rest []string
	for _, a := range args {
		if levelArg.MatchString(a) {
			level = int(a[1] - '0')
		} else {
			rest = append(rest, a)
		}
	}
	return level, rest
}

func readInput(name string, stdin io.Reader) ([]byte, error) {
	if name == "-" {
		return io.ReadAll(stdin)
	}
	return os.ReadFile(name)
}

func writeOutput(name string, data []byte, stdout io.Writer) error {
	if name == "-" {
		_, err := stdout.Write(data)
		return err
	}
	return os.WriteFile(name, data, 0o644)
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	cmd, args := args[0], args[1:]
	var err error
	switch cmd {
	case "c", "compress":
		err = cmdCompress(args, stdin, stdout, stderr)
	case "d", "decompress":
		err = cmdDecompress(args, stdin, stdout)
	case "t", "test":
		err = cmdTest(args, stdout)
	case "explain":
		err = cmdExplain(args, stdout)
	case "stages":
		err = cmdStages(args, stdout)
	case "recover":
		err = cmdRecover(args, stdout)
	case "oracle":
		err = cmdOracle(args, stdout)
	case "bench":
		err = cmdBench(args, stdout)
	default:
		fmt.Fprint(stderr, usage)
		return 2
	}
	if err != nil {
		fmt.Fprintln(stderr, "tbz:", err)
		return 1
	}
	return 0
}

func cmdCompress(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	level, args := splitLevel(args, 9)
	fl := flag.NewFlagSet("c", flag.ContinueOnError)
	fl.SetOutput(stderr)
	jobs := fl.Int("j", 1, "worker goroutines")
	random := fl.Bool("random", false, "write randomised blocks (old bzip2 0.9.0 style)")
	out := fl.String("o", "", "output file (- for stdout)")
	if err := fl.Parse(args); err != nil {
		return err
	}
	if fl.NArg() != 1 {
		return errors.New("compress needs one input")
	}
	in := fl.Arg(0)
	data, err := readInput(in, stdin)
	if err != nil {
		return err
	}
	e := bz.Encoder{Level: level, Workers: *jobs, Randomise: *random}
	comp := e.Compress(data)
	name := *out
	if name == "" {
		name = "-"
		if in != "-" {
			name = in + ".bz2"
		}
	}
	return writeOutput(name, comp, stdout)
}

func cmdDecompress(args []string, stdin io.Reader, stdout io.Writer) error {
	fl := flag.NewFlagSet("d", flag.ContinueOnError)
	out := fl.String("o", "", "output file (- for stdout)")
	if err := fl.Parse(args); err != nil {
		return err
	}
	if fl.NArg() != 1 {
		return errors.New("decompress needs one input")
	}
	in := fl.Arg(0)
	data, err := readInput(in, stdin)
	if err != nil {
		return err
	}
	plain, err := bz.Decompress(data)
	if err != nil {
		return err
	}
	name := *out
	if name == "" {
		name = "-"
		if in != "-" {
			name = strings.TrimSuffix(in, ".bz2")
			if name == in {
				name = in + ".out"
			}
		}
	}
	return writeOutput(name, plain, stdout)
}

func cmdTest(args []string, stdout io.Writer) error {
	if len(args) == 0 {
		return errors.New("test needs files")
	}
	bad := 0
	for _, f := range args {
		data, err := os.ReadFile(f)
		if err == nil {
			_, err = bz.Decompress(data)
		}
		if err != nil {
			bad++
			fmt.Fprintf(stdout, "%s: %v\n", f, err)
		} else {
			fmt.Fprintf(stdout, "%s: ok\n", f)
		}
	}
	if bad > 0 {
		return fmt.Errorf("%d of %d files failed", bad, len(args))
	}
	return nil
}

func cmdExplain(args []string, stdout io.Writer) error {
	if len(args) != 1 {
		return errors.New("explain needs one file")
	}
	data, err := os.ReadFile(args[0])
	if err != nil {
		return err
	}
	var blocks []bz.BlockInfo
	d := bz.Decoder{Info: func(b bz.BlockInfo) { blocks = append(blocks, b) }}
	plain, err := d.Decompress(data)
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "%s: %d bytes -> %d bytes (%.3f bits per byte), %d blocks\n",
		args[0], len(data), len(plain), 8*float64(len(data))/float64(max(1, len(plain))), len(blocks))
	fmt.Fprintf(stdout, "%3s %3s %9s %8s %8s %8s %5s %3s %5s %8s %7s %7s %7s %9s %6s\n",
		"st", "blk", "bit@", "out", "rle1", "symbols", "used", "tbl", "sels", "origPtr",
		"hdr+map", "selbits", "tblbits", "databits", "bpb")
	for _, b := range blocks {
		rnd := ""
		if b.Randomised {
			rnd = " randomised"
		}
		fmt.Fprintf(stdout, "%3d %3d %9d %8d %8d %8d %5d %3d %5d %8d %7d %7d %7d %9d %6.3f%s\n",
			b.Stream, b.Index, b.BitOffset, b.OutLen, b.BWTLen, b.MTFSymbols, b.InUse, b.Groups,
			b.Selectors, b.OrigPtr, b.HeaderBits+b.MapBits, b.SelectorBits, b.TableBits, b.DataBits,
			float64(b.Bits)/float64(max(1, b.OutLen)), rnd)
	}
	return nil
}

func cmdStages(args []string, stdout io.Writer) error {
	level, args := splitLevel(args, 9)
	if len(args) != 1 {
		return errors.New("stages needs one file")
	}
	data, err := os.ReadFile(args[0])
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "%3s %9s %9s %9s %7s %8s %8s %8s %8s\n",
		"blk", "input", "after-rle", "symbols", "same%", "order-0", "mtf-H", "coded", "tables")
	for i, s := range bz.Stages(data, level) {
		fmt.Fprintf(stdout, "%3d %9d %9d %9d %6.1f%% %8.3f %8.3f %8.3f %8.3f\n",
			i, s.Input, s.RLE1, s.MTFSymbols, 100*s.ZeroShare, s.Order0, s.MTFEntropy,
			float64(s.CodedBits-s.TableBits)/float64(max(1, s.Input)),
			float64(s.TableBits)/float64(max(1, s.Input)))
	}
	fmt.Fprintln(stdout, "(order-0, mtf-H, coded and tables in bits per input byte; same% = BWT output bytes equal to the one before)")
	return nil
}

func cmdRecover(args []string, stdout io.Writer) error {
	fl := flag.NewFlagSet("recover", flag.ContinueOnError)
	out := fl.String("o", "", "write the recovered bytes here")
	if err := fl.Parse(args); err != nil {
		return err
	}
	if fl.NArg() != 1 {
		return errors.New("recover needs one file")
	}
	data, err := os.ReadFile(fl.Arg(0))
	if err != nil {
		return err
	}
	pieces := bz.Recover(data)
	var all []byte
	good := 0
	for i, p := range pieces {
		status := "ok"
		if !p.OK {
			status = "LOST: " + p.Err.Error()
		} else {
			good++
			all = append(all, p.Data...)
		}
		fmt.Fprintf(stdout, "block %3d at bit %10d, %9d bits, crc %08x: %s\n", i, p.BitOffset, p.Bits, p.CRC, status)
	}
	fmt.Fprintf(stdout, "%d of %d blocks recovered, %d bytes\n", good, len(pieces), len(all))
	if *out != "" {
		return os.WriteFile(*out, all, 0o644)
	}
	return nil
}

// collect expands directories into their regular files, sorted.
func collect(paths []string) ([]string, error) {
	var files []string
	for _, p := range paths {
		st, err := os.Stat(p)
		if err != nil {
			return nil, err
		}
		if !st.IsDir() {
			files = append(files, p)
			continue
		}
		err = filepath.WalkDir(p, func(path string, d fs.DirEntry, err error) error {
			if err == nil && d.Type().IsRegular() {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			return nil, err
		}
	}
	sort.Strings(files)
	return files, nil
}

func bzip2Run(data []byte, args ...string) ([]byte, error) {
	cmd := exec.Command("bzip2", args...)
	cmd.Stdin = bytes.NewReader(data)
	return cmd.Output()
}

func cmdOracle(args []string, stdout io.Writer) error {
	fl := flag.NewFlagSet("oracle", flag.ContinueOnError)
	levels := fl.String("levels", "1,9", "comma-separated levels")
	if err := fl.Parse(args); err != nil {
		return err
	}
	var lv []int
	for _, s := range strings.Split(*levels, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 1 || n > 9 {
			return fmt.Errorf("bad level %q", s)
		}
		lv = append(lv, n)
	}
	files, err := collect(fl.Args())
	if err != nil {
		return err
	}
	if _, err := exec.LookPath("bzip2"); err != nil {
		return errors.New("oracle needs bzip2 on PATH")
	}
	same, diff, decOK, total := 0, 0, 0, 0
	var bytesIn int64
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		bytesIn += int64(len(data))
		for _, level := range lv {
			total++
			want, err := bzip2Run(data, "-c", fmt.Sprintf("-%d", level))
			if err != nil {
				return err
			}
			got := (&bz.Encoder{Level: level}).Compress(data)
			if bytes.Equal(got, want) {
				same++
			} else {
				diff++
				fmt.Fprintf(stdout, "DIFFERS: %s -%d\n", f, level)
			}
			if back, err := bz.Decompress(want); err == nil && bytes.Equal(back, data) {
				decOK++
			} else {
				fmt.Fprintf(stdout, "DECODE FAILS: %s -%d: %v\n", f, level, err)
			}
		}
	}
	fmt.Fprintf(stdout, "%d files, %d bytes, levels %s: %d of %d compressions identical to bzip2, %d of %d bzip2 files decoded exactly\n",
		len(files), bytesIn, *levels, same, total, decOK, total)
	if diff > 0 || decOK != total {
		return errors.New("oracle found differences")
	}
	return nil
}

func timeIt(reps int, f func()) time.Duration {
	best := time.Duration(1<<62 - 1)
	for i := 0; i < reps; i++ {
		t := time.Now()
		f()
		if d := time.Since(t); d < best {
			best = d
		}
	}
	return best
}

func cmdBench(args []string, stdout io.Writer) error {
	fl := flag.NewFlagSet("bench", flag.ContinueOnError)
	jobs := fl.Int("j", runtime.NumCPU(), "workers for the parallel run")
	reps := fl.Int("reps", 3, "best of this many runs")
	if err := fl.Parse(args); err != nil {
		return err
	}
	if fl.NArg() == 0 {
		return errors.New("bench needs files")
	}
	_, haveRef := exec.LookPath("bzip2")
	fmt.Fprintf(stdout, "%-22s %10s %7s %9s %9s %9s %9s %9s %9s\n", "file", "bytes", "ratio",
		"tbz-c", fmt.Sprintf("tbz-c-j%d", *jobs), "bzip2-c", "tbz-d", "bzip2-d", "go-d")
	for _, f := range fl.Args() {
		data, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		var comp []byte
		c1 := timeIt(*reps, func() { comp = (&bz.Encoder{}).Compress(data) })
		cj := timeIt(*reps, func() { (&bz.Encoder{Workers: *jobs}).Compress(data) })
		dt := timeIt(*reps, func() { bz.Decompress(comp) })
		gd := timeIt(*reps, func() { io.Copy(io.Discard, gobz.NewReader(bytes.NewReader(comp))) })
		rc, rd := "-", "-"
		if haveRef == nil {
			rc = fmt.Sprintf("%.3f", timeIt(*reps, func() { bzip2Run(data, "-c", "-9") }).Seconds())
			rd = fmt.Sprintf("%.3f", timeIt(*reps, func() { bzip2Run(comp, "-d", "-c") }).Seconds())
		}
		fmt.Fprintf(stdout, "%-22s %10d %7.3f %9.3f %9.3f %9s %9.3f %9s %9.3f\n", filepath.Base(f), len(data),
			float64(len(data))/float64(len(comp)), c1.Seconds(), cj.Seconds(), rc, dt.Seconds(), rd, gd.Seconds())
	}
	fmt.Fprintln(stdout, "(seconds, best of", *reps, "runs; bzip2 times include starting the process and the pipe)")
	return nil
}
