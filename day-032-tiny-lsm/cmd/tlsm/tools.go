package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"text/tabwriter"

	"tinylsm/base"
	"tinylsm/bloom"
	"tinylsm/lsm"
	"tinylsm/sstable"
	"tinylsm/vfs"
)

func cmdSST(args []string, _ io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("sst", flag.ContinueOnError)
	n := fs.Int("n", 10, "entries to print (0 for none, -1 for all)")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if err := need(pos, 1, "FILE"); err != nil {
		return err
	}
	dir, name := filepath.Split(pos[0])
	if dir == "" {
		dir = "."
	}
	osfs, err := vfs.OS(dir)
	if err != nil {
		return err
	}
	f, err := osfs.Open(name)
	if err != nil {
		return err
	}
	r, err := sstable.Open(f, 0, nil, nil)
	if err != nil {
		f.Close()
		return err
	}
	defer r.Close()
	in := r.Info()
	fmt.Fprintf(out, "%s: %s, %s entries in %d data blocks; index %s; filter %s (k=%d, %.1f bits per entry)\n",
		name, human(in.Size), commas(int64(in.Entries)), in.DataBlocks, human(int64(in.IndexBytes)), human(int64(in.FilterBytes)),
		in.FilterK, float64(in.FilterBytes*8)/float64(max(1, in.Entries)))
	it := r.NewIter()
	i, sets, dels := 0, 0, 0
	for it.First(); it.Valid(); it.Next() {
		if base.KindOf(it.Key()) == base.KindDelete {
			dels++
		} else {
			sets++
		}
		if *n < 0 || i < *n {
			v := it.Value()
			if len(v) > 40 {
				v = append(v[:37:37], "..."...)
			}
			fmt.Fprintf(out, "  %s = %q\n", base.Format(it.Key()), v)
		}
		i++
	}
	if *n >= 0 && i > *n {
		fmt.Fprintf(out, "  ... %d more\n", i-*n)
	}
	fmt.Fprintf(out, "%d sets, %d deletes\n", sets, dels)
	return it.Err()
}

func cmdCrash(args []string, _ io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("crash", flag.ContinueOnError)
	seeds := fs.Int("seeds", 1000, "number of trials")
	first := fs.Uint64("seed", 1, "first seed")
	writes := fs.Int("writes", 1000, "writes per trial")
	nosync := fs.Bool("nosync", false, "do not sync each write (recovery must still give a prefix)")
	verbose := fs.Bool("v", false, "print every trial")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	results := make([]lsm.CrashResult, *seeds)
	var wg sync.WaitGroup
	next := make(chan int)
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				results[i] = lsm.RunCrash(*first+uint64(i), *writes, !*nosync)
			}
		}()
	}
	for i := 0; i < *seeds; i++ {
		next <- i
	}
	close(next)
	wg.Wait()
	var failed, torn, manifestTorn, inflight, lost, lostWrites int
	var fsops int64
	for _, r := range results {
		fsops += r.FSOps
		if *verbose {
			fmt.Fprintf(out, "seed %d: crash at fs op %d of %d, %d writes returned, recovered %d\n", r.Seed, r.CrashAt, r.FSOps, r.Completed, r.Recovered)
		}
		if r.Err != nil {
			failed++
			fmt.Fprintf(out, "seed %d FAILED: %v\n", r.Seed, r.Err)
			continue
		}
		if r.Recovery.TornTail {
			torn++
		}
		if r.Recovery.ManifestTorn {
			manifestTorn++
		}
		switch {
		case r.Recovered > r.Completed:
			inflight++
		case r.Recovered < r.Completed:
			lost++
			lostWrites += r.Completed - r.Recovered
		}
	}
	mode := "sync on: every returned write must survive"
	if *nosync {
		mode = "sync off: any prefix of the writes may survive"
	}
	fmt.Fprintf(out, "%d trials of %d writes (%s), %s filesystem operations in all\n", *seeds, *writes, mode, commas(fsops))
	fmt.Fprintf(out, "  recovered state matched a prefix of the writes: %d of %d\n", *seeds-failed, *seeds)
	fmt.Fprintf(out, "  a log ended in a torn record: %d; the manifest did: %d\n", torn, manifestTorn)
	fmt.Fprintf(out, "  the write in flight survived: %d\n", inflight)
	fmt.Fprintf(out, "  returned writes lost (allowed only without sync): %d trials, %d writes\n", lost, lostWrites)
	if failed > 0 {
		return fmt.Errorf("%d trials failed", failed)
	}
	if !*nosync && lost > 0 {
		return fmt.Errorf("%d trials lost acknowledged writes", lost)
	}
	return nil
}

func cmdBloom(args []string, _ io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("bloom", flag.ContinueOnError)
	keys := fs.Int("keys", 100000, "keys in the filter")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	hashes := make([]uint64, *keys)
	for i := range hashes {
		hashes[i] = bloom.Hash([]byte(fmt.Sprintf("key%013d", i)))
	}
	probes := 1000000
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "bits/key\tk\tmeasured FPR\ttheory\tfilter size\t")
	for _, bits := range []int{2, 4, 6, 8, 10, 12, 16, 20} {
		f := bloom.Filter(bloom.Build(hashes, bits))
		fp := 0
		for i := 0; i < probes; i++ {
			if f.MayContain(bloom.Hash([]byte(fmt.Sprintf("miss%012d", i)))) {
				fp++
			}
		}
		fmt.Fprintf(tw, "%d\t%d\t%.4f%%\t%.4f%%\t%s\t\n", bits, bloom.K(bits), 100*float64(fp)/float64(probes), 100*bloom.TheoreticalFPR(bits), human(int64(len(f))))
	}
	tw.Flush()
	fmt.Fprintf(out, "%s keys, %s absent keys probed per row\n", commas(int64(*keys)), commas(int64(probes)))
	return nil
}

// tempDir makes a scratch directory for a benchmark.
func tempDir() (string, func(), error) {
	d, err := os.MkdirTemp("", "tlsm-bench-")
	if err != nil {
		return "", nil, err
	}
	return d, func() { os.RemoveAll(d) }, nil
}
