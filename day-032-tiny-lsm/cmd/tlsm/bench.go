package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"strings"
	"text/tabwriter"
	"time"

	"tinylsm/lsm"
	"tinylsm/vfs"
)

func benchKey(buf []byte, i int) []byte { return fmt.Appendf(buf[:0], "key%013d", i) }

func cmdBench(args []string, _ io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("bench", flag.ContinueOnError)
	n := fs.Int("n", 1000000, "number of keys")
	valueSize := fs.Int("value", 100, "value size in bytes")
	workloads := fs.String("workloads", "fillrandom,readrandom,readmissing,seekrandom,scan,overwrite,readrandom,compact,readrandom", "comma-separated workloads: fillseq, fillrandom, overwrite, readrandom, readmissing, seekrandom, scan, compact, deleteall, stats")
	bits := fs.Int("bloom", 10, "Bloom filter bits per key (-1 disables)")
	mem := fs.Bool("mem", false, "keep the store in memory instead of a temporary directory")
	sync := fs.Bool("sync", false, "sync the log on every write")
	batch := fs.Int("batch", 1, "writes per batch")
	memtable := fs.Int64("memtable", 4<<20, "memtable size in bytes")
	cache := fs.Int64("cache", 8<<20, "block cache size in bytes")
	noCompact := fs.Bool("nocompact", false, "disable automatic compaction")
	seed := fs.Uint64("seed", 1, "random seed")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	opts := &lsm.Options{BloomBitsPerKey: *bits, Sync: *sync, MemtableSize: *memtable, BlockCacheSize: *cache, DisableAutoCompaction: *noCompact}
	dir := ""
	where := "in memory"
	if *mem {
		opts.FS = vfs.NewMem()
	} else {
		d, cleanup, err := tempDir()
		if err != nil {
			return err
		}
		defer cleanup()
		dir, where = d, "in "+d
	}
	db, err := lsm.Open(dir, opts)
	if err != nil {
		return err
	}
	defer db.Close()
	fmt.Fprintf(out, "%s keys of 16 bytes, values of %d bytes, filter %d bits/key, store %s\n", commas(int64(*n)), *valueSize, *bits, where)
	rng := rand.New(rand.NewPCG(*seed, 3))
	value := make([]byte, *valueSize)
	var kbuf []byte
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "workload\tops\tseconds\tops/s\tMB/s\tnotes\t")
	round := 0
	write := func(order func(i int) int, del bool) error {
		round++
		var b lsm.Batch
		for i := 0; i < *n; i++ {
			k := benchKey(kbuf, order(i))
			if del {
				b.Delete(k)
			} else {
				for j := range value {
					value[j] = byte(rng.Uint32())
				}
				b.Put(k, value)
			}
			if b.Len() >= *batch {
				if err := db.Write(&b); err != nil {
					return err
				}
				b.Reset()
			}
		}
		return db.Write(&b)
	}
	for _, w := range strings.Split(*workloads, ",") {
		before := db.Stats()
		start := time.Now()
		ops := *n
		var note string
		var err error
		switch w {
		case "fillseq":
			err = write(func(i int) int { return i }, false)
		case "fillrandom", "overwrite":
			perm := rng.Perm(*n)
			if w == "overwrite" {
				for i := range perm {
					perm[i] = rng.IntN(*n)
				}
			}
			err = write(func(i int) int { return perm[i] }, false)
		case "deleteall":
			err = write(func(i int) int { return i }, true)
		case "readrandom", "readmissing":
			ops = max(1, *n/10)
			found := 0
			for i := 0; i < ops; i++ {
				k := benchKey(kbuf, rng.IntN(*n))
				if w == "readmissing" {
					k = append(k, '!') // sorts between two real keys
				}
				_, gerr := db.Get(k)
				if gerr == nil {
					found++
				} else if !errors.Is(gerr, lsm.ErrNotFound) {
					err = gerr
					break
				}
			}
			after := db.Stats()
			gets := float64(after.Gets - before.Gets)
			note = fmt.Sprintf("%.1f%% found, %.2f tables searched and %.2f blocks read per get, filters skipped %d tables",
				100*float64(found)/float64(ops), float64(after.TableProbes-before.TableProbes)/gets,
				float64(after.BlockReads-before.BlockReads)/gets, after.BloomNegatives-before.BloomNegatives)
		case "seekrandom":
			ops = max(1, *n/100)
			for i := 0; i < ops; i++ {
				it := db.NewIter(nil)
				it.SeekGE(benchKey(kbuf, rng.IntN(*n)))
				for j := 0; j < 10 && it.Valid(); j++ {
					it.Next()
				}
				if cerr := it.Close(); cerr != nil {
					err = cerr
				}
			}
			note = "seek, then 10 nexts"
		case "scan":
			it := db.NewIter(nil)
			ops = 0
			for it.First(); it.Valid(); it.Next() {
				ops++
			}
			err = it.Close()
			note = fmt.Sprintf("%s live keys", commas(int64(ops)))
		case "compact":
			ops = 1
			err = db.CompactAll()
		case "stats":
			fmt.Fprint(tw, "\n")
			tw.Flush()
			fmt.Fprint(out, db.Stats())
			continue
		default:
			return fmt.Errorf("unknown workload %q", w)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", w, err)
		}
		secs := time.Since(start).Seconds()
		after := db.Stats()
		mbs := ""
		if user := after.UserBytes - before.UserBytes; user > 0 {
			written := (after.WALBytes + after.FlushBytes + after.CompactionBytesWritten) - (before.WALBytes + before.FlushBytes + before.CompactionBytesWritten)
			mbs = fmt.Sprintf("%.1f", float64(user)/secs/1e6)
			note = fmt.Sprintf("write amplification %.2f, %d compactions (%d trivial moves)", float64(written)/float64(user),
				after.Compactions-before.Compactions, after.TrivialMoves-before.TrivialMoves)
		}
		if w == "compact" {
			note = fmt.Sprintf("tables %s -> %s, %s stale entries dropped", human(before.TableBytes()), human(after.TableBytes()), commas(after.DroppedEntries-before.DroppedEntries))
		}
		fmt.Fprintf(tw, "%s\t%s\t%.2f\t%s\t%s\t%s\t\n", w, commas(int64(ops)), secs, commas(int64(float64(ops)/secs)), mbs, note)
	}
	tw.Flush()
	st := db.Stats()
	live := int64(*n) * int64(16+*valueSize)
	fmt.Fprintf(out, "\n%s", st)
	fmt.Fprintf(out, "space: %s in tables for %s of live keys and values (%.2fx)\n", human(st.TableBytes()), human(live), float64(st.TableBytes())/float64(live))
	return nil
}
