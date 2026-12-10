package main

import (
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"text/tabwriter"
	"time"

	"tinylsm/lsm"
	"tinylsm/vfs"
)

type tradeoffConfig struct {
	name string
	seq  bool
	opts lsm.Options
}

// cmdTradeoffs fills the same keys under different settings and reports
// the three amplifications an LSM tree trades against each other.
func cmdTradeoffs(args []string, _ io.Reader, out io.Writer) error {
	fs := flag.NewFlagSet("tradeoffs", flag.ContinueOnError)
	n := fs.Int("n", 500000, "keys")
	valueSize := fs.Int("value", 100, "value size")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	mem := int64(1 << 20) // small memtables give many tables at this size
	base := lsm.Options{MemtableSize: mem, LevelBaseSize: 4 << 20, TargetFileSize: 1 << 20, BlockCacheSize: 1 << 20}
	with := func(f func(o *lsm.Options)) lsm.Options { o := base; f(&o); return o }
	configs := []tradeoffConfig{
		{"no compaction", false, with(func(o *lsm.Options) { o.DisableAutoCompaction = true })},
		{"leveled, no filter", false, with(func(o *lsm.Options) { o.BloomBitsPerKey = -1 })},
		{"leveled, 5 bits/key", false, with(func(o *lsm.Options) { o.BloomBitsPerKey = 5 })},
		{"leveled, 10 bits/key", false, base},
		{"leveled, 16 bits/key", false, with(func(o *lsm.Options) { o.BloomBitsPerKey = 16 })},
		{"fanout 4", false, with(func(o *lsm.Options) { o.LevelMultiplier = 4 })},
		{"sequential keys", true, base},
	}
	fmt.Fprintf(out, "%s keys, %d-byte values, overwritten once in random order; 1 MiB memtable, L1 target 4 MiB, 1 MiB tables, 1 MiB block cache\n", commas(int64(*n)), *valueSize)
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "setting\twrite amp\tspace amp\ttables\tlevels used\tblocks/get (hit)\tblocks/get (miss)\ttables searched/miss\tfill s\t")
	for _, c := range configs {
		o := c.opts
		o.FS = vfs.NewMem()
		db, err := lsm.Open("", &o)
		if err != nil {
			return err
		}
		rng := rand.New(rand.NewPCG(1, 1))
		value := make([]byte, *valueSize)
		var kbuf []byte
		start := time.Now()
		for round := 0; round < 2; round++ {
			perm := rng.Perm(*n)
			for i := 0; i < *n; i++ {
				k := i
				if !c.seq {
					k = perm[i]
				}
				for j := range value {
					value[j] = byte(rng.Uint32())
				}
				if err := db.Put(benchKey(kbuf, k), value); err != nil {
					return err
				}
			}
		}
		fill := time.Since(start).Seconds()
		st := db.Stats()
		reads := max(1, *n/20)
		blocks := func(miss bool) (float64, float64) {
			b0 := db.Stats()
			for i := 0; i < reads; i++ {
				k := benchKey(kbuf, rng.IntN(*n))
				if miss {
					k = append(k, '!')
				}
				db.Get(k)
			}
			b1 := db.Stats()
			return float64(b1.BlockReads-b0.BlockReads) / float64(reads), float64(b1.TableProbes-b0.TableProbes) / float64(reads)
		}
		hit, _ := blocks(false)
		miss, probes := blocks(true)
		tables, levels := 0, 0
		for _, l := range st.Levels {
			tables += l.Files
			if l.Files > 0 {
				levels++
			}
		}
		live := float64(*n) * float64(16+*valueSize)
		fmt.Fprintf(tw, "%s\t%.2f\t%.2f\t%d\t%d\t%.2f\t%.2f\t%.2f\t%.1f\t\n", c.name, st.WriteAmp(), float64(st.TableBytes())/live, tables, levels, hit, miss, probes, fill)
		db.Close()
	}
	tw.Flush()
	fmt.Fprintln(out, "write amp: bytes written to the log and tables per byte written by the caller")
	fmt.Fprintln(out, "space amp: table bytes per byte of live data (overwritten values not yet compacted away count)")
	fmt.Fprintln(out, "blocks/get: data blocks read from storage per lookup (index and filter are in memory)")
	return nil
}
