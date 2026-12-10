package main

import (
	"bufio"
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"

	"tinylsm/lsm"
)

func openFlags(name string) (*flag.FlagSet, *string) {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	dir := fs.String("db", "", "store directory")
	return fs, dir
}

func openDB(dir string, sync bool) (*lsm.DB, error) {
	if dir == "" {
		return nil, errors.New("-db DIR is required")
	}
	return lsm.Open(dir, &lsm.Options{Sync: sync})
}

func cmdPut(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("put")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if err := need(pos, 2, "KEY VALUE"); err != nil {
		return err
	}
	db, err := openDB(*dir, true)
	if err != nil {
		return err
	}
	if err := db.Put([]byte(pos[0]), []byte(pos[1])); err != nil {
		db.Close()
		return err
	}
	return db.Close()
}

func cmdGet(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("get")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if err := need(pos, 1, "KEY"); err != nil {
		return err
	}
	db, err := openDB(*dir, false)
	if err != nil {
		return err
	}
	defer db.Close()
	v, err := db.Get([]byte(pos[0]))
	if errors.Is(err, lsm.ErrNotFound) {
		return fmt.Errorf("%q: %w", pos[0], errNotFound)
	}
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "%s\n", v)
	return nil
}

func cmdDel(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("del")
	pos, err := parse(fs, args)
	if err != nil {
		return err
	}
	if err := need(pos, 1, "KEY"); err != nil {
		return err
	}
	db, err := openDB(*dir, true)
	if err != nil {
		return err
	}
	if err := db.Delete([]byte(pos[0])); err != nil {
		db.Close()
		return err
	}
	return db.Close()
}

func cmdScan(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("scan")
	from := fs.String("from", "", "first key (inclusive)")
	to := fs.String("to", "", "last key (exclusive)")
	prefix := fs.String("prefix", "", "only keys with this prefix")
	limit := fs.Int("limit", 0, "stop after this many keys")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	db, err := openDB(*dir, false)
	if err != nil {
		return err
	}
	defer db.Close()
	o := &lsm.IterOptions{Lower: []byte(*from), Upper: []byte(*to)}
	if *prefix != "" {
		o.Lower = []byte(*prefix)
		o.Upper = prefixEnd([]byte(*prefix))
	}
	it := db.NewIter(o)
	n := 0
	w := bufio.NewWriter(out)
	for it.First(); it.Valid() && (*limit == 0 || n < *limit); it.Next() {
		fmt.Fprintf(w, "%s\t%s\n", it.Key(), it.Value())
		n++
	}
	w.Flush()
	return it.Close()
}

// prefixEnd is the smallest key greater than every key with the prefix.
func prefixEnd(p []byte) []byte {
	end := bytes.Clone(p)
	for i := len(end) - 1; i >= 0; i-- {
		if end[i] < 0xff {
			end[i]++
			return end[:i+1]
		}
	}
	return nil
}

func cmdLoad(args []string, in io.Reader, out io.Writer) error {
	fs, dir := openFlags("load")
	sync := fs.Bool("sync", false, "sync every batch")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	db, err := openDB(*dir, *sync)
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	var b lsm.Batch
	n := 0
	for sc.Scan() {
		k, v, ok := bytes.Cut(sc.Bytes(), []byte("\t"))
		if !ok {
			db.Close()
			return fmt.Errorf("line %d: no tab", n+1)
		}
		b.Put(k, v)
		n++
		if b.Len() == 1000 {
			if err := db.Write(&b); err != nil {
				db.Close()
				return err
			}
			b.Reset()
		}
	}
	if err := db.Write(&b); err != nil {
		db.Close()
		return err
	}
	if err := sc.Err(); err != nil {
		db.Close()
		return err
	}
	fmt.Fprintf(out, "loaded %d keys\n", n)
	return db.Close()
}

func cmdStats(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("stats")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	db, err := openDB(*dir, false)
	if err != nil {
		return err
	}
	defer db.Close()
	fmt.Fprint(out, db.Stats())
	return nil
}

func cmdCompact(args []string, _ io.Reader, out io.Writer) error {
	fs, dir := openFlags("compact")
	if _, err := parse(fs, args); err != nil {
		return err
	}
	db, err := openDB(*dir, false)
	if err != nil {
		return err
	}
	before := db.Stats().TableBytes()
	if err := db.CompactAll(); err != nil {
		db.Close()
		return err
	}
	st := db.Stats()
	fmt.Fprintf(out, "tables: %s -> %s, %d stale entries dropped\n", human(before), human(st.TableBytes()), st.DroppedEntries)
	return db.Close()
}
