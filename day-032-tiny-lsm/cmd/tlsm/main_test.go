package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func tlsm(t *testing.T, stdin string, args ...string) (string, int) {
	t.Helper()
	var out, errb bytes.Buffer
	code := run(args, strings.NewReader(stdin), &out, &errb)
	return out.String() + errb.String(), code
}

func TestStoreCommands(t *testing.T) {
	dir := t.TempDir()
	db := filepath.Join(dir, "db")
	if out, code := tlsm(t, "", "put", "-db", db, "apple", "red"); code != 0 {
		t.Fatal(out)
	}
	tlsm(t, "", "put", "-db", db, "banana", "yellow")
	if out, _ := tlsm(t, "", "get", "-db", db, "apple"); out != "red\n" {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "get", "-db", db, "cherry"); code != 1 || !strings.Contains(out, "not found") {
		t.Fatal(out, code)
	}
	var load strings.Builder
	for i := 0; i < 3000; i++ {
		load.WriteString("fruit" + strings.Repeat("x", i%7) + string(rune('a'+i%26)) + "\tv\n")
	}
	if out, code := tlsm(t, load.String(), "load", "-db", db); code != 0 || !strings.Contains(out, "loaded 3000") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "no tab\n", "load", "-db", db); code == 0 {
		t.Fatal(out)
	}
	tlsm(t, "", "del", "-db", db, "banana")
	out, _ := tlsm(t, "", "scan", "-db", db, "-limit", "2")
	if out != "apple\tred\nfruita\tv\n" {
		t.Fatalf("%q", out)
	}
	if out, _ := tlsm(t, "", "scan", "-db", db, "-prefix", "fruitxxxxxxa"); out != "fruitxxxxxxa\tv\n" {
		t.Fatalf("%q", out)
	}
	if out, _ := tlsm(t, "", "scan", "-db", db, "-from", "b", "-to", "fruitb"); out != "fruita\tv\n" {
		t.Fatalf("%q", out)
	}
	if out, _ := tlsm(t, "", "stats", "-db", db); !strings.Contains(out, "write amplification") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "compact", "-db", db); code != 0 || !strings.Contains(out, "stale entries dropped") {
		t.Fatal(out)
	}
	ents, _ := os.ReadDir(db)
	var sst string
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".sst") {
			sst = filepath.Join(db, e.Name())
		}
	}
	if out, code := tlsm(t, "", "sst", sst, "-n", "3"); code != 0 || !strings.Contains(out, "data blocks") || !strings.Contains(out, "more") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "sst", filepath.Join(db, "CURRENT")); code == 0 {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "sst", "missing.sst"); code == 0 {
		t.Fatal(out)
	}
}

func TestUsageAndErrors(t *testing.T) {
	if _, code := tlsm(t, ""); code != 2 {
		t.Fatal("no args")
	}
	if out, code := tlsm(t, "", "help"); code != 0 || !strings.Contains(out, "usage") {
		t.Fatal(out)
	}
	if _, code := tlsm(t, "", "frobnicate"); code != 2 {
		t.Fatal("unknown")
	}
	for _, args := range [][]string{{"get"}, {"put", "-db", "x", "k"}, {"get", "-db", "x"}, {"del", "-db", "x"}, {"sst"}, {"scan", "-bogus"}, {"bench", "-workloads", "nope", "-n", "10", "-mem"}} {
		if out, code := tlsm(t, "", args...); code == 0 {
			t.Fatal(args, out)
		}
	}
	if _, code := tlsm(t, "", "stats", "-h"); code != 0 {
		t.Fatal("-h")
	}
	if prefixEnd([]byte{0xff}) != nil || string(prefixEnd([]byte("a\xff"))) != "b" {
		t.Fatal("prefixEnd")
	}
	if commas(-1234567) != "-1,234,567" || human(3<<30) != "3.00 GiB" || human(5) != "5 B" {
		t.Fatal(commas(-1234567), human(3<<30))
	}
}

func TestToolCommands(t *testing.T) {
	if out, code := tlsm(t, "", "crash", "-seeds", "20", "-writes", "200"); code != 0 || !strings.Contains(out, "20 of 20") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "crash", "-seeds", "10", "-writes", "200", "-nosync", "-v"); code != 0 || !strings.Contains(out, "sync off") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "bloom", "-keys", "2000"); code != 0 || !strings.Contains(out, "theory") {
		t.Fatal(out)
	}
	out, code := tlsm(t, "", "bench", "-n", "20000", "-mem", "-memtable", "65536",
		"-workloads", "fillseq,fillrandom,overwrite,readrandom,readmissing,seekrandom,scan,compact,stats,deleteall,compact")
	if code != 0 || !strings.Contains(out, "readmissing") || !strings.Contains(out, "space:") {
		t.Fatal(out)
	}
	if out, code := tlsm(t, "", "bench", "-n", "5000", "-batch", "100", "-bloom", "-1", "-workloads", "fillrandom,readrandom"); code != 0 {
		t.Fatal(out)
	}
}

func TestTradeoffs(t *testing.T) {
	out, code := tlsm(t, "", "tradeoffs", "-n", "20000")
	if code != 0 || !strings.Contains(out, "no compaction") || !strings.Contains(out, "sequential keys") {
		t.Fatal(out)
	}
	if _, code := tlsm(t, "", "tradeoffs", "-x"); code == 0 {
		t.Fatal("bad flag")
	}
}
