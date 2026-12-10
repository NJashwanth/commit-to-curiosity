package wal

import (
	"bytes"
	"errors"
	"io"
	"math/rand/v2"
	"testing"

	"tinylsm/vfs"
)

func writeLog(t *testing.T, fs *vfs.MemFS, recs [][]byte) {
	t.Helper()
	f, err := fs.Create("log")
	if err != nil {
		t.Fatal(err)
	}
	w := NewWriter(f)
	for _, r := range recs {
		if err := w.Add(r); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Sync(); err != nil {
		t.Fatal(err)
	}
	if w.Size() == 0 && len(recs) > 0 {
		t.Fatal("size")
	}
	w.Close()
}

func readAll(fs vfs.FS) ([][]byte, error) {
	f, err := fs.Open("log")
	if err != nil {
		return nil, err
	}
	r := NewReader(f)
	var out [][]byte
	for {
		rec, err := r.Next()
		if err != nil {
			if err == io.EOF {
				err = nil
			}
			return out, err
		}
		out = append(out, append([]byte(nil), rec...))
	}
}

func randomRecords(rng *rand.Rand, n int) [][]byte {
	var recs [][]byte
	for i := 0; i < n; i++ {
		size := rng.IntN(100)
		switch rng.IntN(10) {
		case 0:
			size = rng.IntN(3 * BlockSize)
		case 1:
			size = BlockSize - HeaderSize - rng.IntN(10)
		case 2:
			size = 0
		}
		r := make([]byte, size)
		for j := range r {
			r[j] = byte(rng.IntN(256))
		}
		recs = append(recs, r)
	}
	return recs
}

func TestRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for trial := 0; trial < 20; trial++ {
		fs := vfs.NewMem()
		recs := randomRecords(rng, 60)
		writeLog(t, fs, recs)
		got, err := readAll(fs)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(recs) {
			t.Fatalf("got %d records want %d", len(got), len(recs))
		}
		for i := range recs {
			if !bytes.Equal(got[i], recs[i]) {
				t.Fatalf("record %d differs", i)
			}
		}
	}
}

// Every truncation of a log yields a prefix of its records, then a clean
// end or ErrTorn, and never a wrong record.
func TestEveryTruncationIsAPrefix(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	recs := randomRecords(rng, 25)
	fs := vfs.NewMem()
	writeLog(t, fs, recs)
	f, _ := fs.Open("log")
	full := make([]byte, f.Size())
	f.ReadAt(full, 0)
	step := max(1, len(full)/4000)
	for cut := 0; cut <= len(full); cut += step {
		for _, zeros := range []int{0, 1, 9, 40} {
			tfs := vfs.NewMem()
			w, _ := tfs.Create("log")
			w.Write(full[:cut])
			w.Write(make([]byte, zeros))
			got, err := readAll(tfs)
			if err != nil && !errors.Is(err, ErrTorn) {
				t.Fatalf("cut %d zeros %d: %v", cut, zeros, err)
			}
			if len(got) > len(recs) {
				t.Fatal("too many records")
			}
			for i := range got {
				if !bytes.Equal(got[i], recs[i]) {
					t.Fatalf("cut %d: record %d differs", cut, i)
				}
			}
		}
	}
}

func TestCorruptionDetected(t *testing.T) {
	recs := [][]byte{[]byte("alpha"), bytes.Repeat([]byte("b"), 2*BlockSize), []byte("gamma"), []byte("delta")}
	fs := vfs.NewMem()
	writeLog(t, fs, recs)
	f, _ := fs.Open("log")
	full := make([]byte, f.Size())
	f.ReadAt(full, 0)

	try := func(mut func([]byte)) error {
		b := append([]byte(nil), full...)
		mut(b)
		tfs := vfs.NewMem()
		w, _ := tfs.Create("log")
		w.Write(b)
		_, err := readAll(tfs)
		return err
	}
	if err := try(func(b []byte) { b[HeaderSize+1] ^= 1 }); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("payload flip: %v", err)
	}
	if err := try(func(b []byte) { b[6] = 9 }); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("bad type: %v", err)
	}
	if err := try(func(b []byte) { b[4] = 0xff; b[5] = 0xff }); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("bad length: %v", err)
	}
	// A run of zeros in the middle, followed by data, is corruption.
	if err := try(func(b []byte) { copy(b[0:HeaderSize+5], make([]byte, HeaderSize+5)) }); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("zeros in middle: %v", err)
	}
	// Fragments out of order: make the first fragment of the big record "full".
	off := HeaderSize + 5
	if err := try(func(b []byte) { b[off+6] = typeMiddle }); !errors.Is(err, ErrCorrupt) {
		t.Fatalf("middle without first: %v", err)
	}
}

func TestBadFragmentSequences(t *testing.T) {
	frag := func(typ byte, payload string) []byte {
		w := &Writer{}
		_ = w
		h := make([]byte, HeaderSize)
		crc := crcOf(typ, []byte(payload))
		h[0], h[1], h[2], h[3] = byte(crc), byte(crc>>8), byte(crc>>16), byte(crc>>24)
		h[4], h[5], h[6] = byte(len(payload)), 0, typ
		return append(h, payload...)
	}
	cases := map[string][][]byte{
		"first-first": {frag(typeFirst, "a"), frag(typeFirst, "b")},
		"first-full":  {frag(typeFirst, "a"), frag(typeFull, "b")},
		"last-alone":  {frag(typeLast, "a"), frag(typeFull, "b")},
	}
	for name, frags := range cases {
		tfs := vfs.NewMem()
		w, _ := tfs.Create("log")
		for _, f := range frags {
			w.Write(f)
		}
		if _, err := readAll(tfs); !errors.Is(err, ErrCorrupt) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	// A first fragment with nothing after it is torn.
	tfs := vfs.NewMem()
	w, _ := tfs.Create("log")
	w.Write(frag(typeFirst, "a"))
	if _, err := readAll(tfs); !errors.Is(err, ErrTorn) {
		t.Fatalf("lonely first: %v", err)
	}
}
