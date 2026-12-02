package corpus

import (
	"bytes"
	"io"
	"testing"
)

func TestDeterministic(t *testing.T) {
	a, b := Standard(), Standard()
	for i := range a {
		if !bytes.Equal(a[i].Data, b[i].Data) || len(a[i].Data) == 0 {
			t.Fatalf("%s not deterministic", a[i].Name)
		}
	}
	if !bytes.Contains(a[0].Data, []byte("the")) {
		t.Fatal("prose has no words")
	}
}

func TestReader(t *testing.T) {
	r := NewReader(5<<20 + 3)
	n, err := io.Copy(io.Discard, r)
	if err != nil || n != 5<<20+3 {
		t.Fatalf("read %d, %v", n, err)
	}
}
