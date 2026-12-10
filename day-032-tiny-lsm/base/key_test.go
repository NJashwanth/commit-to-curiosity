package base

import (
	"sort"
	"testing"
)

func TestOrderAndParts(t *testing.T) {
	keys := [][]byte{
		MakeKey(nil, []byte("b"), 1, KindSet),
		MakeKey(nil, []byte("a"), 5, KindDelete),
		MakeKey(nil, []byte("a"), 7, KindSet),
		MakeKey(nil, []byte("a"), 5, KindSet),
		MakeKey(nil, []byte(""), 0, KindSet),
	}
	sort.Slice(keys, func(i, j int) bool { return Compare(keys[i], keys[j]) < 0 })
	want := []string{`""#0,SET`, `"a"#7,SET`, `"a"#5,SET`, `"a"#5,DEL`, `"b"#1,SET`}
	for i, k := range keys {
		if Format(k) != want[i] {
			t.Fatalf("pos %d: got %s want %s", i, Format(k), want[i])
		}
	}
	k := MakeKey(nil, []byte("xyz"), MaxSeq, KindDelete)
	if string(UserKey(k)) != "xyz" || Seq(k) != MaxSeq || KindOf(k) != KindDelete || !Valid(k) {
		t.Fatal("parts")
	}
	if Compare(k, k) != 0 {
		t.Fatal("self compare")
	}
	if Valid([]byte("short")) || Valid(append([]byte("k"), 9, 0, 0, 0, 0, 0, 0, 0)) {
		t.Fatal("invalid keys accepted")
	}
	if Format([]byte("x")) != `BAD("x")` {
		t.Fatal(Format([]byte("x")))
	}
	// SeekKey sorts before every visible version and after newer ones.
	s := SeekKey([]byte("a"), 6)
	if Compare(s, MakeKey(nil, []byte("a"), 7, KindSet)) <= 0 || Compare(s, MakeKey(nil, []byte("a"), 6, KindSet)) > 0 {
		t.Fatal("seek key position")
	}
}
