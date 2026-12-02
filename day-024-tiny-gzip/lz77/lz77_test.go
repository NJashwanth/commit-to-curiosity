package lz77

import (
	"bytes"
	"math/rand"
	"strings"
	"testing"
)

// expand rebuilds the input from tokens.
func expand(t testing.TB, toks []Token) []byte {
	t.Helper()
	var out []byte
	for i, tk := range toks {
		if !tk.IsMatch() {
			out = append(out, tk.Lit())
			continue
		}
		l, d := tk.Length(), tk.Dist()
		if l < MinMatch || l > MaxMatch || d < 1 || d > WindowSize || d > len(out) {
			t.Fatalf("token %d: bad match %v with %d bytes out", i, tk, len(out))
		}
		for j := 0; j < l; j++ {
			out = append(out, out[len(out)-d])
		}
	}
	return out
}

// tokenize runs a whole input through a matcher, feeding it chunk bytes at a
// time, and checks the covered-byte counts.
func tokenize(t testing.TB, level int, in []byte, chunk int) []Token {
	t.Helper()
	m, err := NewMatcher(level)
	if err != nil {
		t.Fatal(err)
	}
	var toks []Token
	total := 0
	for len(in) > 0 {
		n := m.Fill(in[:min(chunk, len(in))])
		in = in[n:]
		var c int
		toks, c = m.Tokenize(toks, false, 1<<30, 1<<30)
		total += c
	}
	var c int
	toks, c = m.Tokenize(toks, true, 1<<30, 1<<30)
	total += c
	if m.Pending() {
		t.Fatal("matcher still pending after final Tokenize")
	}
	sum := 0
	for _, tk := range toks {
		sum += tk.Len()
	}
	if sum != total {
		t.Fatalf("covered %d but tokens span %d", total, sum)
	}
	return toks
}

func corpus() map[string][]byte {
	rng := rand.New(rand.NewSource(3))
	random := make([]byte, 50000)
	rng.Read(random)
	var sb strings.Builder
	words := strings.Fields("to be or not to be that is the question whether tis nobler in the mind to suffer")
	for sb.Len() < 200000 {
		sb.WriteString(words[rng.Intn(len(words))])
		sb.WriteByte(" \n"[rng.Intn(10)/9])
	}
	all := make([]byte, 256)
	for i := range all {
		all[i] = byte(i)
	}
	return map[string][]byte{
		"empty":  nil,
		"one":    {7},
		"two":    {7, 7},
		"all256": all,
		"run":    bytes.Repeat([]byte{'a'}, 70000),
		"run258": bytes.Repeat([]byte{'b'}, 258),
		"random": random,
		"text":   []byte(sb.String()),
		"abc":    bytes.Repeat([]byte("abcab"), 30000),
	}
}

func TestRoundTripAllLevels(t *testing.T) {
	for name, in := range corpus() {
		for level := 1; level <= 9; level++ {
			toks := tokenize(t, level, in, 1<<20)
			if got := expand(t, toks); !bytes.Equal(got, in) {
				t.Fatalf("%s level %d: round trip differs", name, level)
			}
		}
	}
}

func TestChunkingDoesNotChangeTokens(t *testing.T) {
	in := corpus()["text"]
	for _, level := range []int{1, 6, 9} {
		whole := tokenize(t, level, in, len(in))
		for _, chunk := range []int{1, 777, 4096, 65536} {
			part := tokenize(t, level, in, chunk)
			if len(part) != len(whole) {
				t.Fatalf("level %d chunk %d: %d tokens vs %d", level, chunk, len(part), len(whole))
			}
			for i := range part {
				if part[i] != whole[i] {
					t.Fatalf("level %d chunk %d: token %d differs", level, chunk, i)
				}
			}
		}
	}
}

func TestCompressionImprovesWithLevel(t *testing.T) {
	in := corpus()["text"]
	t1, t9 := len(tokenize(t, 1, in, len(in))), len(tokenize(t, 9, in, len(in)))
	if t9 >= t1 {
		t.Fatalf("level 9 made %d tokens, level 1 %d", t9, t1)
	}
	if t9 > len(in)/3 {
		t.Fatalf("too many tokens for repetitive text: %d for %d bytes", t9, len(in))
	}
}

func TestLongRunUsesMaxMatches(t *testing.T) {
	toks := tokenize(t, 6, bytes.Repeat([]byte{'a'}, 1+258*10), 1<<20)
	if len(toks) != 11 || toks[0].IsMatch() {
		t.Fatalf("got %d tokens: %v", len(toks), toks)
	}
	for _, tk := range toks[1:] {
		if tk.Length() != 258 || tk.Dist() != 1 {
			t.Fatalf("want <258,1>, got %v", tk)
		}
	}
}

func TestMatchExactly32768Back(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	block := make([]byte, WindowSize)
	rng.Read(block)
	in := append(append([]byte{}, block...), block[:1000]...)
	for _, level := range []int{1, 9} {
		toks := tokenize(t, level, in, 5000)
		found := false
		for _, tk := range toks {
			if tk.IsMatch() && tk.Dist() == WindowSize {
				found = true
			}
		}
		if !found {
			t.Fatalf("level %d: no match at distance 32768", level)
		}
		if !bytes.Equal(expand(t, toks), in) {
			t.Fatal("round trip differs")
		}
	}
	// One byte further back is out of the window.
	in = append(append(append([]byte{}, block...), 0), block[:1000]...)
	for _, tk := range tokenize(t, 9, in, 1<<20) {
		if tk.IsMatch() && tk.Dist() > WindowSize {
			t.Fatalf("distance %d beyond the window", tk.Dist())
		}
	}
}

func TestLimits(t *testing.T) {
	in := corpus()["text"]
	m, _ := NewMatcher(6)
	m.Fill(in[:100000])
	toks, c := m.Tokenize(nil, false, 10, 1<<30)
	if len(toks) != 10 {
		t.Fatalf("maxTokens ignored: %d", len(toks))
	}
	toks, c2 := m.Tokenize(toks, false, 1<<30, 100)
	if c2 < 100 || c2 > 100+MaxMatch {
		t.Fatalf("maxBytes ignored: %d", c2)
	}
	_ = c
	// Fill refuses data when full and nothing has been tokenized.
	m.Reset()
	big := make([]byte, 4*WindowSize)
	if n := m.Fill(big); n != bufSize {
		t.Fatalf("Fill took %d", n)
	}
	if n := m.Fill(big); n != 0 {
		t.Fatalf("Fill should refuse, took %d", n)
	}
	m.Tokenize(nil, false, 1<<30, 1<<30)
	if n := m.Fill(big); n != WindowSize {
		t.Fatalf("Fill after slide took %d", n)
	}
}

func TestNewMatcherLevels(t *testing.T) {
	for _, l := range []int{0, 10, -1} {
		if _, err := NewMatcher(l); err == nil {
			t.Fatalf("level %d accepted", l)
		}
	}
}

func TestTokenString(t *testing.T) {
	if s := Match(10, 300).String(); s != "<10,300>" {
		t.Fatal(s)
	}
	if s := Literal('x').String(); s != "'x'" {
		t.Fatal(s)
	}
	if Literal('x').Len() != 1 || Match(258, 32768).Len() != 258 || Match(258, 32768).Dist() != 32768 {
		t.Fatal("token accessors")
	}
}

func BenchmarkTokenize(b *testing.B) {
	in := corpus()["text"]
	for _, level := range []int{1, 6, 9} {
		b.Run(string(rune('0'+level)), func(b *testing.B) {
			b.SetBytes(int64(len(in)))
			for i := 0; i < b.N; i++ {
				tokenize(b, level, in, 1<<16)
			}
		})
	}
}
