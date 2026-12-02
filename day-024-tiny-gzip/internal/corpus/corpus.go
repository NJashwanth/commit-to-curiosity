// Package corpus generates deterministic test inputs with different shapes:
// prose, log lines, JSON, CSV, DNA, random bytes and zeros. The files in
// testdata/ were written with `go run ./internal/corpus/gen testdata`.
package corpus

import (
	"fmt"
	"io"
	"math/rand"
	"strings"
)

// File is a named sample.
type File struct {
	Name string
	Data []byte
}

var words = strings.Fields(`the of and to a in that is was he for it with as his on be at by
I this had not are but from or have an they which one you were her all she there would
their we him been has when who will more no if out so said what up its about into than
them can only other new some could time these two may then do first any my now such like
our over man me even most made after also did many before must through back years where
much your way well down should because each just those people how too little state good
very make world still own see men work long get here between both life being under never
day same another know while last might us great old year off come since against go came
right used take three himself few house use during without again place around however home
small found thought went say part once general high upon school every keep never light
window river garden letter morning evening question answer silence harbour lantern orchard
compress decoder window huffman stream block symbol length distance literal`)

// Prose returns n bytes of English-like text: sentences of words drawn with
// a Zipf-like bias, wrapped into lines and paragraphs.
func Prose(n int, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	var sb strings.Builder
	line := 0
	for sb.Len() < n {
		sentence := 4 + rng.Intn(14)
		for i := 0; i < sentence; i++ {
			// Squaring a uniform draw favours the common words at the
			// front of the list.
			f := rng.Float64()
			w := words[int(f*f*float64(len(words)))]
			if i == 0 {
				w = strings.ToUpper(w[:1]) + w[1:]
			}
			if line+len(w) > 72 {
				sb.WriteByte('\n')
				line = 0
			} else if i > 0 || line > 0 {
				sb.WriteByte(' ')
				line++
			}
			sb.WriteString(w)
			line += len(w)
			if i < sentence-1 && rng.Intn(9) == 0 {
				sb.WriteByte(',')
				line++
			}
		}
		sb.WriteString(".")
		line++
		if rng.Intn(6) == 0 {
			sb.WriteString("\n\n")
			line = 0
		}
	}
	return []byte(sb.String()[:n])
}

// Log returns n bytes of web-server-style log lines.
func Log(n int, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	paths := []string{"/", "/index.html", "/api/v1/users", "/api/v1/orders", "/static/app.js",
		"/static/style.css", "/login", "/logout", "/api/v1/search", "/healthz"}
	agents := []string{"Mozilla/5.0 (X11; Linux x86_64)", "curl/8.4.0", "Go-http-client/1.1",
		"Mozilla/5.0 (Macintosh; Intel Mac OS X 14_1)"}
	methods := []string{"GET", "GET", "GET", "POST", "PUT", "DELETE"}
	codes := []int{200, 200, 200, 200, 304, 404, 500, 201}
	var sb strings.Builder
	t := 1764633600 // 2025-12-02T00:00:00Z
	for sb.Len() < n {
		t += rng.Intn(3)
		fmt.Fprintf(&sb, "10.%d.%d.%d - - [%d] \"%s %s?id=%d HTTP/1.1\" %d %d \"%s\" %dms\n",
			rng.Intn(4), rng.Intn(256), rng.Intn(256), t,
			methods[rng.Intn(len(methods))], paths[rng.Intn(len(paths))], rng.Intn(100000),
			codes[rng.Intn(len(codes))], rng.Intn(50000), agents[rng.Intn(len(agents))], rng.Intn(900))
	}
	return []byte(sb.String()[:n])
}

// JSON returns n bytes of a JSON array of records.
func JSON(n int, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	names := []string{"Ada", "Grace", "Linus", "Barbara", "Ken", "Margaret", "Dennis", "Radia"}
	cities := []string{"Lisbon", "Osaka", "Nairobi", "Quito", "Oslo", "Perth"}
	var sb strings.Builder
	sb.WriteString("[\n")
	for i := 0; sb.Len() < n; i++ {
		fmt.Fprintf(&sb, `  {"id": %d, "name": "%s", "city": "%s", "score": %.3f, "active": %t, "tags": ["%s", "%s"]},`+"\n",
			i, names[rng.Intn(len(names))], cities[rng.Intn(len(cities))], rng.Float64()*100,
			rng.Intn(2) == 0, words[rng.Intn(len(words))], words[rng.Intn(len(words))])
	}
	return []byte(sb.String()[:n])
}

// CSV returns n bytes of numeric CSV rows.
func CSV(n int, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	var sb strings.Builder
	sb.WriteString("timestamp,sensor,temperature,humidity,pressure\n")
	for i := 0; sb.Len() < n; i++ {
		fmt.Fprintf(&sb, "%d,s%02d,%.2f,%.1f,%d\n", 1700000000+i*60, rng.Intn(16),
			18+rng.NormFloat64()*3, 40+rng.Float64()*30, 1000+rng.Intn(40))
	}
	return []byte(sb.String()[:n])
}

// DNA returns n random bases (A, C, G, T): about 2 bits of entropy a byte.
func DNA(n int, seed int64) []byte {
	rng := rand.New(rand.NewSource(seed))
	b := make([]byte, n)
	for i := range b {
		if i%61 == 60 {
			b[i] = '\n'
			continue
		}
		b[i] = "ACGT"[rng.Intn(4)]
	}
	return b
}

// Random returns n uniformly random bytes (incompressible).
func Random(n int, seed int64) []byte {
	b := make([]byte, n)
	rand.New(rand.NewSource(seed)).Read(b)
	return b
}

// Zeros returns n zero bytes.
func Zeros(n int) []byte { return make([]byte, n) }

// Standard returns the testdata corpus.
func Standard() []File {
	return []File{
		{"prose.txt", Prose(400_000, 1)},
		{"access-log.txt", Log(300_000, 2)},
		{"records.json", JSON(250_000, 3)},
		{"sensors.csv", CSV(200_000, 4)},
		{"dna.txt", DNA(150_000, 5)},
		{"random.bin", Random(65_536, 6)},
		{"zeros.bin", Zeros(100_000)},
	}
}

// Reader streams n bytes of repeating mixed content without holding it all
// in memory, for large-input tests.
type Reader struct {
	left  int64
	chunk []byte
	off   int
}

// NewReader returns a Reader that yields n bytes.
func NewReader(n int64) *Reader {
	chunk := append(Prose(1<<20, 11), Log(1<<20, 12)...)
	chunk = append(chunk, Random(1<<18, 13)...)
	return &Reader{left: n, chunk: chunk}
}

func (r *Reader) Read(p []byte) (int, error) {
	if r.left == 0 {
		return 0, io.EOF
	}
	if int64(len(p)) > r.left {
		p = p[:r.left]
	}
	n := 0
	for n < len(p) {
		k := copy(p[n:], r.chunk[r.off:])
		n += k
		r.off = (r.off + k) % len(r.chunk)
	}
	r.left -= int64(n)
	return n, nil
}
