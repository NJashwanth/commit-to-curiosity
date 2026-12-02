// Package lz77 turns bytes into DEFLATE tokens: literals and
// (length, distance) back-references into a 32 KiB window.
//
// Matches are found with hash chains, like zlib: the 3 bytes at each
// position are hashed, head[h] holds the most recent position with that
// hash, and prev[pos & mask] links each position to the previous one with
// the same hash. Levels 1 to 3 match greedily; levels 4 to 9 use lazy
// matching, which looks one byte ahead before committing to a match.
package lz77

import (
	"encoding/binary"
	"fmt"
	"math/bits"
)

// DEFLATE limits.
const (
	MinMatch   = 3
	MaxMatch   = 258
	WindowSize = 1 << 15 // also the largest distance
	windowMask = WindowSize - 1

	// minLookahead bytes must be buffered ahead of the current position
	// before it is safe to look for a match there (unless the input ended).
	minLookahead = MaxMatch + MinMatch + 1

	// tooFar: a 3-byte match further back than this costs more bits than
	// three literals, so it is dropped.
	tooFar = 4096

	hashBits = 15
	hashSize = 1 << hashBits

	// The buffer holds one window of history plus up to two windows of
	// lookahead; it slides by one window at a time.
	bufSize = 3 * WindowSize
)

// Token is a literal byte or a match.
//
//	literal: the byte value (bit 31 clear)
//	match:   bit 31 set | (length-3) << 15 | (distance-1)
type Token uint32

const matchFlag = 1 << 31

// Literal returns a literal token.
func Literal(b byte) Token { return Token(b) }

// Match returns a match token. length must be 3..258 and dist 1..32768.
func Match(length, dist int) Token {
	return matchFlag | Token(length-MinMatch)<<15 | Token(dist-1)
}

// IsMatch reports whether t is a match.
func (t Token) IsMatch() bool { return t&matchFlag != 0 }

// Lit returns the byte of a literal token.
func (t Token) Lit() byte { return byte(t) }

// Length returns the length of a match token.
func (t Token) Length() int { return int(t>>15&0xff) + MinMatch }

// Dist returns the distance of a match token.
func (t Token) Dist() int { return int(t&windowMask) + 1 }

// Len returns how many input bytes the token covers.
func (t Token) Len() int {
	if t.IsMatch() {
		return t.Length()
	}
	return 1
}

func (t Token) String() string {
	if t.IsMatch() {
		return fmt.Sprintf("<%d,%d>", t.Length(), t.Dist())
	}
	return fmt.Sprintf("%q", rune(t.Lit()))
}

// Config holds zlib's tuning knobs for one level.
type Config struct {
	Good  int  // halve the chain search when the previous match is this long
	Lazy  int  // lazy: skip lazy search above this; greedy: max length whose positions are all hashed
	Nice  int  // stop searching once a match this long is found
	Chain int  // maximum hash chain steps
	Fast  bool // greedy matching instead of lazy
}

// Levels are zlib's presets for levels 1 to 9 (index 0 is unused).
var Levels = [10]Config{
	{},
	{4, 4, 8, 4, true},
	{4, 5, 16, 8, true},
	{4, 6, 32, 32, true},
	{4, 4, 16, 16, false},
	{8, 16, 32, 32, false},
	{8, 16, 128, 128, false},
	{8, 32, 128, 256, false},
	{32, 128, 258, 1024, false},
	{32, 258, 258, 4096, false},
}

// Matcher tokenizes a stream. Feed input with Fill and pull tokens with
// Tokenize; memory use is fixed (about 300 KB) whatever the input size.
type Matcher struct {
	cfg  Config
	buf  []byte
	head []int32 // hash -> most recent position, -1 if none
	prev []int32 // pos & windowMask -> previous position with the same hash
	pos  int     // next position to tokenize
	end  int     // buf[:end] holds valid data

	// Lazy matching state carried between Tokenize calls.
	matchAvailable bool
	prevLen        int
	prevStart      int
}

// NewMatcher returns a matcher for level 1 to 9.
func NewMatcher(level int) (*Matcher, error) {
	if level < 1 || level > 9 {
		return nil, fmt.Errorf("lz77: level %d out of range 1..9", level)
	}
	m := &Matcher{
		cfg:  Levels[level],
		buf:  make([]byte, bufSize),
		head: make([]int32, hashSize),
		prev: make([]int32, WindowSize),
	}
	m.Reset()
	return m, nil
}

// Reset clears all state so the matcher can start a new stream.
func (m *Matcher) Reset() {
	for i := range m.head {
		m.head[i] = -1
	}
	for i := range m.prev {
		m.prev[i] = -1
	}
	m.pos, m.end = 0, 0
	m.matchAvailable, m.prevLen, m.prevStart = false, MinMatch-1, 0
}

// Fill copies as much of p into the buffer as fits and returns how many
// bytes it took. It slides the window when the buffer is full and enough
// input has been tokenized.
func (m *Matcher) Fill(p []byte) int {
	if m.end == len(m.buf) && m.pos >= 2*WindowSize {
		m.slide()
	}
	n := copy(m.buf[m.end:], p)
	m.end += n
	return n
}

// slide drops the oldest window of data and rebases all positions.
func (m *Matcher) slide() {
	copy(m.buf, m.buf[WindowSize:m.end])
	m.end -= WindowSize
	m.pos -= WindowSize
	m.prevStart -= WindowSize
	rebase := func(t []int32) {
		for i, v := range t {
			if v >= WindowSize {
				t[i] = v - WindowSize
			} else {
				t[i] = -1
			}
		}
	}
	rebase(m.head)
	rebase(m.prev)
}

func hash3(b []byte) uint32 {
	v := uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16
	return (v * 0x9E3779B1) >> (32 - hashBits)
}

// insert adds position p to its hash chain and returns the previous head.
func (m *Matcher) insert(p int) int {
	h := hash3(m.buf[p:])
	old := m.head[h]
	m.prev[p&windowMask] = old
	m.head[h] = int32(p)
	return int(old)
}

// matchLen returns the length of the common prefix of buf[a:] and buf[b:],
// up to max.
func (m *Matcher) matchLen(a, b, max int) int {
	n := 0
	for n+8 <= max {
		x := binary.LittleEndian.Uint64(m.buf[a+n:]) ^ binary.LittleEndian.Uint64(m.buf[b+n:])
		if x != 0 {
			return n + bits.TrailingZeros64(x)/8
		}
		n += 8
	}
	for n < max && m.buf[a+n] == m.buf[b+n] {
		n++
	}
	return n
}

// longestMatch walks the hash chain starting at cur and returns the best
// match length and its start. It only reports matches longer than prevLen.
func (m *Matcher) longestMatch(cur, prevLen int) (int, int) {
	chain := m.cfg.Chain
	if prevLen >= m.cfg.Good {
		chain >>= 2
	}
	maxLen := min(MaxMatch, m.end-m.pos)
	nice := min(m.cfg.Nice, maxLen)
	limit := m.pos - WindowSize
	best, bestStart := prevLen, 0
	if best >= maxLen {
		return best, 0
	}
	for cur >= 0 && cur >= limit && chain > 0 {
		// Cheap checks first, like zlib: the two bytes that would end a
		// longer match, then the first two bytes.
		if binary.LittleEndian.Uint16(m.buf[cur+best-1:]) == binary.LittleEndian.Uint16(m.buf[m.pos+best-1:]) &&
			binary.LittleEndian.Uint16(m.buf[cur:]) == binary.LittleEndian.Uint16(m.buf[m.pos:]) {
			if l := m.matchLen(cur, m.pos, maxLen); l > best {
				best, bestStart = l, cur
				if l >= nice {
					break
				}
			}
		}
		next := int(m.prev[cur&windowMask])
		if next >= cur {
			break // stale link from a slot reused by a newer position
		}
		cur = next
		chain--
	}
	return best, bestStart
}

// Tokenize appends tokens to dst until fewer than minLookahead bytes are
// buffered (or the buffer is used up if final is true), or until dst holds
// maxTokens tokens or the tokens cover maxBytes input bytes. It returns the
// extended slice and the number of input bytes the new tokens cover.
func (m *Matcher) Tokenize(dst []Token, final bool, maxTokens, maxBytes int) ([]Token, int) {
	if m.cfg.Fast {
		return m.greedy(dst, final, maxTokens, maxBytes)
	}
	return m.lazy(dst, final, maxTokens, maxBytes)
}

func (m *Matcher) lookahead(final bool) bool {
	if final {
		return m.pos < m.end
	}
	return m.end-m.pos >= minLookahead
}

func (m *Matcher) greedy(dst []Token, final bool, maxTokens, maxBytes int) ([]Token, int) {
	covered := 0
	for len(dst) < maxTokens && covered < maxBytes && m.lookahead(final) {
		length, start := 0, 0
		if m.end-m.pos >= MinMatch {
			if head := m.insert(m.pos); head >= 0 && m.pos-head <= WindowSize {
				length, start = m.longestMatch(head, MinMatch-1)
			}
		}
		if length >= MinMatch && (length > MinMatch || m.pos-start <= tooFar) {
			dst = append(dst, Match(length, m.pos-start))
			covered += length
			end := m.pos + length
			if length <= m.cfg.Lazy {
				// Hash every position inside short matches.
				for p := m.pos + 1; p < end && p+MinMatch <= m.end; p++ {
					m.insert(p)
				}
			}
			m.pos = end
			continue
		}
		dst = append(dst, Literal(m.buf[m.pos]))
		covered++
		m.pos++
	}
	return dst, covered
}

func (m *Matcher) lazy(dst []Token, final bool, maxTokens, maxBytes int) ([]Token, int) {
	covered := 0
	for len(dst) < maxTokens && covered < maxBytes && m.lookahead(final) {
		length, start := MinMatch-1, 0
		if m.end-m.pos >= MinMatch {
			head := m.insert(m.pos)
			if head >= 0 && m.prevLen < m.cfg.Lazy && m.pos-head <= WindowSize {
				length, start = m.longestMatch(head, m.prevLen)
				if length < MinMatch || (length == MinMatch && m.pos-start > tooFar) {
					length = MinMatch - 1
				}
				if length <= m.prevLen {
					length = MinMatch - 1
				}
			}
		}
		if m.prevLen >= MinMatch && length <= m.prevLen {
			// The match found at the previous position is at least as
			// good as this one: emit it.
			mstart := m.pos - 1
			dst = append(dst, Match(m.prevLen, mstart-m.prevStart))
			covered += m.prevLen
			end := mstart + m.prevLen
			for p := m.pos + 1; p < end && p+MinMatch <= m.end; p++ {
				m.insert(p)
			}
			m.pos = end
			m.matchAvailable = false
			m.prevLen = MinMatch - 1
			continue
		}
		if m.matchAvailable {
			// This position's match beats the previous one, so the
			// previous byte goes out as a literal.
			dst = append(dst, Literal(m.buf[m.pos-1]))
			covered++
		}
		m.matchAvailable = true
		m.prevLen, m.prevStart = length, start
		m.pos++
	}
	if final && m.pos >= m.end && m.matchAvailable && len(dst) < maxTokens {
		dst = append(dst, Literal(m.buf[m.pos-1]))
		covered++
		m.matchAvailable = false
		m.prevLen = MinMatch - 1
	}
	return dst, covered
}

// Pending reports whether the matcher still holds input that has not been
// turned into tokens.
func (m *Matcher) Pending() bool { return m.pos < m.end || m.matchAvailable }
