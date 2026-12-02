// Package gzipfmt reads and writes the gzip container (RFC 1952): a header
// with optional name, comment, extra field and header CRC, a DEFLATE
// stream, and a trailer with the CRC-32 and size (mod 2^32) of the data.
// A file may hold several members back to back; reading concatenates them.
package gzipfmt

import (
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/bitio"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/crc"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/deflate"
	"github.com/NJashwanth/commit-to-curiosity/day-024-tiny-gzip/inflate"
)

// Header flag bits.
const (
	FlagText    = 1 << 0
	FlagHCRC    = 1 << 1
	FlagExtra   = 1 << 2
	FlagName    = 1 << 3
	FlagComment = 1 << 4
	flagReserve = 0xe0
)

// OSUnix is the OS byte gzip writes on Unix systems; OSUnknown is 255.
const (
	OSUnix    = 3
	OSUnknown = 255
)

// Errors for malformed gzip data.
var (
	ErrHeader   = errors.New("gzip: invalid header")
	ErrChecksum = errors.New("gzip: CRC-32 mismatch")
	ErrSize     = errors.New("gzip: size (ISIZE) mismatch")
	ErrTrailing = errors.New("gzip: trailing garbage after last member")
	ErrClosed   = errors.New("gzip: write to closed writer")
)

// Header holds the optional gzip header fields.
type Header struct {
	Name    string    // FNAME, Latin-1 in the file
	Comment string    // FCOMMENT
	Extra   []byte    // FEXTRA
	ModTime time.Time // MTIME, zero means "not available"
	OS      byte
	Text    bool // FTEXT: the data is probably text
	HCRC    bool // write a header CRC (FHCRC)
}

// Writer writes one gzip member.
type Writer struct {
	Header
	w      io.Writer
	level  int
	dw     *deflate.Writer
	digest crc.Digest
	closed bool
}

// NewWriter returns a gzip Writer. Set Header fields before the first Write.
func NewWriter(w io.Writer, level int) (*Writer, error) {
	if level < 1 || level > 9 {
		return nil, fmt.Errorf("gzip: level %d out of range 1..9", level)
	}
	return &Writer{Header: Header{OS: OSUnix}, w: w, level: level}, nil
}

func latin1(s string) ([]byte, error) {
	b := make([]byte, 0, len(s)+1)
	for _, r := range s {
		if r == 0 || r > 0xff {
			return nil, fmt.Errorf("gzip: %q cannot be stored as Latin-1", s)
		}
		b = append(b, byte(r))
	}
	return append(b, 0), nil
}

func (z *Writer) start() error {
	if z.dw != nil {
		return nil
	}
	h := []byte{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, z.OS}
	if z.Text {
		h[3] |= FlagText
	}
	if !z.ModTime.IsZero() && z.ModTime.Unix() > 0 {
		t := uint32(z.ModTime.Unix())
		h[4], h[5], h[6], h[7] = byte(t), byte(t>>8), byte(t>>16), byte(t>>24)
	}
	switch z.level {
	case 9:
		h[8] = 2
	case 1:
		h[8] = 4
	}
	if z.Extra != nil {
		if len(z.Extra) > 0xffff {
			return errors.New("gzip: extra field longer than 65535 bytes")
		}
		h[3] |= FlagExtra
		h = append(h, byte(len(z.Extra)), byte(len(z.Extra)>>8))
		h = append(h, z.Extra...)
	}
	if z.Name != "" {
		b, err := latin1(z.Name)
		if err != nil {
			return err
		}
		h[3] |= FlagName
		h = append(h, b...)
	}
	if z.Comment != "" {
		b, err := latin1(z.Comment)
		if err != nil {
			return err
		}
		h[3] |= FlagComment
		h = append(h, b...)
	}
	if z.HCRC {
		h[3] |= FlagHCRC
		c := crc.Checksum(h)
		h = append(h, byte(c), byte(c>>8))
	}
	if _, err := z.w.Write(h); err != nil {
		return err
	}
	z.dw, _ = deflate.NewWriter(z.w, z.level)
	return nil
}

// Write compresses p.
func (z *Writer) Write(p []byte) (int, error) {
	if z.closed {
		return 0, ErrClosed
	}
	if err := z.start(); err != nil {
		return 0, err
	}
	z.digest.Write(p)
	return z.dw.Write(p)
}

// Close finishes the DEFLATE stream and writes the trailer. It does not
// close the underlying writer.
func (z *Writer) Close() error {
	if z.closed {
		return nil
	}
	z.closed = true
	if err := z.start(); err != nil {
		return err
	}
	if err := z.dw.Close(); err != nil {
		return err
	}
	c, n := z.digest.Sum, uint32(z.digest.Size)
	_, err := z.w.Write([]byte{byte(c), byte(c >> 8), byte(c >> 16), byte(c >> 24),
		byte(n), byte(n >> 8), byte(n >> 16), byte(n >> 24)})
	return err
}

// Blocks returns the per-block statistics of the DEFLATE stream.
func (z *Writer) Blocks() []deflate.BlockStat {
	if z.dw == nil {
		return nil
	}
	return z.dw.Blocks
}

// Member describes one decoded gzip member.
type Member struct {
	Header
	Flags     byte
	Method    byte
	XFL       byte
	CRC32     uint32 // from the trailer
	ISize     uint32 // from the trailer
	Size      int64  // bytes actually decoded
	StartByte int64  // offset of the member in the input
	DataBits  int64  // size of the DEFLATE stream in bits
}

// Decompress decodes every member of a gzip file from r and writes the
// concatenated data to w. onBlock, if not nil, is called for every DEFLATE
// block with the member index.
func Decompress(r io.Reader, w io.Writer, onBlock func(member int, b inflate.BlockInfo)) ([]Member, error) {
	br := bitio.NewReader(r)
	var members []Member
	for i := 0; ; i++ {
		first, err := br.ReadByte()
		if err == io.EOF {
			if i == 0 {
				return nil, fmt.Errorf("%w: empty input", ErrHeader)
			}
			return members, nil
		}
		if err != nil {
			return members, err
		}
		if i > 0 && first != 0x1f {
			return members, ErrTrailing
		}
		m := Member{StartByte: br.BitsRead()/8 - 1}
		if err := readHeader(br, first, &m); err != nil {
			return members, err
		}
		var digest crc.Digest
		var cb func(inflate.BlockInfo)
		if onBlock != nil {
			idx := i
			cb = func(b inflate.BlockInfo) { onBlock(idx, b) }
		}
		dataStart := br.BitsRead()
		n, err := inflate.Inflate(br, io.MultiWriter(w, &digest), cb)
		m.Size = n
		m.DataBits = br.BitsRead() - dataStart
		if err != nil {
			return members, err
		}
		br.AlignToByte()
		var tr [8]byte
		if _, err := io.ReadFull(br, tr[:]); err != nil {
			return members, fmt.Errorf("gzip: truncated trailer: %w", io.ErrUnexpectedEOF)
		}
		m.CRC32 = le32(tr[:4])
		m.ISize = le32(tr[4:])
		members = append(members, m)
		if m.CRC32 != digest.Sum {
			return members, fmt.Errorf("%w in member %d: stored %08x, computed %08x", ErrChecksum, i+1, m.CRC32, digest.Sum)
		}
		if m.ISize != uint32(digest.Size) {
			return members, fmt.Errorf("%w in member %d: stored %d, decoded %d", ErrSize, i+1, m.ISize, digest.Size)
		}
	}
}

func le32(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}

// headerReader reads header bytes and keeps them for the FHCRC check.
type headerReader struct {
	br  *bitio.Reader
	got []byte
	err error
}

func (h *headerReader) byte() byte {
	if h.err != nil {
		return 0
	}
	b, err := h.br.ReadByte()
	if err != nil {
		h.err = fmt.Errorf("%w: truncated header", ErrHeader)
		return 0
	}
	h.got = append(h.got, b)
	return b
}

func (h *headerReader) cstring() string {
	var s []rune
	for {
		b := h.byte()
		if b == 0 || h.err != nil {
			return string(s)
		}
		s = append(s, rune(b)) // Latin-1 maps straight to Unicode
	}
}

func readHeader(br *bitio.Reader, first byte, m *Member) error {
	h := &headerReader{br: br, got: []byte{first}}
	fixed := []byte{first}
	for i := 1; i < 10; i++ {
		fixed = append(fixed, h.byte())
	}
	if h.err != nil {
		return h.err
	}
	if fixed[0] != 0x1f || fixed[1] != 0x8b {
		return fmt.Errorf("%w: not a gzip file (magic % x)", ErrHeader, fixed[:2])
	}
	if fixed[2] != 8 {
		return fmt.Errorf("%w: unknown compression method %d", ErrHeader, fixed[2])
	}
	m.Method, m.Flags, m.XFL, m.OS = fixed[2], fixed[3], fixed[8], fixed[9]
	if m.Flags&flagReserve != 0 {
		return fmt.Errorf("%w: reserved flag bits set (%02x)", ErrHeader, m.Flags)
	}
	m.Text = m.Flags&FlagText != 0
	if t := le32(fixed[4:8]); t != 0 {
		m.ModTime = time.Unix(int64(t), 0)
	}
	if m.Flags&FlagExtra != 0 {
		n := int(h.byte()) | int(h.byte())<<8
		m.Extra = make([]byte, 0, n)
		for i := 0; i < n && h.err == nil; i++ {
			m.Extra = append(m.Extra, h.byte())
		}
	}
	if m.Flags&FlagName != 0 {
		m.Name = h.cstring()
	}
	if m.Flags&FlagComment != 0 {
		m.Comment = h.cstring()
	}
	if m.Flags&FlagHCRC != 0 {
		m.HCRC = true
		want := uint16(crc.Checksum(h.got))
		got := uint16(h.byte()) | uint16(h.byte())<<8
		if h.err == nil && got != want {
			return fmt.Errorf("%w: header CRC %04x, computed %04x", ErrHeader, got, want)
		}
	}
	return h.err
}

// NewReader returns an io.ReadCloser that decompresses the gzip data in r.
// Decoding runs in a goroutine; Close stops it.
func NewReader(r io.Reader) io.ReadCloser {
	pr, pw := io.Pipe()
	go func() {
		_, err := Decompress(r, pw, nil)
		pw.CloseWithError(err)
	}()
	return pr
}
