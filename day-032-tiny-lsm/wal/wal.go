// Package wal is the record log used for the write-ahead log and the
// manifest. It uses LevelDB's layout: the file is a sequence of 32 KiB
// blocks, and each record is stored as one or more fragments, each with
// a 7-byte header:
//
//	crc32c (4 bytes, over type and payload) | length (2) | type (1)
//
// A fragment never crosses a block boundary. When fewer than 7 bytes
// remain in a block the writer fills them with zeros. Types say whether
// the fragment is a whole record or its first, a middle or last piece.
//
// Because fragments are checksummed and never straddle blocks, a reader
// can tell a clean end of file from a torn write (a crash in the middle
// of a record) and from corruption.
package wal

import (
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"

	"tinylsm/vfs"
)

// BlockSize is the size of a log block.
const BlockSize = 32 * 1024

// HeaderSize is the size of a fragment header.
const HeaderSize = 7

const (
	typeZero   = 0 // padding, or a page that came back as zeros
	typeFull   = 1
	typeFirst  = 2
	typeMiddle = 3
	typeLast   = 4
)

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// ErrCorrupt reports a bad checksum, a bad header or fragments that do
// not fit together.
var ErrCorrupt = errors.New("wal: corrupt record")

// ErrTorn reports a record cut short by the end of the file, which is
// what a crash during a write leaves behind.
var ErrTorn = errors.New("wal: torn record at end of log")

// Writer appends records to a file.
type Writer struct {
	f        vfs.Writable
	blockOff int   // bytes used in the current block
	size     int64 // bytes written
	buf      []byte
}

// NewWriter starts a log at the beginning of f.
func NewWriter(f vfs.Writable) *Writer { return &Writer{f: f} }

// Add appends one record. It is not durable until Sync.
func (w *Writer) Add(rec []byte) error {
	w.buf = w.buf[:0]
	first := true
	for {
		left := BlockSize - w.blockOff
		if left < HeaderSize {
			w.buf = append(w.buf, make([]byte, left)...)
			w.blockOff = 0
			left = BlockSize
		}
		n := min(len(rec), left-HeaderSize)
		last := n == len(rec)
		var typ byte
		switch {
		case first && last:
			typ = typeFull
		case first:
			typ = typeFirst
		case last:
			typ = typeLast
		default:
			typ = typeMiddle
		}
		var h [HeaderSize]byte
		crc := crc32.Update(crc32.Checksum([]byte{typ}, castagnoli), castagnoli, rec[:n])
		binary.LittleEndian.PutUint32(h[0:4], crc)
		binary.LittleEndian.PutUint16(h[4:6], uint16(n))
		h[6] = typ
		w.buf = append(w.buf, h[:]...)
		w.buf = append(w.buf, rec[:n]...)
		w.blockOff += HeaderSize + n
		rec = rec[n:]
		first = false
		if last {
			break
		}
	}
	_, err := w.f.Write(w.buf)
	w.size += int64(len(w.buf))
	return err
}

// Sync makes every added record durable.
func (w *Writer) Sync() error { return w.f.Sync() }

// Close closes the file without syncing.
func (w *Writer) Close() error { return w.f.Close() }

// Size is the number of bytes written so far.
func (w *Writer) Size() int64 { return w.size }

// Reader reads records back.
type Reader struct {
	f     vfs.Readable
	size  int64
	block []byte
	off   int64 // file offset of the start of block
	pos   int   // position inside block
	rec   []byte
	// Offset is the file offset just past the last good record.
	Offset int64
}

// NewReader reads the log in f from the start.
func NewReader(f vfs.Readable) *Reader {
	return &Reader{f: f, size: f.Size(), off: -BlockSize, pos: BlockSize}
}

// loadBlock reads the next block. It returns io.EOF at the end.
func (r *Reader) loadBlock() error {
	r.off += BlockSize
	if r.off >= r.size {
		return io.EOF
	}
	n := min(int64(BlockSize), r.size-r.off)
	if cap(r.block) < BlockSize {
		r.block = make([]byte, BlockSize)
	}
	r.block = r.block[:n]
	if _, err := r.f.ReadAt(r.block, r.off); err != nil && err != io.EOF {
		return err
	}
	r.pos = 0
	return nil
}

// Next returns the next record. It returns io.EOF after the last good
// record, ErrTorn if the log ends in the middle of a record, and
// ErrCorrupt (or a wrapped read error) for anything else. The returned
// slice is valid until the next call.
func (r *Reader) Next() ([]byte, error) {
	r.rec = r.rec[:0]
	inRecord := false
	for {
		if len(r.block)-r.pos < HeaderSize {
			// Short tail of a block: only zeros are expected here.
			full := len(r.block) == BlockSize
			if err := r.loadBlock(); err != nil {
				if err == io.EOF && (inRecord || (!full && r.pos < len(r.block))) {
					return nil, ErrTorn
				}
				return nil, err
			}
			continue
		}
		h := r.block[r.pos : r.pos+HeaderSize]
		crc := binary.LittleEndian.Uint32(h[0:4])
		n := int(binary.LittleEndian.Uint16(h[4:6]))
		typ := h[6]
		if typ == typeZero && n == 0 && crc == 0 {
			// Zeros: block padding (only legal in the last 6 bytes, which
			// we skip above) or a page that never made it to disk.
			if r.zerosFrom(r.off + int64(r.pos)) {
				return nil, ErrTorn
			}
			return nil, ErrCorrupt
		}
		start := r.pos + HeaderSize
		if start+n > len(r.block) {
			if r.off+int64(len(r.block)) >= r.size {
				return nil, ErrTorn // the file ends inside this fragment
			}
			return nil, ErrCorrupt
		}
		payload := r.block[start : start+n]
		want := crc32.Update(crc32.Checksum([]byte{typ}, castagnoli), castagnoli, payload)
		if crc != want {
			if r.zerosFrom(r.off + int64(start+n)) {
				return nil, ErrTorn // the last write only partly reached the disk
			}
			return nil, ErrCorrupt
		}
		r.pos = start + n
		switch typ {
		case typeFull:
			if inRecord {
				return nil, ErrCorrupt
			}
			r.Offset = r.off + int64(r.pos)
			return payload, nil
		case typeFirst:
			if inRecord {
				return nil, ErrCorrupt
			}
			inRecord = true
			r.rec = append(r.rec, payload...)
		case typeMiddle, typeLast:
			if !inRecord {
				return nil, ErrCorrupt
			}
			r.rec = append(r.rec, payload...)
			if typ == typeLast {
				r.Offset = r.off + int64(r.pos)
				return r.rec, nil
			}
		default:
			return nil, ErrCorrupt
		}
	}
}

// zerosFrom reports whether everything from off to the end of the file
// is zero, which is how an unsynced tail can read back.
func (r *Reader) zerosFrom(off int64) bool {
	buf := make([]byte, 4096)
	for ; off < r.size; off += int64(len(buf)) {
		n, _ := r.f.ReadAt(buf[:min(int64(len(buf)), r.size-off)], off)
		for _, b := range buf[:n] {
			if b != 0 {
				return false
			}
		}
	}
	return true
}

func crcOf(typ byte, payload []byte) uint32 {
	return crc32.Update(crc32.Checksum([]byte{typ}, castagnoli), castagnoli, payload)
}
