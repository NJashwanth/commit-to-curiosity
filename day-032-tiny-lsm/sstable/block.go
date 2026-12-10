package sstable

import (
	"encoding/binary"
	"errors"
	"sort"

	"tinylsm/base"
)

// ErrCorrupt reports a table that fails a checksum or does not parse.
var ErrCorrupt = errors.New("sstable: corrupt table")

// blockWriter builds one block. Keys are prefix compressed against the
// previous key; every restartInterval entries the full key is stored and
// its offset recorded, so a reader can binary search the restarts.
//
//	entry:   shared uvarint | unshared uvarint | valueLen uvarint | key suffix | value
//	trailer: restart offsets (uint32 each) | restart count (uint32)
type blockWriter struct {
	interval int
	buf      []byte
	restarts []uint32
	counter  int
	lastKey  []byte
	entries  int
}

func (b *blockWriter) add(key, value []byte) {
	shared := 0
	if b.counter < b.interval {
		n := min(len(key), len(b.lastKey))
		for shared < n && key[shared] == b.lastKey[shared] {
			shared++
		}
	} else {
		b.counter = 0
	}
	if b.counter == 0 {
		b.restarts = append(b.restarts, uint32(len(b.buf)))
	}
	b.buf = binary.AppendUvarint(b.buf, uint64(shared))
	b.buf = binary.AppendUvarint(b.buf, uint64(len(key)-shared))
	b.buf = binary.AppendUvarint(b.buf, uint64(len(value)))
	b.buf = append(b.buf, key[shared:]...)
	b.buf = append(b.buf, value...)
	b.lastKey = append(b.lastKey[:0], key...)
	b.counter++
	b.entries++
}

func (b *blockWriter) estimatedSize() int { return len(b.buf) + 4*len(b.restarts) + 4 }

func (b *blockWriter) finish() []byte {
	if len(b.restarts) == 0 {
		b.restarts = append(b.restarts, 0)
	}
	for _, r := range b.restarts {
		b.buf = binary.LittleEndian.AppendUint32(b.buf, r)
	}
	return binary.LittleEndian.AppendUint32(b.buf, uint32(len(b.restarts)))
}

func (b *blockWriter) reset() {
	b.buf = b.buf[:0]
	b.restarts = b.restarts[:0]
	b.counter = 0
	b.lastKey = b.lastKey[:0]
	b.entries = 0
}

// block is a parsed, read-only block.
type block struct {
	data     []byte // entries only
	restarts []byte // restart array, 4 bytes each
}

func parseBlock(b []byte) (block, error) {
	if len(b) < 4 {
		return block{}, ErrCorrupt
	}
	n := int(binary.LittleEndian.Uint32(b[len(b)-4:]))
	if n == 0 || n > (len(b)-4)/4 {
		return block{}, ErrCorrupt
	}
	end := len(b) - 4 - 4*n
	return block{data: b[:end], restarts: b[end : len(b)-4]}, nil
}

func (b block) numRestarts() int  { return len(b.restarts) / 4 }
func (b block) restart(i int) int { return int(binary.LittleEndian.Uint32(b.restarts[4*i:])) }
func (b block) iter() *blockIter  { return &blockIter{b: b, off: len(b.data)} }

// blockIter walks a block forward.
type blockIter struct {
	b    block
	off  int // offset of the current entry; len(data) means invalid
	next int // offset of the entry after it
	key  []byte
	val  []byte
	err  error
}

// decodeAt reads the entry at off, using the current key as the prefix.
func (it *blockIter) decodeAt(off int) bool {
	d := it.b.data
	if off >= len(d) {
		it.off = len(d)
		return false
	}
	shared, n1 := binary.Uvarint(d[off:])
	unshared, n2 := binary.Uvarint(d[off+max(n1, 0):])
	vlen, n3 := binary.Uvarint(d[off+max(n1, 0)+max(n2, 0):])
	p := off + n1 + n2 + n3
	if n1 <= 0 || n2 <= 0 || n3 <= 0 || int(shared) > len(it.key) ||
		unshared > uint64(len(d)) || vlen > uint64(len(d)) || p+int(unshared)+int(vlen) > len(d) {
		it.err = ErrCorrupt
		it.off = len(d)
		return false
	}
	it.key = append(it.key[:shared], d[p:p+int(unshared)]...)
	p += int(unshared)
	it.val = d[p : p+int(vlen)]
	it.off = off
	it.next = p + int(vlen)
	return true
}

func (it *blockIter) First() {
	it.key = it.key[:0]
	it.decodeAt(0)
}

// SeekGE positions at the first key >= target: binary search over the
// restart points, then a linear scan.
func (it *blockIter) SeekGE(target []byte) {
	n := it.b.numRestarts()
	// Find the last restart whose key is < target.
	i := sort.Search(n, func(i int) bool {
		it.key = it.key[:0]
		if !it.decodeAt(it.b.restart(i)) {
			return true
		}
		return base.Compare(it.key, target) >= 0
	})
	if it.err != nil {
		return
	}
	start := 0
	if i > 0 {
		start = it.b.restart(i - 1)
	}
	it.key = it.key[:0]
	for ok := it.decodeAt(start); ok; ok = it.decodeAt(it.next) {
		if base.Compare(it.key, target) >= 0 {
			return
		}
	}
}

func (it *blockIter) Next()         { it.decodeAt(it.next) }
func (it *blockIter) Valid() bool   { return it.off < len(it.b.data) }
func (it *blockIter) Key() []byte   { return it.key }
func (it *blockIter) Value() []byte { return it.val }
