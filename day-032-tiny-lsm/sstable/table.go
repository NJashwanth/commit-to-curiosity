// Package sstable writes and reads sorted string tables: immutable files
// of internal keys in order, split into checksummed blocks.
//
//	data block 0 | trailer
//	data block 1 | trailer
//	...
//	filter block (Bloom filter over every user key) | trailer
//	index block (last key of each data block -> its handle) | trailer
//	footer: filter handle, index handle, entry count, magic (48 bytes)
//
// Each trailer is a type byte (0, no compression) and a CRC-32C over the
// block and the type byte.
package sstable

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"sync/atomic"

	"tinylsm/base"
	"tinylsm/bloom"
	"tinylsm/vfs"
)

const (
	trailerLen = 5
	footerLen  = 48
	magic      = 0x6d736c79_6e697427 // "'tinylsm"
)

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// Options controls table layout.
type Options struct {
	BlockSize       int // target size of a data block before it is cut
	RestartInterval int // keys between full-key restart points
	BloomBitsPerKey int // 0 disables the filter
}

func (o Options) withDefaults() Options {
	if o.BlockSize <= 0 {
		o.BlockSize = 4096
	}
	if o.RestartInterval <= 0 {
		o.RestartInterval = 16
	}
	return o
}

type handle struct{ off, size uint64 }

func (h handle) encode(dst []byte) []byte {
	return binary.AppendUvarint(binary.AppendUvarint(dst, h.off), h.size)
}

func decodeHandle(b []byte) (handle, error) {
	off, n := binary.Uvarint(b)
	if n <= 0 {
		return handle{}, ErrCorrupt
	}
	size, m := binary.Uvarint(b[n:])
	if m <= 0 {
		return handle{}, ErrCorrupt
	}
	return handle{off, size}, nil
}

// Meta describes a finished table.
type Meta struct {
	Size              uint64
	Entries           uint64
	Smallest, Largest []byte // internal keys
}

// Writer builds a table. Keys must be added in increasing order.
type Writer struct {
	f       vfs.Writable
	opts    Options
	off     uint64
	data    blockWriter
	index   blockWriter
	hashes  []uint64
	lastUK  []byte
	hasUK   bool
	meta    Meta
	scratch []byte
	err     error
}

// NewWriter starts a table in f.
func NewWriter(f vfs.Writable, opts Options) *Writer {
	opts = opts.withDefaults()
	return &Writer{
		f: f, opts: opts,
		data:  blockWriter{interval: opts.RestartInterval},
		index: blockWriter{interval: 1},
	}
}

// Add appends an entry.
func (w *Writer) Add(ikey, value []byte) error {
	if w.err != nil {
		return w.err
	}
	if w.meta.Entries > 0 && base.Compare(ikey, w.meta.Largest) <= 0 {
		w.err = fmt.Errorf("sstable: keys out of order: %s after %s", base.Format(ikey), base.Format(w.meta.Largest))
		return w.err
	}
	if w.meta.Entries == 0 {
		w.meta.Smallest = append([]byte(nil), ikey...)
	}
	w.meta.Largest = append(w.meta.Largest[:0], ikey...)
	w.meta.Entries++
	if uk := base.UserKey(ikey); w.opts.BloomBitsPerKey > 0 && (!w.hasUK || !bytes.Equal(uk, w.lastUK)) {
		w.hashes = append(w.hashes, bloom.Hash(uk))
		w.lastUK = append(w.lastUK[:0], uk...)
		w.hasUK = true
	}
	w.data.add(ikey, value)
	if w.data.estimatedSize() >= w.opts.BlockSize {
		w.flushData()
	}
	return w.err
}

// EstimatedSize is the size the table would have if finished now.
func (w *Writer) EstimatedSize() uint64 { return w.off + uint64(w.data.estimatedSize()) }

func (w *Writer) writeBlock(b []byte) handle {
	h := handle{w.off, uint64(len(b))}
	crc := crc32.Update(crc32.Checksum(b, castagnoli), castagnoli, []byte{0})
	w.scratch = append(append(w.scratch[:0], b...), 0)
	w.scratch = binary.LittleEndian.AppendUint32(w.scratch, crc)
	if w.err == nil {
		_, w.err = w.f.Write(w.scratch)
	}
	w.off += uint64(len(w.scratch))
	return h
}

func (w *Writer) flushData() {
	if w.data.entries == 0 {
		return
	}
	last := append([]byte(nil), w.data.lastKey...)
	h := w.writeBlock(w.data.finish())
	w.data.reset()
	w.index.add(last, h.encode(nil))
}

// Finish writes the filter, index and footer, syncs and closes the file.
func (w *Writer) Finish() (Meta, error) {
	w.flushData()
	var filter handle
	if w.opts.BloomBitsPerKey > 0 {
		filter = w.writeBlock(bloom.Build(w.hashes, w.opts.BloomBitsPerKey))
	}
	index := w.writeBlock(w.index.finish())
	var foot [footerLen]byte
	binary.LittleEndian.PutUint64(foot[0:], filter.off)
	binary.LittleEndian.PutUint64(foot[8:], filter.size)
	binary.LittleEndian.PutUint64(foot[16:], index.off)
	binary.LittleEndian.PutUint64(foot[24:], index.size)
	binary.LittleEndian.PutUint64(foot[32:], w.meta.Entries)
	binary.LittleEndian.PutUint64(foot[40:], magic)
	if w.err == nil {
		_, w.err = w.f.Write(foot[:])
	}
	w.off += footerLen
	if w.err == nil {
		w.err = w.f.Sync()
	}
	if cerr := w.f.Close(); w.err == nil {
		w.err = cerr
	}
	w.meta.Size = w.off
	return w.meta, w.err
}

// Stats counts what reads cost. Shared by every reader of a store.
type Stats struct {
	BloomChecks    atomic.Int64 // point lookups that consulted a filter
	BloomNegatives atomic.Int64 // ... and skipped the table because of it
	BlockReads     atomic.Int64 // blocks read from the file
	BlockBytes     atomic.Int64
	CacheHits      atomic.Int64
}

// Reader reads a table. It is safe for concurrent use.
type Reader struct {
	f       vfs.Readable
	num     uint64
	index   block
	filter  bloom.Filter
	entries uint64
	cache   *Cache
	stats   *Stats
}

// Open parses the footer, index and filter of a table. num identifies the
// table in the block cache; cache and stats may be nil.
func Open(f vfs.Readable, num uint64, cache *Cache, stats *Stats) (*Reader, error) {
	if stats == nil {
		stats = &Stats{}
	}
	size := f.Size()
	if size < footerLen {
		return nil, fmt.Errorf("%w: file too short", ErrCorrupt)
	}
	var foot [footerLen]byte
	if _, err := f.ReadAt(foot[:], size-footerLen); err != nil {
		return nil, err
	}
	if binary.LittleEndian.Uint64(foot[40:]) != magic {
		return nil, fmt.Errorf("%w: bad magic", ErrCorrupt)
	}
	r := &Reader{f: f, num: num, cache: cache, stats: stats, entries: binary.LittleEndian.Uint64(foot[32:])}
	filter := handle{binary.LittleEndian.Uint64(foot[0:]), binary.LittleEndian.Uint64(foot[8:])}
	index := handle{binary.LittleEndian.Uint64(foot[16:]), binary.LittleEndian.Uint64(foot[24:])}
	ib, err := r.readRaw(index, size)
	if err != nil {
		return nil, err
	}
	if r.index, err = parseBlock(ib); err != nil {
		return nil, err
	}
	if filter.size > 0 {
		fb, err := r.readRaw(filter, size)
		if err != nil {
			return nil, err
		}
		r.filter = fb
	}
	return r, nil
}

// readRaw reads and checks a block, bypassing the cache.
func (r *Reader) readRaw(h handle, size int64) ([]byte, error) {
	if h.off+h.size+trailerLen > uint64(size) || h.size > uint64(size) {
		return nil, fmt.Errorf("%w: block out of range", ErrCorrupt)
	}
	buf := make([]byte, h.size+trailerLen)
	if _, err := r.f.ReadAt(buf, int64(h.off)); err != nil {
		return nil, err
	}
	data := buf[:h.size]
	crc := crc32.Update(crc32.Checksum(data, castagnoli), castagnoli, buf[h.size:h.size+1])
	if buf[h.size] != 0 || crc != binary.LittleEndian.Uint32(buf[h.size+1:]) {
		return nil, fmt.Errorf("%w: checksum mismatch in table %d at %d", ErrCorrupt, r.num, h.off)
	}
	r.stats.BlockReads.Add(1)
	r.stats.BlockBytes.Add(int64(len(buf)))
	return data, nil
}

func (r *Reader) readBlock(h handle) (block, error) {
	if b := r.cache.get(r.num, h.off); b != nil {
		r.stats.CacheHits.Add(1)
		return parseBlock(b)
	}
	data, err := r.readRaw(h, r.f.Size())
	if err != nil {
		return block{}, err
	}
	r.cache.put(r.num, h.off, data)
	return parseBlock(data)
}

// Info summarizes a table's layout.
type Info struct {
	Size        int64
	Entries     uint64
	DataBlocks  int
	IndexBytes  int
	FilterBytes int
	FilterK     int
}

// Info walks the index to describe the table.
func (r *Reader) Info() Info {
	in := Info{Size: r.f.Size(), Entries: r.entries, IndexBytes: len(r.index.data) + len(r.index.restarts) + 4, FilterBytes: len(r.filter)}
	if len(r.filter) > 0 {
		in.FilterK = int(r.filter[len(r.filter)-1])
	}
	it := r.index.iter()
	for it.First(); it.Valid(); it.Next() {
		in.DataBlocks++
	}
	return in
}

// Entries is the number of entries in the table.
func (r *Reader) Entries() uint64 { return r.entries }

// MayContain checks the Bloom filter for a user key.
func (r *Reader) MayContain(ukey []byte) bool { return r.filter.MayContain(bloom.Hash(ukey)) }

// Get returns the first entry >= seek, which must be a SeekKey. found is
// false when the filter rules the user key out or the table has nothing
// at or after seek. The caller checks that the user key matches.
func (r *Reader) Get(seek []byte) (key, value []byte, found bool, err error) {
	if r.filter != nil {
		r.stats.BloomChecks.Add(1)
		if !r.MayContain(base.UserKey(seek)) {
			r.stats.BloomNegatives.Add(1)
			return nil, nil, false, nil
		}
	}
	it := r.NewIter()
	it.SeekGE(seek)
	if !it.Valid() {
		return nil, nil, false, it.Err()
	}
	return it.Key(), it.Value(), true, nil
}

// Close closes the file.
func (r *Reader) Close() error { return r.f.Close() }

// Iter is a two-level iterator: the index picks a data block, then the
// block iterator walks it.
type Iter struct {
	r     *Reader
	index *blockIter
	data  *blockIter
	err   error
}

// NewIter returns an unpositioned iterator.
func (r *Reader) NewIter() *Iter { return &Iter{r: r, index: r.index.iter()} }

func (it *Iter) loadData() bool {
	it.data = nil
	if !it.index.Valid() {
		it.err = it.index.err
		return false
	}
	h, err := decodeHandle(it.index.Value())
	if err != nil {
		it.err = err
		return false
	}
	b, err := it.r.readBlock(h)
	if err != nil {
		it.err = err
		return false
	}
	it.data = b.iter()
	return true
}

// skipEmpty moves to the next block while the current one is exhausted.
func (it *Iter) skipEmpty() {
	for it.data != nil && !it.data.Valid() {
		if it.data.err != nil {
			it.err = it.data.err
			it.data = nil
			return
		}
		it.index.Next()
		if !it.loadData() {
			return
		}
		it.data.First()
	}
}

func (it *Iter) First() {
	it.err = nil
	it.index.First()
	if it.loadData() {
		it.data.First()
		it.skipEmpty()
	}
}

func (it *Iter) SeekGE(target []byte) {
	it.err = nil
	it.index.SeekGE(target)
	if it.loadData() {
		it.data.SeekGE(target)
		it.skipEmpty()
	}
}

func (it *Iter) Next() {
	it.data.Next()
	it.skipEmpty()
}

func (it *Iter) Valid() bool   { return it.err == nil && it.data != nil && it.data.Valid() }
func (it *Iter) Key() []byte   { return it.data.Key() }
func (it *Iter) Value() []byte { return it.data.Value() }
func (it *Iter) Err() error    { return it.err }
func (it *Iter) Close() error  { return nil }
