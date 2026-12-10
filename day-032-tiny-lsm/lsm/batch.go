package lsm

import (
	"encoding/binary"
	"errors"

	"tinylsm/base"
)

// Batch collects writes that are applied atomically: after a crash
// either all of them are there or none.
type Batch struct {
	data      []byte
	count     int
	userBytes int64
}

// Put adds a set.
func (b *Batch) Put(key, value []byte) {
	b.data = append(b.data, byte(base.KindSet))
	b.data = binary.AppendUvarint(b.data, uint64(len(key)))
	b.data = append(b.data, key...)
	b.data = binary.AppendUvarint(b.data, uint64(len(value)))
	b.data = append(b.data, value...)
	b.count++
	b.userBytes += int64(len(key) + len(value))
}

// Delete adds a delete.
func (b *Batch) Delete(key []byte) {
	b.data = append(b.data, byte(base.KindDelete))
	b.data = binary.AppendUvarint(b.data, uint64(len(key)))
	b.data = append(b.data, key...)
	b.count++
	b.userBytes += int64(len(key))
}

// Len is the number of writes in the batch.
func (b *Batch) Len() int { return b.count }

// Reset empties the batch.
func (b *Batch) Reset() { *b = Batch{data: b.data[:0]} }

// record is the WAL payload: first sequence number, count, entries.
func (b *Batch) record(seq uint64) []byte {
	rec := make([]byte, 12, 12+len(b.data))
	binary.LittleEndian.PutUint64(rec, seq)
	binary.LittleEndian.PutUint32(rec[8:], uint32(b.count))
	return append(rec, b.data...)
}

var errBadBatch = errors.New("lsm: malformed batch record")

// decodeRecord calls fn for each entry of a WAL record with its sequence
// number, and returns the first sequence and the count.
func decodeRecord(rec []byte, fn func(seq uint64, kind base.Kind, key, value []byte)) (uint64, int, error) {
	if len(rec) < 12 {
		return 0, 0, errBadBatch
	}
	seq := binary.LittleEndian.Uint64(rec)
	count := int(binary.LittleEndian.Uint32(rec[8:]))
	type entry struct {
		kind       base.Kind
		key, value []byte
	}
	var entries []entry
	p := rec[12:]
	for i := 0; i < count; i++ {
		if len(p) < 1 {
			return 0, 0, errBadBatch
		}
		kind := base.Kind(p[0])
		p = p[1:]
		key, rest, ok := readSlice(p)
		if !ok || kind > base.KindMax {
			return 0, 0, errBadBatch
		}
		p = rest
		var value []byte
		if kind == base.KindSet {
			if value, p, ok = readSlice(p); !ok {
				return 0, 0, errBadBatch
			}
		}
		entries = append(entries, entry{kind, key, value})
	}
	if len(p) != 0 {
		return 0, 0, errBadBatch
	}
	for i, e := range entries { // apply only a record that parsed in full
		fn(seq+uint64(i), e.kind, e.key, e.value)
	}
	return seq, count, nil
}

func readSlice(p []byte) ([]byte, []byte, bool) {
	n, k := binary.Uvarint(p)
	if k <= 0 || n > uint64(len(p)-k) {
		return nil, nil, false
	}
	return p[k : k+int(n)], p[k+int(n):], true
}
