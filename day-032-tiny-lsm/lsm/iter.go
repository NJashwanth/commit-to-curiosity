package lsm

import (
	"bytes"
	"container/heap"
	"sort"

	"tinylsm/base"
	"tinylsm/sstable"
)

// internalIter walks internal keys in order.
type internalIter interface {
	First()
	SeekGE(ikey []byte)
	Next()
	Valid() bool
	Key() []byte
	Value() []byte
	Err() error
	Close() error
}

// mergingIter merges sorted children with a min-heap.
type mergingIter struct {
	children []internalIter
	h        []int // indexes of valid children, heap-ordered by key
	err      error
}

func newMergingIter(children []internalIter) *mergingIter {
	return &mergingIter{children: children}
}

func (m *mergingIter) Len() int { return len(m.h) }
func (m *mergingIter) Less(i, j int) bool {
	return base.Compare(m.children[m.h[i]].Key(), m.children[m.h[j]].Key()) < 0
}
func (m *mergingIter) Swap(i, j int) { m.h[i], m.h[j] = m.h[j], m.h[i] }
func (m *mergingIter) Push(x any)    { m.h = append(m.h, x.(int)) }
func (m *mergingIter) Pop() any {
	x := m.h[len(m.h)-1]
	m.h = m.h[:len(m.h)-1]
	return x
}

func (m *mergingIter) rebuild() {
	m.h = m.h[:0]
	for i, c := range m.children {
		if c.Valid() {
			m.h = append(m.h, i)
		} else if err := c.Err(); err != nil && m.err == nil {
			m.err = err
		}
	}
	heap.Init(m)
}

func (m *mergingIter) First() {
	for _, c := range m.children {
		c.First()
	}
	m.rebuild()
}

func (m *mergingIter) SeekGE(k []byte) {
	for _, c := range m.children {
		c.SeekGE(k)
	}
	m.rebuild()
}

func (m *mergingIter) Next() {
	c := m.children[m.h[0]]
	c.Next()
	if c.Valid() {
		heap.Fix(m, 0)
		return
	}
	if err := c.Err(); err != nil && m.err == nil {
		m.err = err
	}
	heap.Pop(m)
}

func (m *mergingIter) Valid() bool   { return m.err == nil && len(m.h) > 0 }
func (m *mergingIter) Key() []byte   { return m.children[m.h[0]].Key() }
func (m *mergingIter) Value() []byte { return m.children[m.h[0]].Value() }
func (m *mergingIter) Err() error    { return m.err }
func (m *mergingIter) Close() error {
	for _, c := range m.children {
		c.Close()
	}
	return nil
}

// levelIter walks a sorted level, opening one table at a time.
type levelIter struct {
	db    *DB
	files []*FileMeta
	idx   int
	cur   *sstable.Iter
	err   error
}

func (l *levelIter) open(i int) bool {
	l.idx, l.cur = i, nil
	if i >= len(l.files) {
		return false
	}
	r, err := l.db.table(l.files[i].Num)
	if err != nil {
		l.err = err
		return false
	}
	l.cur = r.NewIter()
	return true
}

func (l *levelIter) skipEmpty() {
	for l.cur != nil && !l.cur.Valid() {
		if err := l.cur.Err(); err != nil {
			l.err = err
			l.cur = nil
			return
		}
		if l.open(l.idx + 1) {
			l.cur.First()
		}
	}
}

func (l *levelIter) First() {
	l.err = nil
	if l.open(0) {
		l.cur.First()
		l.skipEmpty()
	}
}

func (l *levelIter) SeekGE(k []byte) {
	l.err = nil
	i := sort.Search(len(l.files), func(i int) bool { return base.Compare(l.files[i].Largest, k) >= 0 })
	if l.open(i) {
		l.cur.SeekGE(k)
		l.skipEmpty()
	}
}

func (l *levelIter) Next() {
	l.cur.Next()
	l.skipEmpty()
}

func (l *levelIter) Valid() bool   { return l.err == nil && l.cur != nil && l.cur.Valid() }
func (l *levelIter) Key() []byte   { return l.cur.Key() }
func (l *levelIter) Value() []byte { return l.cur.Value() }
func (l *levelIter) Err() error    { return l.err }
func (l *levelIter) Close() error  { return nil }

// IterOptions bounds an iterator and picks the view it reads.
type IterOptions struct {
	Lower    []byte    // inclusive; nil means the first key
	Upper    []byte    // exclusive; nil means no bound
	Snapshot *Snapshot // nil reads the latest state
}

// Iterator walks live user keys in order.
type Iterator struct {
	db     *DB
	v      *Version
	it     *mergingIter
	seq    uint64
	lower  []byte
	upper  []byte
	key    []byte
	val    []byte
	valid  bool
	closed bool
}

// NewIter returns an iterator over the memtable and every table, pinned
// to the current version so compactions cannot delete what it reads.
func (db *DB) NewIter(opts *IterOptions) *Iterator {
	var o IterOptions
	if opts != nil {
		o = *opts
	}
	db.mu.Lock()
	mem, v, seq := db.mem, db.current, db.lastSeq
	if o.Snapshot != nil {
		seq = o.Snapshot.seq
	}
	v.refs++
	db.mu.Unlock()
	children := []internalIter{mem.NewIter()}
	for _, f := range v.Levels[0] {
		children = append(children, &tableIter{db: db, num: f.Num})
	}
	for l := 1; l < len(v.Levels); l++ {
		if len(v.Levels[l]) > 0 {
			children = append(children, &levelIter{db: db, files: v.Levels[l]})
		}
	}
	return &Iterator{db: db, v: v, it: newMergingIter(children), seq: seq,
		lower: append([]byte(nil), o.Lower...), upper: append([]byte(nil), o.Upper...)}
}

// tableIter opens one L0 table lazily.
type tableIter struct {
	db  *DB
	num uint64
	levelIter
}

func (t *tableIter) init() {
	if t.levelIter.db == nil {
		t.levelIter = levelIter{db: t.db, files: []*FileMeta{{Num: t.num}}}
	}
}
func (t *tableIter) First() { t.init(); t.levelIter.First() }
func (t *tableIter) SeekGE(k []byte) {
	t.init()
	t.levelIter.err = nil
	if t.levelIter.open(0) {
		t.levelIter.cur.SeekGE(k)
		t.levelIter.skipEmpty()
	}
}

// First moves to the first key (or Lower).
func (it *Iterator) First() {
	if len(it.lower) > 0 {
		it.it.SeekGE(base.SeekKey(it.lower, it.seq))
	} else {
		it.it.First()
	}
	it.findNext(nil, false)
}

// SeekGE moves to the first key >= key.
func (it *Iterator) SeekGE(key []byte) {
	if len(it.lower) > 0 && bytes.Compare(key, it.lower) < 0 {
		key = it.lower
	}
	it.it.SeekGE(base.SeekKey(key, it.seq))
	it.findNext(nil, false)
}

// Next moves to the next key.
func (it *Iterator) Next() {
	skip := append([]byte(nil), it.key...)
	it.it.Next()
	it.findNext(skip, true)
}

// findNext stops at the newest visible version of the next user key,
// skipping versions newer than the snapshot, older versions and keys
// whose newest visible version is a delete.
func (it *Iterator) findNext(skip []byte, skipping bool) {
	it.valid = false
	for ; it.it.Valid(); it.it.Next() {
		k := it.it.Key()
		uk := base.UserKey(k)
		if base.Seq(k) > it.seq {
			continue
		}
		if skipping && bytes.Equal(uk, skip) {
			continue
		}
		if len(it.upper) > 0 && bytes.Compare(uk, it.upper) >= 0 {
			return
		}
		if base.KindOf(k) == base.KindDelete {
			skip, skipping = append(skip[:0], uk...), true
			continue
		}
		it.key = append(it.key[:0], uk...)
		it.val = append(it.val[:0], it.it.Value()...)
		it.valid = true
		return
	}
}

func (it *Iterator) Valid() bool   { return it.valid }
func (it *Iterator) Key() []byte   { return it.key }
func (it *Iterator) Value() []byte { return it.val }
func (it *Iterator) Err() error    { return it.it.Err() }

// Close releases the version the iterator pinned.
func (it *Iterator) Close() error {
	if it.closed {
		return nil
	}
	it.closed = true
	it.it.Close()
	it.db.unref(it.v)
	return it.Err()
}
