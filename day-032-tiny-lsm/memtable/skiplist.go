// Package memtable is the in-memory write buffer: a skiplist of internal
// keys. One goroutine inserts while any number read; readers never lock
// because each new node is fully built before it is published with an
// atomic store, bottom level first.
package memtable

import (
	"sync/atomic"

	"tinylsm/base"
)

const maxHeight = 12

type node struct {
	key, value []byte
	next       [maxHeight]atomic.Pointer[node]
}

// Skiplist holds internal keys in sorted order. Keys must be unique.
type Skiplist struct {
	head   node
	height atomic.Int32
	rnd    uint64
	bytes  atomic.Int64
	count  atomic.Int64
}

// New returns an empty skiplist. The seed makes node heights repeatable.
func New(seed uint64) *Skiplist {
	s := &Skiplist{rnd: seed | 1}
	s.height.Store(1)
	return s
}

// randomHeight returns a height with P(h > n) = 4^-n (xorshift64*).
func (s *Skiplist) randomHeight() int {
	h := 1
	for h < maxHeight {
		s.rnd ^= s.rnd >> 12
		s.rnd ^= s.rnd << 25
		s.rnd ^= s.rnd >> 27
		if (s.rnd*2685821657736338717)>>62 != 0 { // 3 in 4: stop
			break
		}
		h++
	}
	return h
}

// findGE returns the first node >= key; if prev is non-nil it receives
// the last node < key at every level.
func (s *Skiplist) findGE(key []byte, prev *[maxHeight]*node) *node {
	x := &s.head
	level := int(s.height.Load()) - 1
	for {
		next := x.next[level].Load()
		if next != nil && base.Compare(next.key, key) < 0 {
			x = next
			continue
		}
		if prev != nil {
			prev[level] = x
		}
		if level == 0 {
			return next
		}
		level--
	}
}

// Add inserts a key and value. Only one goroutine may call Add at a time.
func (s *Skiplist) Add(key, value []byte) {
	var prev [maxHeight]*node
	s.findGE(key, &prev)
	h := s.randomHeight()
	if cur := int(s.height.Load()); h > cur {
		for i := cur; i < h; i++ {
			prev[i] = &s.head
		}
		s.height.Store(int32(h))
	}
	n := &node{key: append([]byte(nil), key...), value: append([]byte(nil), value...)}
	for i := 0; i < h; i++ {
		n.next[i].Store(prev[i].next[i].Load())
	}
	for i := 0; i < h; i++ { // publish bottom up
		prev[i].next[i].Store(n)
	}
	s.bytes.Add(int64(len(key) + len(value) + 16 + 8*h))
	s.count.Add(1)
}

// Bytes is an estimate of the memory used, which decides when to flush.
func (s *Skiplist) Bytes() int64 { return s.bytes.Load() }

// Len is the number of entries.
func (s *Skiplist) Len() int { return int(s.count.Load()) }

// Iter is a forward iterator over the skiplist.
type Iter struct {
	s *Skiplist
	n *node
}

// NewIter returns an unpositioned iterator.
func (s *Skiplist) NewIter() *Iter { return &Iter{s: s} }

func (it *Iter) First()            { it.n = it.s.head.next[0].Load() }
func (it *Iter) SeekGE(key []byte) { it.n = it.s.findGE(key, nil) }
func (it *Iter) Next()             { it.n = it.n.next[0].Load() }
func (it *Iter) Valid() bool       { return it.n != nil }
func (it *Iter) Key() []byte       { return it.n.key }
func (it *Iter) Value() []byte     { return it.n.value }
func (it *Iter) Err() error        { return nil }
func (it *Iter) Close() error      { return nil }
