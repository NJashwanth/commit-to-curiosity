package sstable

import (
	"container/list"
	"sync"
)

// Cache is an LRU cache of decoded blocks, charged by size in bytes.
// A nil *Cache caches nothing.
type Cache struct {
	mu       sync.Mutex
	capacity int64
	used     int64
	ll       *list.List
	items    map[cacheKey]*list.Element
}

type cacheKey struct{ file, off uint64 }

type cacheEntry struct {
	key  cacheKey
	data []byte
}

// NewCache returns a cache holding up to capacity bytes.
func NewCache(capacity int64) *Cache {
	return &Cache{capacity: capacity, ll: list.New(), items: map[cacheKey]*list.Element{}}
}

func (c *Cache) get(file, off uint64) []byte {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.items[cacheKey{file, off}]; ok {
		c.ll.MoveToFront(e)
		return e.Value.(*cacheEntry).data
	}
	return nil
}

func (c *Cache) put(file, off uint64, data []byte) {
	if c == nil || int64(len(data)) > c.capacity {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	k := cacheKey{file, off}
	if _, ok := c.items[k]; ok {
		return
	}
	c.items[k] = c.ll.PushFront(&cacheEntry{k, data})
	c.used += int64(len(data))
	for c.used > c.capacity {
		e := c.ll.Back()
		ce := e.Value.(*cacheEntry)
		c.ll.Remove(e)
		delete(c.items, ce.key)
		c.used -= int64(len(ce.data))
	}
}

// Evict drops every block of one file, used when a table is deleted.
func (c *Cache) Evict(file uint64) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for e := c.ll.Front(); e != nil; {
		next := e.Next()
		if ce := e.Value.(*cacheEntry); ce.key.file == file {
			c.ll.Remove(e)
			delete(c.items, ce.key)
			c.used -= int64(len(ce.data))
		}
		e = next
	}
}

// Used is the number of bytes cached.
func (c *Cache) Used() int64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.used
}
