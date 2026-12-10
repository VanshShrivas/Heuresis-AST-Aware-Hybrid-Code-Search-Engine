package cache

import (
	"sync"
	"sync/atomic"
)

// node is one node in the intrusive doubly linked recency list.
type node[K comparable, V any] struct {
	key        K
	value      V
	prev, next *node[K, V]
}

// a hash map gives O(1) key lookup, and a doubly linked list keeps. Two sentinel nodes remove all the nil checks from link/unlink.
//
// Get takes the full mutex rather than a read lock because a hit moves the
// node to the front, which mutates the list.
// Values are stored as-is. If V is a slice or map, callers must treat what
// they get back as read-only.
type LRU[K comparable, V any] struct {
	mu       sync.Mutex
	capacity int
	items    map[K]*node[K, V]
	head     *node[K, V]
	tail     *node[K, V]

	hits   atomic.Uint64
	misses atomic.Uint64
}

// New creates an LRU holding at most capacity entries.
// A capacity <= 0 produces a disabled cache: Put is a no-op and Get always misses.
func New[K comparable, V any](capacity int) *LRU[K, V] {
	if capacity < 0 {
		capacity = 0
	}
	head := &node[K, V]{}
	tail := &node[K, V]{}
	head.next = tail
	tail.prev = head

	return &LRU[K, V]{
		capacity: capacity,
		items:    make(map[K]*node[K, V], capacity),
		head:     head,
		tail:     tail,
	}
}

// Get returns the cached value for key and marks it as most recently used.
func (c *LRU[K, V]) Get(key K) (V, bool) {
	c.mu.Lock()
	e, ok := c.items[key]
	if ok {
		c.moveToFront(e)
		v := e.value
		c.mu.Unlock()
		c.hits.Add(1)
		return v, true
	}
	c.mu.Unlock()

	c.misses.Add(1)
	var zero V
	return zero, false
}

// Put inserts or updates key. When the cache is full, the least recently
// used node is evicted to make room.
func (c *LRU[K, V]) Put(key K, value V) {
	if c.capacity == 0 {
		return
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if e, ok := c.items[key]; ok {
		e.value = value
		c.moveToFront(e)
		return
	}

	if len(c.items) >= c.capacity {
		oldest := c.tail.prev
		c.unlink(oldest)
		delete(c.items, oldest.key)
	}

	e := &node[K, V]{key: key, value: value}
	c.pushFront(e)
	c.items[key] = e
}

// Remove deletes key if present and reports whether anything was removed.
func (c *LRU[K, V]) Remove(key K) bool {
	c.mu.Lock()
	defer c.mu.Unlock()

	e, ok := c.items[key]
	if !ok {
		return false
	}
	c.unlink(e)
	delete(c.items, key)
	return true
}

// Clear drops every node. Hit/miss counters are kept so stats stay meaningful
// across invalidations (the search engine clears the result cache on every index write).
func (c *LRU[K, V]) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.items = make(map[K]*node[K, V], c.capacity)
	c.head.next = c.tail
	c.tail.prev = c.head
}

// Len returns the number of cached entries.
func (c *LRU[K, V]) Len() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.items)
}

// Capacity returns the maximum number of entries the cache holds.
func (c *LRU[K, V]) Capacity() int { return c.capacity }

// Stats is a point-in-time view of cache effectiveness.
type Stats struct {
	Hits    uint64
	Misses  uint64
	HitRate float64 // 0.0 when no lookups have happened
}

// Stats returns the cumulative hit/miss counters.
func (c *LRU[K, V]) Stats() Stats {
	h := c.hits.Load()
	m := c.misses.Load()
	var rate float64
	if total := h + m; total > 0 {
		rate = float64(h) / float64(total)
	}
	return Stats{Hits: h, Misses: m, HitRate: rate}
}

// ResetStats zeroes the hit/miss counters.
func (c *LRU[K, V]) ResetStats() {
	c.hits.Store(0)
	c.misses.Store(0)
}

// --- list helpers (caller must hold c.mu) ---

func (c *LRU[K, V]) pushFront(e *node[K, V]) {
	e.prev = c.head
	e.next = c.head.next
	c.head.next.prev = e
	c.head.next = e
}

func (c *LRU[K, V]) unlink(e *node[K, V]) {
	e.prev.next = e.next
	e.next.prev = e.prev
	e.prev = nil
	e.next = nil
}

func (c *LRU[K, V]) moveToFront(e *node[K, V]) {
	if c.head.next == e {
		return
	}
	c.unlink(e)
	c.pushFront(e)
}
