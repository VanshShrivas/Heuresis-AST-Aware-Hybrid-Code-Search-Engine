package cache_test

import (
	"fmt"
	"sync"
	"testing"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/cache"
)

func TestLRUGetPutAndEvictionOrder(t *testing.T) {
	c := cache.New[string, int](3)

	c.Put("a", 1)
	c.Put("b", 2)
	c.Put("c", 3)

	// Touch "a" so it becomes most recent; "b" is now the oldest.
	if v, ok := c.Get("a"); !ok || v != 1 {
		t.Fatalf("Get(a) = %d,%v want 1,true", v, ok)
	}

	// Inserting "d" must evict "b", not "a".
	c.Put("d", 4)

	if _, ok := c.Get("b"); ok {
		t.Fatal("expected b to be evicted as least recently used")
	}
	for _, k := range []string{"a", "c", "d"} {
		if _, ok := c.Get(k); !ok {
			t.Fatalf("expected %q to still be cached", k)
		}
	}
	if c.Len() != 3 {
		t.Fatalf("Len = %d, want 3", c.Len())
	}
}

func TestLRUUpdateExistingKeyRefreshesRecency(t *testing.T) {
	c := cache.New[string, int](2)
	c.Put("x", 1)
	c.Put("y", 2)

	// Overwriting "x" should update the value and make it most recent.
	c.Put("x", 10)
	c.Put("z", 3) // should evict "y"

	if v, ok := c.Get("x"); !ok || v != 10 {
		t.Fatalf("Get(x) = %d,%v want 10,true", v, ok)
	}
	if _, ok := c.Get("y"); ok {
		t.Fatal("expected y to be evicted after x was refreshed")
	}
	if c.Len() != 2 {
		t.Fatalf("Len = %d, want 2 (update must not grow the cache)", c.Len())
	}
}

func TestLRURemoveClearAndStats(t *testing.T) {
	c := cache.New[int, string](4)
	c.Put(1, "one")
	c.Put(2, "two")

	if !c.Remove(1) {
		t.Fatal("Remove(1) should report true")
	}
	if c.Remove(1) {
		t.Fatal("second Remove(1) should report false")
	}

	c.Get(2) // hit
	c.Get(1) // miss
	c.Get(9) // miss

	s := c.Stats()
	if s.Hits != 1 || s.Misses != 2 {
		t.Fatalf("stats = %+v, want 1 hit / 2 misses", s)
	}
	if s.HitRate < 0.333 || s.HitRate > 0.334 {
		t.Fatalf("HitRate = %f, want ~0.333", s.HitRate)
	}

	c.Clear()
	if c.Len() != 0 {
		t.Fatalf("Len after Clear = %d, want 0", c.Len())
	}
	if _, ok := c.Get(2); ok {
		t.Fatal("expected cache to be empty after Clear")
	}

	// Cache must still work normally after Clear (sentinels re-linked correctly).
	c.Put(5, "five")
	if v, ok := c.Get(5); !ok || v != "five" {
		t.Fatalf("Get(5) after Clear = %q,%v", v, ok)
	}

	c.ResetStats()
	if s := c.Stats(); s.Hits != 0 || s.Misses != 0 || s.HitRate != 0 {
		t.Fatalf("stats after reset = %+v", s)
	}
}

func TestLRUDisabledWhenCapacityZero(t *testing.T) {
	c := cache.New[string, int](0)
	c.Put("a", 1)
	if _, ok := c.Get("a"); ok {
		t.Fatal("zero-capacity cache should never return hits")
	}
	if c.Len() != 0 {
		t.Fatalf("Len = %d, want 0", c.Len())
	}
}

func TestLRUCapacityOneChurn(t *testing.T) {
	c := cache.New[int, int](1)
	for i := 0; i < 100; i++ {
		c.Put(i, i*i)
		if v, ok := c.Get(i); !ok || v != i*i {
			t.Fatalf("Get(%d) = %d,%v", i, v, ok)
		}
		if i > 0 {
			if _, ok := c.Get(i - 1); ok {
				t.Fatalf("expected %d to be evicted with capacity 1", i-1)
			}
		}
	}
}

func TestLRUConcurrentAccess(t *testing.T) {
	c := cache.New[string, int](64)

	var wg sync.WaitGroup
	for w := 0; w < 16; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 2000; i++ {
				key := fmt.Sprintf("k%d", (worker*7+i)%128)
				switch i % 5 {
				case 0, 1:
					c.Put(key, i)
				case 2, 3:
					c.Get(key)
				case 4:
					if i%200 == 4 {
						c.Clear()
					} else {
						c.Remove(key)
					}
				}
			}
		}(w)
	}
	wg.Wait()

	if n := c.Len(); n > c.Capacity() {
		t.Fatalf("Len %d exceeded capacity %d under concurrency", n, c.Capacity())
	}
}
