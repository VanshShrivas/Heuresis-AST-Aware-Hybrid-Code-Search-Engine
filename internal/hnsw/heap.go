package hnsw

import "container/heap"

// distItem pairs an internal dense node index with its distance to a target vector.
type distItem struct {
	nodeIdx uint32
	dist    float32
}

// minHeap pops the closest candidate (smallest dist) first.
type minHeap []distItem

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i].dist < h[j].dist }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }

func (h *minHeap) Push(x any) {
	*h = append(*h, x.(distItem))
}

func (h *minHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

func (h *minHeap) pushItem(it distItem) { heap.Push(h, it) }
func (h *minHeap) popItem() distItem    { return heap.Pop(h).(distItem) }
func (h minHeap) peek() distItem        { return h[0] }

// maxHeap keeps the farthest accepted result (largest dist) at index 0 so beam search
// can check and evict the worst item in its top-ef window in O(1) / O(log ef).
type maxHeap []distItem

func (h maxHeap) Len() int           { return len(h) }
func (h maxHeap) Less(i, j int) bool { return h[i].dist > h[j].dist }
func (h maxHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }

func (h *maxHeap) Push(x any) {
	*h = append(*h, x.(distItem))
}

func (h *maxHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

func (h *maxHeap) pushItem(it distItem) { heap.Push(h, it) }
func (h *maxHeap) popItem() distItem    { return heap.Pop(h).(distItem) }
func (h maxHeap) peek() distItem        { return h[0] }
