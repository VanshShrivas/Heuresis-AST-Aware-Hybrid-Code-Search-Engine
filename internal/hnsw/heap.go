package hnsw

// distItem pairs an internal dense node index with its distance to a target vector.
type distItem struct {
	nodeIdx uint32
	dist    float32
}

// minHeap pops the closest candidate (smallest dist) first without interface boxing.
type minHeap []distItem

func (h minHeap) peek() distItem { return h[0] }

func (h *minHeap) pushItem(it distItem) {
	s := append(*h, it)
	i := len(s) - 1
	for i > 0 {
		p := (i - 1) >> 1
		if s[i].dist >= s[p].dist {
			break
		}
		s[i], s[p] = s[p], s[i]
		i = p
	}
	*h = s
}

func (h *minHeap) popItem() distItem {
	s := *h
	top := s[0]
	last := len(s) - 1
	s[0] = s[last]
	s = s[:last]

	i := 0
	for {
		l := (i << 1) + 1
		if l >= last {
			break
		}
		best := l
		if r := l + 1; r < last && s[r].dist < s[l].dist {
			best = r
		}
		if s[i].dist <= s[best].dist {
			break
		}
		s[i], s[best] = s[best], s[i]
		i = best
	}
	*h = s
	return top
}

// maxHeap keeps the farthest accepted result (largest dist) at index 0 without interface boxing.
type maxHeap []distItem

func (h maxHeap) peek() distItem { return h[0] }

func (h *maxHeap) pushItem(it distItem) {
	s := append(*h, it)
	i := len(s) - 1
	for i > 0 {
		p := (i - 1) >> 1
		if s[i].dist <= s[p].dist {
			break
		}
		s[i], s[p] = s[p], s[i]
		i = p
	}
	*h = s
}

func (h *maxHeap) popItem() distItem {
	s := *h
	top := s[0]
	last := len(s) - 1
	s[0] = s[last]
	s = s[:last]

	i := 0
	for {
		l := (i << 1) + 1
		if l >= last {
			break
		}
		best := l
		if r := l + 1; r < last && s[r].dist > s[l].dist {
			best = r
		}
		if s[i].dist >= s[best].dist {
			break
		}
		s[i], s[best] = s[best], s[i]
		i = best
	}
	*h = s
	return top
}
