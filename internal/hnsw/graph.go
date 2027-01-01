package hnsw

import (
	"fmt"
	"math"
	"math/rand"
	"sort"
	"sync"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

type searchScratch struct {
	visited bitset
	cands   minHeap
	results maxHeap
}

var searchScratchPool = sync.Pool{
	New: func() any { return &searchScratch{} },
}

const (
	DefaultM              = 16
	DefaultEfConstruction = 200
	DefaultEfSearch       = 64
	DefaultSeed           = 42
)

// Config tunes HNSW graph connectivity and search beam widths.
type Config struct {
	M              int
	EfConstruction int
	EfSearch       int
	Seed           int64
}

func (c Config) normalized() Config {
	if c.M <= 1 {
		c.M = DefaultM
	}
	if c.EfConstruction <= 0 {
		c.EfConstruction = DefaultEfConstruction
	}
	if c.EfSearch <= 0 {
		c.EfSearch = DefaultEfSearch
	}
	if c.Seed == 0 {
		c.Seed = DefaultSeed
	}
	return c
}

// SearchHit pairs an active ChunkID with its cosine similarity score.
type SearchHit struct {
	DocID      model.ChunkID
	Similarity float32
}

type node struct {
	id      model.ChunkID
	vec     []float32
	level   int
	friends [][]uint32 // friends[layer] holds dense internal node indices
}

// Graph implements a multi-layer Hierarchical Navigable Small World (HNSW) vector index.
// Search is completely read-only and safe for concurrent callers under a shared RLock;
// Insert, Delete, and Compact mutate the graph and require exclusive write synchronization.
type Graph struct {
	cfg   Config
	mMax0 int
	mL    float64
	dim   int

	nodes        []node
	idToIdx      map[model.ChunkID]uint32
	tombstones   bitset
	deletedCount int

	entryPoint int32
	maxLevel   int
	rng        *rand.Rand
}

// NewGraph constructs an empty HNSW graph with the provided configuration.
func NewGraph(cfg Config) *Graph {
	cfg = cfg.normalized()
	return &Graph{
		cfg:        cfg,
		mMax0:      cfg.M * 2,
		mL:         1.0 / math.Log(float64(cfg.M)),
		idToIdx:    make(map[model.ChunkID]uint32),
		entryPoint: -1,
		maxLevel:   -1,
		rng:        rand.New(rand.NewSource(cfg.Seed)),
	}
}

// Insert adds a chunk's vector into the multi-layer graph.
// If id already exists, the previous node slot is tombstoned before inserting the new one.
func (g *Graph) Insert(id model.ChunkID, vec []float32) error {
	if len(vec) == 0 {
		return fmt.Errorf("hnsw insert: empty vector for doc %d", id)
	}
	if g.dim == 0 {
		g.dim = len(vec)
	} else if len(vec) != g.dim {
		return fmt.Errorf("hnsw insert: vector dim %d does not match graph dim %d", len(vec), g.dim)
	}

	if _, exists := g.idToIdx[id]; exists {
		g.Delete(id)
	}

	stored := make([]float32, len(vec))
	copy(stored, vec)
	embed.NormalizeL2(stored)

	lvl := g.randomLevel()
	newIdx := uint32(len(g.nodes))
	friends := make([][]uint32, lvl+1)

	g.nodes = append(g.nodes, node{
		id:      id,
		vec:     stored,
		level:   lvl,
		friends: friends,
	})
	g.idToIdx[id] = newIdx

	// First node becomes the global entry point immediately.
	if g.entryPoint < 0 {
		g.entryPoint = int32(newIdx)
		g.maxLevel = lvl
		return nil
	}

	curr := uint32(g.entryPoint)
	topLevel := g.maxLevel

	// Phase 1: Greedy hop (ef = 1) down through layers above the new node's assigned level.
	for l := topLevel; l > lvl; l-- {
		curr = g.greedyClosest(stored, curr, l)
	}

	// Phase 2: Beam search (efConstruction) + diverse bidirectional linking down to layer 0.
	startLinkLayer := lvl
	if topLevel < startLinkLayer {
		startLinkLayer = topLevel
	}

	for l := startLinkLayer; l >= 0; l-- {
		cands := g.searchLayer(stored, curr, g.cfg.EfConstruction, l)
		mMax := g.maxNeighborsForLayer(l)
		selected := g.selectNeighborsHeuristic(stored, cands, mMax)

		nbIndices := make([]uint32, len(selected))
		for i, s := range selected {
			nbIndices[i] = s.nodeIdx
		}
		g.nodes[newIdx].friends[l] = nbIndices

		for _, nbIdx := range nbIndices {
			g.connectReverse(nbIdx, newIdx, l, mMax)
		}

		if len(selected) > 0 {
			curr = selected[0].nodeIdx
		}
	}

	if lvl > g.maxLevel {
		g.entryPoint = int32(newIdx)
		g.maxLevel = lvl
	}
	return nil
}

// Search returns up to k non-tombstoned chunks closest to query, sorted by descending similarity.
// Passing efSearch <= 0 uses the graph's configured default EfSearch.
func (g *Graph) Search(query []float32, k int, efSearch int) []SearchHit {
	if k <= 0 || g.entryPoint < 0 || g.ActiveCount() == 0 || len(query) != g.dim {
		return nil
	}

	q := query
	// Normalize a local copy only if the caller passed a vector far from unit length.
	normSq := DotProduct(query, query)
	if normSq == 0 {
		return nil
	}
	if normSq < 0.999 || normSq > 1.001 {
		q = make([]float32, len(query))
		copy(q, query)
		embed.NormalizeL2(q)
	}

	if efSearch <= 0 {
		efSearch = g.cfg.EfSearch
	}
	if efSearch < k {
		efSearch = k
	}
	// Widen beam proportionally when tombstones are present so deleted nodes don't starve top-K.
	if g.deletedCount > 0 {
		liveRatio := 1.0 - g.TombstoneRatio()
		if liveRatio > 0.05 {
			scaled := int(math.Ceil(float64(efSearch) / liveRatio))
			if scaled > efSearch {
				efSearch = scaled
			}
		} else {
			efSearch = len(g.nodes)
		}
	}

	curr := uint32(g.entryPoint)
	for l := g.maxLevel; l > 0; l-- {
		curr = g.greedyClosest(q, curr, l)
	}

	cands := g.searchLayer(q, curr, efSearch, 0)
	sort.Slice(cands, func(i, j int) bool {
		return cands[i].dist < cands[j].dist
	})

	hits := make([]SearchHit, 0, k)
	for _, c := range cands {
		if g.tombstones.test(c.nodeIdx) {
			continue
		}
		hits = append(hits, SearchHit{
			DocID:      g.nodes[c.nodeIdx].id,
			Similarity: 1.0 - c.dist,
		})
		if len(hits) == k {
			break
		}
	}
	return hits
}

// Delete marks id as a tombstone in O(1). Tombstoned nodes stay routable for graph
// connectivity until Compact() rebuilds the index.
func (g *Graph) Delete(id model.ChunkID) {
	idx, ok := g.idToIdx[id]
	if !ok {
		return
	}
	if g.tombstones.test(idx) {
		return
	}
	g.tombstones.set(idx)
	g.deletedCount++
	delete(g.idToIdx, id)
}

// Compact rebuilds a fresh graph containing only live (non-tombstoned) nodes,
// returning the number of purged tombstones.
func (g *Graph) Compact() int {
	purged := g.deletedCount
	if purged == 0 {
		return 0
	}

	rebuilt := NewGraph(g.cfg)
	rebuilt.dim = g.dim
	for i := range g.nodes {
		if g.tombstones.test(uint32(i)) {
			continue
		}
		nd := &g.nodes[i]
		_ = rebuilt.Insert(nd.id, nd.vec)
	}

	*g = *rebuilt
	return purged
}

// VectorForID retrieves a copy of the stored unit vector for an active ChunkID.
func (g *Graph) VectorForID(id model.ChunkID) ([]float32, bool) {
	idx, ok := g.idToIdx[id]
	if !ok || g.tombstones.test(idx) {
		return nil, false
	}
	out := make([]float32, len(g.nodes[idx].vec))
	copy(out, g.nodes[idx].vec)
	return out, true
}

func (g *Graph) Dimension() int      { return g.dim }
func (g *Graph) TotalCount() int     { return len(g.nodes) }
func (g *Graph) TombstoneCount() int { return g.deletedCount }
func (g *Graph) ActiveCount() int    { return len(g.nodes) - g.deletedCount }

func (g *Graph) TombstoneRatio() float64 {
	if len(g.nodes) == 0 {
		return 0
	}
	return float64(g.deletedCount) / float64(len(g.nodes))
}

func (g *Graph) randomLevel() int {
	u := g.rng.Float64()
	if u < 1e-12 {
		u = 1e-12
	}
	return int(-math.Log(u) * g.mL)
}

func (g *Graph) maxNeighborsForLayer(layer int) int {
	if layer == 0 {
		return g.mMax0
	}
	return g.cfg.M
}

// greedyClosest performs zero-allocation greedy descent (ef = 1) on a single upper layer.
func (g *Graph) greedyClosest(target []float32, startIdx uint32, layer int) uint32 {
	curr := startIdx
	currDist := CosineDistance(target, g.nodes[curr].vec)

	for {
		improved := false
		if layer < len(g.nodes[curr].friends) {
			for _, nb := range g.nodes[curr].friends[layer] {
				d := CosineDistance(target, g.nodes[nb].vec)
				if d < currDist {
					curr = nb
					currDist = d
					improved = true
				}
			}
		}
		if !improved {
			return curr
		}
	}
}

// searchLayer runs HNSW Algorithm 2 (beam search of width ef) on a single layer.
func (g *Graph) searchLayer(target []float32, entryIdx uint32, ef int, layer int) []distItem {
	sc := searchScratchPool.Get().(*searchScratch)
	sc.visited.reset(len(g.nodes))
	sc.cands = sc.cands[:0]
	sc.results = sc.results[:0]
	defer searchScratchPool.Put(sc)

	sc.visited.set(entryIdx)

	entryDist := CosineDistance(target, g.nodes[entryIdx].vec)
	sc.cands.pushItem(distItem{nodeIdx: entryIdx, dist: entryDist})
	sc.results.pushItem(distItem{nodeIdx: entryIdx, dist: entryDist})

	for len(sc.cands) > 0 {
		closest := sc.cands.popItem()
		farthestResult := sc.results.peek()
		if closest.dist > farthestResult.dist && len(sc.results) >= ef {
			break
		}

		nd := &g.nodes[closest.nodeIdx]
		if layer >= len(nd.friends) {
			continue
		}

		for _, nb := range nd.friends[layer] {
			if sc.visited.test(nb) {
				continue
			}
			sc.visited.set(nb)

			d := CosineDistance(target, g.nodes[nb].vec)
			if len(sc.results) < ef || d < sc.results.peek().dist {
				item := distItem{nodeIdx: nb, dist: d}
				sc.cands.pushItem(item)
				sc.results.pushItem(item)
				if len(sc.results) > ef {
					_ = sc.results.popItem()
				}
			}
		}
	}

	out := make([]distItem, len(sc.results))
	copy(out, sc.results)
	return out
}

// selectNeighborsHeuristic implements HNSW Algorithm 4 (diverse neighbor selection
// with keepPrunedConnections backfill) to preserve cross-cluster bridges.
func (g *Graph) selectNeighborsHeuristic(baseVec []float32, cands []distItem, maxM int) []distItem {
	_ = baseVec
	if len(cands) <= maxM {
		sorted := make([]distItem, len(cands))
		copy(sorted, cands)
		sort.Slice(sorted, func(i, j int) bool { return sorted[i].dist < sorted[j].dist })
		return sorted
	}

	sorted := make([]distItem, len(cands))
	copy(sorted, cands)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].dist < sorted[j].dist })

	selected := make([]distItem, 0, maxM)
	discarded := make([]distItem, 0, len(sorted))

	for _, e := range sorted {
		if len(selected) == maxM {
			break
		}
		eVec := g.nodes[e.nodeIdx].vec
		good := true
		for _, r := range selected {
			if CosineDistance(eVec, g.nodes[r.nodeIdx].vec) < e.dist {
				good = false
				break
			}
		}
		if good {
			selected = append(selected, e)
		} else {
			discarded = append(discarded, e)
		}
	}

	// Backfill remaining slots from closest discarded candidates so border nodes keep full degree.
	for _, d := range discarded {
		if len(selected) == maxM {
			break
		}
		selected = append(selected, d)
	}

	return selected
}

func (g *Graph) connectReverse(nbIdx, newIdx uint32, layer, mMax int) {
	friends := g.nodes[nbIdx].friends[layer]
	for _, existing := range friends {
		if existing == newIdx {
			return
		}
	}

	if len(friends) < mMax {
		g.nodes[nbIdx].friends[layer] = append(friends, newIdx)
		return
	}

	nbVec := g.nodes[nbIdx].vec
	pool := make([]distItem, 0, len(friends)+1)
	for _, fIdx := range friends {
		pool = append(pool, distItem{
			nodeIdx: fIdx,
			dist:    CosineDistance(nbVec, g.nodes[fIdx].vec),
		})
	}
	pool = append(pool, distItem{
		nodeIdx: newIdx,
		dist:    CosineDistance(nbVec, g.nodes[newIdx].vec),
	})

	pruned := g.selectNeighborsHeuristic(nbVec, pool, mMax)
	updated := make([]uint32, len(pruned))
	for i, p := range pruned {
		updated[i] = p.nodeIdx
	}
	g.nodes[nbIdx].friends[layer] = updated
}

// NodeSnapshot stores one HNSW node's persisted data for Milestone 6 binary serialization.
type NodeSnapshot struct {
	ID      model.ChunkID
	Vec     []float32
	Level   int
	Friends [][]uint32
}

// Snapshot holds the complete serializable state of Graph.
type Snapshot struct {
	Cfg            Config
	Dim            int
	Nodes          []NodeSnapshot
	TombstoneWords []uint64
	DeletedCount   int
	EntryPoint     int32
	MaxLevel       int
}

// ExportSnapshot exports an isolated deep copy of the graph structure for binary persistence.
func (g *Graph) ExportSnapshot() Snapshot {
	nodes := make([]NodeSnapshot, len(g.nodes))
	for i, nd := range g.nodes {
		vecCopy := make([]float32, len(nd.vec))
		copy(vecCopy, nd.vec)

		friendsCopy := make([][]uint32, len(nd.friends))
		for l, lf := range nd.friends {
			if len(lf) > 0 {
				fc := make([]uint32, len(lf))
				copy(fc, lf)
				friendsCopy[l] = fc
			}
		}

		nodes[i] = NodeSnapshot{
			ID:      nd.id,
			Vec:     vecCopy,
			Level:   nd.level,
			Friends: friendsCopy,
		}
	}
	words := make([]uint64, len(g.tombstones.words))
	copy(words, g.tombstones.words)

	return Snapshot{
		Cfg:            g.cfg,
		Dim:            g.dim,
		Nodes:          nodes,
		TombstoneWords: words,
		DeletedCount:   g.deletedCount,
		EntryPoint:     g.entryPoint,
		MaxLevel:       g.maxLevel,
	}
}

// LoadSnapshot reconstructs a live Graph from persisted binary snapshot data.
func LoadSnapshot(s Snapshot) *Graph {
	g := NewGraph(s.Cfg)
	g.dim = s.Dim
	g.entryPoint = s.EntryPoint
	g.maxLevel = s.MaxLevel
	g.deletedCount = s.DeletedCount
	g.tombstones = bitset{words: s.TombstoneWords}
	g.nodes = make([]node, len(s.Nodes))

	for i, sn := range s.Nodes {
		g.nodes[i] = node{
			id:      sn.ID,
			vec:     sn.Vec,
			level:   sn.Level,
			friends: sn.Friends,
		}
		if !g.tombstones.test(uint32(i)) {
			g.idToIdx[sn.ID] = uint32(i)
		}
	}
	return g
}
