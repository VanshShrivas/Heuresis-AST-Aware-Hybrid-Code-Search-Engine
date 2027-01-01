package eval

import (
	"math/rand"
	"runtime"
	"sort"
	"time"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/embed"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

// HNSWProfileConfig tunes synthetic HNSW recall, latency, and heap profiling.
type HNSWProfileConfig struct {
	NumVectors     int
	Dim            int
	Clusters       int
	NumQueries     int
	EfSearchValues []int
	Seed           int64
}

func (c HNSWProfileConfig) normalized() HNSWProfileConfig {
	if c.NumVectors <= 0 {
		c.NumVectors = 5000
	}
	if c.Dim <= 0 {
		c.Dim = 256
	}
	if c.Clusters <= 0 {
		c.Clusters = 25
	}
	if c.NumQueries <= 0 {
		c.NumQueries = 100
	}
	if len(c.EfSearchValues) == 0 {
		c.EfSearchValues = []int{16, 32, 64, 128}
	}
	if c.Seed == 0 {
		c.Seed = 1337
	}
	return c
}

// HNSWEfPoint holds recall, latency, and speedup for a single efSearch operating point.
type HNSWEfPoint struct {
	EfSearch            int            `json:"ef_search"`
	RecallAt5           float64        `json:"recall_at_5"`
	RecallAt10          float64        `json:"recall_at_10"`
	Latency             LatencySummary `json:"latency"`
	SpeedupVsBruteForce float64        `json:"speedup_vs_brute_force"`
}

// HNSWProfileReport summarizes HNSW build throughput, heap usage, and recall-latency tradeoffs.
type HNSWProfileReport struct {
	NumVectors      int            `json:"num_vectors"`
	Dim             int            `json:"dim"`
	NumQueries      int            `json:"num_queries"`
	BuildMs         float64        `json:"build_ms"`
	BuildVecsPerSec float64        `json:"build_vecs_per_sec"`
	HeapBytes       uint64         `json:"heap_bytes"`
	BytesPerVector  float64        `json:"bytes_per_vector"`
	BruteForce      LatencySummary `json:"brute_force_latency"`
	Points          []HNSWEfPoint  `json:"points"`
}

// ProfileHNSW builds a synthetic clustered HNSW graph, measures live heap overhead,
// and compares HNSW recall and latency against exact brute-force search across efSearch values.
func ProfileHNSW(cfg HNSWProfileConfig) HNSWProfileReport {
	cfg = cfg.normalized()
	rng := rand.New(rand.NewSource(cfg.Seed))

	vecs := makeClusteredUnitVectors(rng, cfg.NumVectors, cfg.Dim, cfg.Clusters)
	queries := make([][]float32, cfg.NumQueries)
	for i := range queries {
		queries[i] = makeRandomUnitVector(rng, cfg.Dim)
	}

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)

	buildStart := time.Now()
	g := hnsw.NewGraph(hnsw.Config{
		M:              hnsw.DefaultM,
		EfConstruction: hnsw.DefaultEfConstruction,
		EfSearch:       hnsw.DefaultEfSearch,
		Seed:           cfg.Seed,
	})
	for i, v := range vecs {
		_ = g.Insert(model.ChunkID(i+1), v)
	}
	buildElapsed := time.Since(buildStart)

	runtime.GC()
	runtime.ReadMemStats(&after)
	var heapDelta uint64
	if after.HeapAlloc > before.HeapAlloc {
		heapDelta = after.HeapAlloc - before.HeapAlloc
	}

	exactTop10 := make([][]model.ChunkID, cfg.NumQueries)
	bfLatencies := make([]time.Duration, cfg.NumQueries)
	for i, q := range queries {
		t0 := time.Now()
		exactTop10[i] = bruteForceTopK(vecs, q, 10)
		bfLatencies[i] = time.Since(t0)
	}
	bfSummary := SummarizeLatencies(bfLatencies)

	points := make([]HNSWEfPoint, 0, len(cfg.EfSearchValues))
	for _, ef := range cfg.EfSearchValues {
		latencies := make([]time.Duration, cfg.NumQueries)
		var hits5, hits10 int

		for qi, q := range queries {
			t0 := time.Now()
			got := g.Search(q, 10, ef)
			latencies[qi] = time.Since(t0)

			exact5 := make(map[model.ChunkID]struct{}, 5)
			for k := 0; k < min(5, len(exactTop10[qi])); k++ {
				exact5[exactTop10[qi][k]] = struct{}{}
			}
			exact10 := make(map[model.ChunkID]struct{}, 10)
			for _, id := range exactTop10[qi] {
				exact10[id] = struct{}{}
			}

			for rank, h := range got {
				if rank < 5 {
					if _, ok := exact5[h.DocID]; ok {
						hits5++
					}
				}
				if _, ok := exact10[h.DocID]; ok {
					hits10++
				}
			}
		}

		latSummary := SummarizeLatencies(latencies)
		speedup := 0.0
		if latSummary.MeanMs > 0 {
			speedup = bfSummary.MeanMs / latSummary.MeanMs
		}
		denom5 := float64(cfg.NumQueries * min(5, cfg.NumVectors))
		denom10 := float64(cfg.NumQueries * min(10, cfg.NumVectors))
		points = append(points, HNSWEfPoint{
			EfSearch:            ef,
			RecallAt5:           float64(hits5) / denom5,
			RecallAt10:          float64(hits10) / denom10,
			Latency:             latSummary,
			SpeedupVsBruteForce: speedup,
		})
	}

	runtime.KeepAlive(g)

	buildMs := float64(buildElapsed.Nanoseconds()) / 1e6
	vecsPerSec := 0.0
	if buildElapsed > 0 {
		vecsPerSec = float64(cfg.NumVectors) / buildElapsed.Seconds()
	}

	return HNSWProfileReport{
		NumVectors:      cfg.NumVectors,
		Dim:             cfg.Dim,
		NumQueries:      cfg.NumQueries,
		BuildMs:         buildMs,
		BuildVecsPerSec: vecsPerSec,
		HeapBytes:       heapDelta,
		BytesPerVector:  float64(heapDelta) / float64(cfg.NumVectors),
		BruteForce:      bfSummary,
		Points:          points,
	}
}

func makeClusteredUnitVectors(rng *rand.Rand, n, dim, clusters int) [][]float32 {
	centers := make([][]float32, clusters)
	for c := 0; c < clusters; c++ {
		centers[c] = makeRandomUnitVector(rng, dim)
	}
	out := make([][]float32, n)
	for i := 0; i < n; i++ {
		base := centers[i%clusters]
		v := make([]float32, dim)
		for d := 0; d < dim; d++ {
			v[d] = base[d] + float32(rng.NormFloat64()*0.35)
		}
		embed.NormalizeL2(v)
		out[i] = v
	}
	return out
}

func makeRandomUnitVector(rng *rand.Rand, dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	embed.NormalizeL2(v)
	return v
}

func bruteForceTopK(vecs [][]float32, query []float32, k int) []model.ChunkID {
	type scored struct {
		id  model.ChunkID
		sim float32
	}
	list := make([]scored, len(vecs))
	for i, v := range vecs {
		list[i] = scored{id: model.ChunkID(i + 1), sim: hnsw.DotProduct(query, v)}
	}
	sort.Slice(list, func(i, j int) bool { return list[i].sim > list[j].sim })
	if len(list) > k {
		list = list[:k]
	}
	out := make([]model.ChunkID, len(list))
	for i, item := range list {
		out[i] = item.id
	}
	return out
}
