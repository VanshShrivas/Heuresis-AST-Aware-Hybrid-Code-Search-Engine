package bm25

import (
	"math"
	"sort"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
)

const (
	DefaultK1 = 1.5
	DefaultB  = 0.75

	BoostCode     = 1.0
	BoostFilePath = 2.0
	BoostSymbol   = 3.0
)

// Posting pairs a chunk ID with its field-weighted term frequency.
type Posting struct {
	DocID    model.ChunkID
	TermFreq float64
}

// ScoredDoc is a single ranked match returned by Search.
type ScoredDoc struct {
	DocID model.ChunkID
	Score float64
}

// Index implements an in-memory Okapi BM25 inverted index with lazy tombstone deletions.
// Thread safety is managed at the search engine layer via sync.RWMutex.
type Index struct {
	k1 float64
	b  float64

	postings   map[string][]Posting
	docLen     map[model.ChunkID]float64
	tombstones map[model.ChunkID]struct{}
	totalLen   float64
	activeDocs int
}

// NewIndex returns an empty BM25 index configured with k1=1.5 and b=0.75.
func NewIndex() *Index {
	return &Index{
		k1:         DefaultK1,
		b:          DefaultB,
		postings:   make(map[string][]Posting),
		docLen:     make(map[model.ChunkID]float64),
		tombstones: make(map[model.ChunkID]struct{}),
	}
}

// Add indexes a chunk across body, file path, and symbol fields using field weights.
func (idx *Index) Add(chunk model.Chunk) {
	if _, exists := idx.docLen[chunk.ID]; exists {
		idx.removeDoc(chunk.ID)
	}

	tf := make(map[string]float64, 32)
	var length float64

	addField := func(text string, weight float64) {
		if text == "" {
			return
		}
		for _, tok := range Tokenize(text) {
			tf[tok] += weight
			length += weight
		}
	}

	addField(chunk.Code, BoostCode)
	addField(chunk.FilePath, BoostFilePath)
	addField(chunk.SymbolName, BoostSymbol)
	addField(chunk.ParentSymbol, BoostSymbol)

	if length == 0 {
		return
	}

	for term, freq := range tf {
		idx.postings[term] = append(idx.postings[term], Posting{
			DocID:    chunk.ID,
			TermFreq: freq,
		})
	}

	idx.docLen[chunk.ID] = length
	idx.totalLen += length
	idx.activeDocs++
}

// removeDoc strips an existing DocID completely when the same ID is re-inserted.
func (idx *Index) removeDoc(id model.ChunkID) {
	if _, dead := idx.tombstones[id]; dead {
		delete(idx.tombstones, id)
	} else if dl, ok := idx.docLen[id]; ok {
		idx.totalLen -= dl
		if idx.totalLen < 0 {
			idx.totalLen = 0
		}
		idx.activeDocs--
	}
	delete(idx.docLen, id)

	for term, list := range idx.postings {
		out := list[:0]
		for _, p := range list {
			if p.DocID != id {
				out = append(out, p)
			}
		}
		if len(out) == 0 {
			delete(idx.postings, term)
		} else {
			idx.postings[term] = out
		}
	}
}

// Delete marks id as a tombstone in O(1) without rewriting posting lists.
func (idx *Index) Delete(id model.ChunkID) {
	dl, exists := idx.docLen[id]
	if !exists {
		return
	}
	if _, alreadyDead := idx.tombstones[id]; alreadyDead {
		return
	}

	idx.tombstones[id] = struct{}{}
	idx.totalLen -= dl
	if idx.totalLen < 0 {
		idx.totalLen = 0
	}
	idx.activeDocs--
}

// Search ranks active chunks matching query using Okapi BM25 and returns up to topK hits.
func (idx *Index) Search(query string, topK int) []ScoredDoc {
	if topK <= 0 || idx.activeDocs == 0 {
		return nil
	}

	rawTerms := Tokenize(query)
	if len(rawTerms) == 0 {
		return nil
	}

	// Deduplicate query terms and strip conversational stopwords if non-stopwords remain.
	seen := make(map[string]struct{}, len(rawTerms))
	terms := make([]string, 0, len(rawTerms))
	filtered := make([]string, 0, len(rawTerms))
	for _, t := range rawTerms {
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		terms = append(terms, t)
		if _, stop := queryStopwords[t]; !stop {
			filtered = append(filtered, t)
		}
	}
	if len(filtered) > 0 {
		terms = filtered
	}

	avgDL := idx.totalLen / float64(idx.activeDocs)
	if avgDL <= 0 {
		avgDL = 1
	}
	nDocs := float64(idx.activeDocs)

	scores := make(map[model.ChunkID]float64)
	for _, term := range terms {
		list := idx.postings[term]
		if len(list) == 0 {
			continue
		}

		df := 0
		for _, p := range list {
			if _, dead := idx.tombstones[p.DocID]; !dead {
				df++
			}
		}
		if df == 0 {
			continue
		}

		// Lucene BM25 IDF variant: stays non-negative even when df > N/2 on small repos.
		idf := math.Log(1.0 + (nDocs-float64(df)+0.5)/(float64(df)+0.5))

		for _, p := range list {
			if _, dead := idx.tombstones[p.DocID]; dead {
				continue
			}
			dl := idx.docLen[p.DocID]
			tfNorm := (p.TermFreq * (idx.k1 + 1.0)) / (p.TermFreq + idx.k1*(1.0-idx.b+idx.b*(dl/avgDL)))
			scores[p.DocID] += idf * tfNorm
		}
	}

	if len(scores) == 0 {
		return nil
	}

	results := make([]ScoredDoc, 0, len(scores))
	for id, sc := range scores {
		results = append(results, ScoredDoc{DocID: id, Score: sc})
	}

	sort.Slice(results, func(i, j int) bool {
		if results[i].Score == results[j].Score {
			return results[i].DocID < results[j].DocID
		}
		return results[i].Score > results[j].Score
	})

	if len(results) > topK {
		results = results[:topK]
	}
	return results
}

// Compact physically strips tombstoned postings and document lengths, returning the purged count.
func (idx *Index) Compact() int {
	purged := len(idx.tombstones)
	if purged == 0 {
		return 0
	}

	for term, list := range idx.postings {
		kept := make([]Posting, 0, len(list))
		for _, p := range list {
			if _, dead := idx.tombstones[p.DocID]; !dead {
				kept = append(kept, p)
			}
		}
		if len(kept) == 0 {
			delete(idx.postings, term)
		} else {
			idx.postings[term] = kept
		}
	}

	for id := range idx.tombstones {
		delete(idx.docLen, id)
	}
	idx.tombstones = make(map[model.ChunkID]struct{})
	return purged
}

func (idx *Index) ActiveDocs() int     { return idx.activeDocs }
func (idx *Index) TombstoneCount() int { return len(idx.tombstones) }
func (idx *Index) TotalDocs() int      { return len(idx.docLen) }

func (idx *Index) TombstoneRatio() float64 {
	total := len(idx.docLen)
	if total == 0 {
		return 0
	}
	return float64(len(idx.tombstones)) / float64(total)
}

// Snapshot captures the serializable state of Index for binary persistence.
type Snapshot struct {
	Postings   map[string][]Posting
	DocLen     map[model.ChunkID]float64
	Tombstones map[model.ChunkID]struct{}
	TotalLen   float64
	ActiveDocs int
}

func (idx *Index) ExportSnapshot() Snapshot {
	postings := make(map[string][]Posting, len(idx.postings))
	for term, list := range idx.postings {
		copied := make([]Posting, len(list))
		copy(copied, list)
		postings[term] = copied
	}
	docLen := make(map[model.ChunkID]float64, len(idx.docLen))
	for id, dl := range idx.docLen {
		docLen[id] = dl
	}
	tombstones := make(map[model.ChunkID]struct{}, len(idx.tombstones))
	for id := range idx.tombstones {
		tombstones[id] = struct{}{}
	}
	return Snapshot{
		Postings:   postings,
		DocLen:     docLen,
		Tombstones: tombstones,
		TotalLen:   idx.totalLen,
		ActiveDocs: idx.activeDocs,
	}
}

func LoadSnapshot(s Snapshot) *Index {
	idx := NewIndex()
	if s.Postings != nil {
		idx.postings = s.Postings
	}
	if s.DocLen != nil {
		idx.docLen = s.DocLen
	}
	if s.Tombstones != nil {
		idx.tombstones = s.Tombstones
	}
	idx.totalLen = s.TotalLen
	idx.activeDocs = s.ActiveDocs
	return idx
}

var queryStopwords = map[string]struct{}{
	"the": {}, "and": {}, "for": {}, "with": {}, "from": {}, "into": {},
	"that": {}, "this": {}, "these": {}, "those": {}, "when": {}, "where": {},
	"what": {}, "which": {}, "how": {}, "why": {}, "who": {}, "does": {},
	"are": {}, "was": {}, "were": {}, "been": {}, "being": {}, "have": {},
	"has": {}, "had": {}, "not": {}, "but": {}, "or": {}, "to": {}, "in": {},
	"of": {}, "on": {}, "at": {}, "by": {}, "as": {}, "is": {}, "it": {},
	"its": {}, "an": {}, "be": {}, "do": {}, "so": {}, "if": {}, "no": {},
	"up": {}, "out": {}, "off": {}, "we": {}, "our": {}, "us": {}, "can": {},
	"will": {}, "would": {}, "should": {}, "could": {}, "without": {},
	"during": {}, "above": {}, "below": {}, "before": {}, "after": {},
	"while": {}, "until": {}, "about": {}, "between": {}, "through": {},
	"against": {}, "around": {}, "under": {}, "over": {}, "only": {},
	"just": {}, "also": {}, "very": {}, "too": {}, "many": {}, "more": {},
	"most": {}, "some": {}, "any": {}, "all": {}, "each": {}, "such": {},
	"than": {}, "then": {}, "them": {}, "they": {}, "their": {}, "there": {},
}
