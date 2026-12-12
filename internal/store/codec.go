package store

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"

	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/bm25"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/hnsw"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/model"
	"github.com/VanshShrivas/Heuresis-AST-Aware-Hybrid-Code-Search-Engine/internal/search"
)

const (
	magicHeader               = "HEUR"
	formatVersion      uint32 = 1
	maxStringBytes     uint32 = 32 << 20
	maxCollectionItems uint32 = 5_000_000
	maxVectorDim       uint32 = 16_384
	maxHNSWLayers      uint32 = 64
)

var (
	ErrInvalidMagic       = errors.New("invalid heuresis index file header")
	ErrUnsupportedVersion = errors.New("unsupported heuresis index format version")
	ErrCorruptIndex       = errors.New("corrupt heuresis index file")
)

type binWriter struct {
	w       io.Writer
	scratch [8]byte
	err     error
}

func (bw *binWriter) writeBytes(b []byte) {
	if bw.err != nil {
		return
	}
	_, bw.err = bw.w.Write(b)
}

func (bw *binWriter) writeUint8(v uint8) {
	if bw.err != nil {
		return
	}
	bw.scratch[0] = v
	_, bw.err = bw.w.Write(bw.scratch[:1])
}

func (bw *binWriter) writeUint32(v uint32) {
	if bw.err != nil {
		return
	}
	binary.LittleEndian.PutUint32(bw.scratch[:4], v)
	_, bw.err = bw.w.Write(bw.scratch[:4])
}

func (bw *binWriter) writeInt32(v int32) { bw.writeUint32(uint32(v)) }

func (bw *binWriter) writeUint64(v uint64) {
	if bw.err != nil {
		return
	}
	binary.LittleEndian.PutUint64(bw.scratch[:8], v)
	_, bw.err = bw.w.Write(bw.scratch[:8])
}

func (bw *binWriter) writeInt64(v int64) { bw.writeUint64(uint64(v)) }

func (bw *binWriter) writeFloat32(v float32) { bw.writeUint32(math.Float32bits(v)) }
func (bw *binWriter) writeFloat64(v float64) { bw.writeUint64(math.Float64bits(v)) }

func (bw *binWriter) writeString(s string) {
	bw.writeUint32(uint32(len(s)))
	if len(s) > 0 {
		bw.writeBytes([]byte(s))
	}
}

type binReader struct {
	r       io.Reader
	scratch [8]byte
	err     error
}

func (br *binReader) readFull(dst []byte) {
	if br.err != nil {
		return
	}
	_, br.err = io.ReadFull(br.r, dst)
}

func (br *binReader) readUint8() uint8 {
	br.readFull(br.scratch[:1])
	return br.scratch[0]
}

func (br *binReader) readUint32() uint32 {
	br.readFull(br.scratch[:4])
	return binary.LittleEndian.Uint32(br.scratch[:4])
}

func (br *binReader) readInt32() int32 { return int32(br.readUint32()) }

func (br *binReader) readUint64() uint64 {
	br.readFull(br.scratch[:8])
	return binary.LittleEndian.Uint64(br.scratch[:8])
}

func (br *binReader) readInt64() int64 { return int64(br.readUint64()) }

func (br *binReader) readFloat32() float32 { return math.Float32frombits(br.readUint32()) }
func (br *binReader) readFloat64() float64 { return math.Float64frombits(br.readUint64()) }

func (br *binReader) readCount(limit uint32, field string) int {
	n := br.readUint32()
	if br.err != nil {
		return 0
	}
	if n > limit {
		br.err = fmt.Errorf("%w: %s length %d exceeds limit %d", ErrCorruptIndex, field, n, limit)
		return 0
	}
	return int(n)
}

func (br *binReader) readString() string {
	n := br.readCount(maxStringBytes, "string")
	if br.err != nil || n == 0 {
		return ""
	}
	buf := make([]byte, n)
	br.readFull(buf)
	if br.err != nil {
		return ""
	}
	return string(buf)
}

// encodeSnapshot writes the complete Engine snapshot into w in compact little-endian binary format
// followed by a 4-byte IEEE CRC32 checksum trailer.
func encodeSnapshot(w io.Writer, snap search.Snapshot) error {
	crc := crc32.NewIEEE()
	bw := &binWriter{w: io.MultiWriter(w, crc)}

	// Header
	bw.writeBytes([]byte(magicHeader))
	bw.writeUint32(formatVersion)
	bw.writeString(snap.WorkspacePath)
	bw.writeString(snap.EmbeddingModel)
	bw.writeUint32(uint32(snap.NextID))
	bw.writeInt64(snap.LastSyncUnix)

	// Section 1: Chunks
	bw.writeUint32(uint32(len(snap.Chunks)))
	for _, ch := range snap.Chunks {
		bw.writeUint32(uint32(ch.ID))
		bw.writeString(ch.FilePath)
		bw.writeString(ch.Language)
		bw.writeString(ch.SymbolName)
		bw.writeString(string(ch.SymbolKind))
		bw.writeString(ch.Signature)
		bw.writeString(ch.ParentSymbol)
		bw.writeInt32(int32(ch.StartLine))
		bw.writeInt32(int32(ch.EndLine))
		bw.writeString(ch.Code)
		bw.writeBytes(ch.ContentHash[:])
		if ch.Deleted {
			bw.writeUint8(1)
		} else {
			bw.writeUint8(0)
		}
	}

	// Section 2: BM25
	bw.writeFloat64(snap.BM25.TotalLen)
	bw.writeUint32(uint32(snap.BM25.ActiveDocs))

	bw.writeUint32(uint32(len(snap.BM25.DocLen)))
	for id, dl := range snap.BM25.DocLen {
		bw.writeUint32(uint32(id))
		bw.writeFloat64(dl)
	}

	bw.writeUint32(uint32(len(snap.BM25.Tombstones)))
	for id := range snap.BM25.Tombstones {
		bw.writeUint32(uint32(id))
	}

	bw.writeUint32(uint32(len(snap.BM25.Postings)))
	for term, list := range snap.BM25.Postings {
		bw.writeString(term)
		bw.writeUint32(uint32(len(list)))
		for _, p := range list {
			bw.writeUint32(uint32(p.DocID))
			bw.writeFloat64(p.TermFreq)
		}
	}

	// Section 3: HNSW
	bw.writeInt32(int32(snap.HNSW.Cfg.M))
	bw.writeInt32(int32(snap.HNSW.Cfg.EfConstruction))
	bw.writeInt32(int32(snap.HNSW.Cfg.EfSearch))
	bw.writeInt64(snap.HNSW.Cfg.Seed)
	bw.writeInt32(int32(snap.HNSW.Dim))
	bw.writeInt32(snap.HNSW.EntryPoint)
	bw.writeInt32(int32(snap.HNSW.MaxLevel))
	bw.writeInt32(int32(snap.HNSW.DeletedCount))

	bw.writeUint32(uint32(len(snap.HNSW.TombstoneWords)))
	for _, word := range snap.HNSW.TombstoneWords {
		bw.writeUint64(word)
	}

	bw.writeUint32(uint32(len(snap.HNSW.Nodes)))
	for _, nd := range snap.HNSW.Nodes {
		bw.writeUint32(uint32(nd.ID))
		bw.writeInt32(int32(nd.Level))
		bw.writeUint32(uint32(len(nd.Vec)))
		for _, v := range nd.Vec {
			bw.writeFloat32(v)
		}
		bw.writeUint32(uint32(len(nd.Friends)))
		for _, layerFriends := range nd.Friends {
			bw.writeUint32(uint32(len(layerFriends)))
			for _, fIdx := range layerFriends {
				bw.writeUint32(fIdx)
			}
		}
	}

	if bw.err != nil {
		return bw.err
	}
	var trailer [4]byte
	binary.LittleEndian.PutUint32(trailer[:], crc.Sum32())
	_, err := w.Write(trailer[:])
	return err
}

// decodeSnapshot reads a binary Engine snapshot from r, validating magic header, version,
// sanity bounds on decoded slice sizes, and the trailing CRC32 checksum.
func decodeSnapshot(r io.Reader) (search.Snapshot, error) {
	crc := crc32.NewIEEE()
	br := &binReader{r: io.TeeReader(r, crc)}

	var magic [4]byte
	br.readFull(magic[:])
	if br.err != nil {
		return search.Snapshot{}, fmt.Errorf("read header: %w", br.err)
	}
	if string(magic[:]) != magicHeader {
		return search.Snapshot{}, ErrInvalidMagic
	}

	ver := br.readUint32()
	if br.err != nil {
		return search.Snapshot{}, fmt.Errorf("read version: %w", br.err)
	}
	if ver != formatVersion {
		return search.Snapshot{}, fmt.Errorf("%w: got %d, want %d", ErrUnsupportedVersion, ver, formatVersion)
	}

	var snap search.Snapshot
	snap.WorkspacePath = br.readString()
	snap.EmbeddingModel = br.readString()
	snap.NextID = model.ChunkID(br.readUint32())
	snap.LastSyncUnix = br.readInt64()

	// Section 1: Chunks
	chunkCount := br.readCount(maxCollectionItems, "chunks")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.Chunks = make([]model.Chunk, chunkCount)
	for i := 0; i < chunkCount; i++ {
		var ch model.Chunk
		ch.ID = model.ChunkID(br.readUint32())
		ch.FilePath = br.readString()
		ch.Language = br.readString()
		ch.SymbolName = br.readString()
		ch.SymbolKind = model.SymbolKind(br.readString())
		ch.Signature = br.readString()
		ch.ParentSymbol = br.readString()
		ch.StartLine = int(br.readInt32())
		ch.EndLine = int(br.readInt32())
		ch.Code = br.readString()
		br.readFull(ch.ContentHash[:])
		ch.Deleted = br.readUint8() != 0
		if br.err != nil {
			return search.Snapshot{}, fmt.Errorf("read chunk %d: %w", i, br.err)
		}
		snap.Chunks[i] = ch
	}

	// Section 2: BM25
	snap.BM25.TotalLen = br.readFloat64()
	snap.BM25.ActiveDocs = int(br.readUint32())

	docLenCount := br.readCount(maxCollectionItems, "bm25 docLen")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.BM25.DocLen = make(map[model.ChunkID]float64, docLenCount)
	for i := 0; i < docLenCount; i++ {
		id := model.ChunkID(br.readUint32())
		dl := br.readFloat64()
		snap.BM25.DocLen[id] = dl
	}

	tombCount := br.readCount(maxCollectionItems, "bm25 tombstones")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.BM25.Tombstones = make(map[model.ChunkID]struct{}, tombCount)
	for i := 0; i < tombCount; i++ {
		snap.BM25.Tombstones[model.ChunkID(br.readUint32())] = struct{}{}
	}

	termCount := br.readCount(maxCollectionItems, "bm25 terms")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.BM25.Postings = make(map[string][]bm25.Posting, termCount)
	for i := 0; i < termCount; i++ {
		term := br.readString()
		pCount := br.readCount(maxCollectionItems, "bm25 postings")
		if br.err != nil {
			return search.Snapshot{}, fmt.Errorf("read bm25 term %d: %w", i, br.err)
		}
		list := make([]bm25.Posting, pCount)
		for j := 0; j < pCount; j++ {
			list[j] = bm25.Posting{
				DocID:    model.ChunkID(br.readUint32()),
				TermFreq: br.readFloat64(),
			}
		}
		snap.BM25.Postings[term] = list
	}

	// Section 3: HNSW
	snap.HNSW.Cfg = hnsw.Config{
		M:              int(br.readInt32()),
		EfConstruction: int(br.readInt32()),
		EfSearch:       int(br.readInt32()),
		Seed:           br.readInt64(),
	}
	snap.HNSW.Dim = int(br.readInt32())
	snap.HNSW.EntryPoint = br.readInt32()
	snap.HNSW.MaxLevel = int(br.readInt32())
	snap.HNSW.DeletedCount = int(br.readInt32())

	wordCount := br.readCount(maxCollectionItems, "hnsw tombstones")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.HNSW.TombstoneWords = make([]uint64, wordCount)
	for i := 0; i < wordCount; i++ {
		snap.HNSW.TombstoneWords[i] = br.readUint64()
	}

	nodeCount := br.readCount(maxCollectionItems, "hnsw nodes")
	if br.err != nil {
		return search.Snapshot{}, br.err
	}
	snap.HNSW.Nodes = make([]hnsw.NodeSnapshot, nodeCount)
	for i := 0; i < nodeCount; i++ {
		var nd hnsw.NodeSnapshot
		nd.ID = model.ChunkID(br.readUint32())
		nd.Level = int(br.readInt32())
		vecLen := br.readCount(maxVectorDim, "hnsw vector")
		if br.err != nil {
			return search.Snapshot{}, fmt.Errorf("read hnsw node %d: %w", i, br.err)
		}
		nd.Vec = make([]float32, vecLen)
		for j := 0; j < vecLen; j++ {
			nd.Vec[j] = br.readFloat32()
		}
		layerCount := br.readCount(maxHNSWLayers, "hnsw layers")
		if br.err != nil {
			return search.Snapshot{}, fmt.Errorf("read hnsw node %d layers: %w", i, br.err)
		}
		nd.Friends = make([][]uint32, layerCount)
		for l := 0; l < layerCount; l++ {
			fCount := br.readCount(maxVectorDim, "hnsw friends")
			if br.err != nil {
				return search.Snapshot{}, fmt.Errorf("read hnsw node %d layer %d: %w", i, l, br.err)
			}
			friends := make([]uint32, fCount)
			for f := 0; f < fCount; f++ {
				friends[f] = br.readUint32()
			}
			nd.Friends[l] = friends
		}
		snap.HNSW.Nodes[i] = nd
	}

	if br.err != nil {
		return search.Snapshot{}, br.err
	}

	expectedCRC := crc.Sum32()
	var trailer [4]byte
	if _, err := io.ReadFull(r, trailer[:]); err != nil {
		return search.Snapshot{}, fmt.Errorf("%w: missing crc32 trailer: %v", ErrCorruptIndex, err)
	}
	actualCRC := binary.LittleEndian.Uint32(trailer[:])
	if actualCRC != expectedCRC {
		return search.Snapshot{}, fmt.Errorf("%w: crc32 mismatch (got %#x, want %#x)", ErrCorruptIndex, actualCRC, expectedCRC)
	}
	return snap, nil
}
