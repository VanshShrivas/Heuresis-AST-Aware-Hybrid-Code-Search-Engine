package hnsw

// bitset packs boolean flags (such as tombstones or visited node markers)
// into 64-bit integer words (1 bit per node index).
// Saves a huge space and speeds up the checks
type bitset struct {
	words []uint64
}

func newBitset(numBits int) bitset {
	if numBits <= 0 {
		return bitset{}
	}
	return bitset{words: make([]uint64, (numBits+63)>>6)}
}

func (b *bitset) reset(numBits int) {
	need := (numBits + 63) >> 6
	if need <= 0 {
		return
	}
	if cap(b.words) < need {
		b.words = make([]uint64, need)
		return
	}
	b.words = b.words[:need]
	clear(b.words)
}

func (b *bitset) ensureBit(idx uint32) {
	wordIdx := int(idx >> 6)
	if wordIdx >= len(b.words) {
		grown := make([]uint64, wordIdx+1)
		copy(grown, b.words)
		b.words = grown
	}
}

// Turns node idx's bit ON
func (b *bitset) set(idx uint32) {
	b.ensureBit(idx)
	b.words[idx>>6] |= 1 << (idx & 63)
}

// Returns true if node idx's bit is 1, false if 0 (or out of range).
func (b *bitset) test(idx uint32) bool {
	wordIdx := int(idx >> 6)
	if wordIdx >= len(b.words) {
		return false
	}
	return (b.words[wordIdx] & (1 << (idx & 63))) != 0
}
