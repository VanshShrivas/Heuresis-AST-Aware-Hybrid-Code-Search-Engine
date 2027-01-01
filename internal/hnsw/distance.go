package hnsw

// DotProduct computes the inner product of two float32 slices using 8-way unrolling
// with sub-slice bounds check elimination.
func DotProduct(a, b []float32) float32 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	a = a[:n:n]
	b = b[:n:n]

	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	i := 0
	for ; i <= n-8; i += 8 {
		aa := a[i : i+8 : i+8]
		bb := b[i : i+8 : i+8]
		s0 += aa[0] * bb[0]
		s1 += aa[1] * bb[1]
		s2 += aa[2] * bb[2]
		s3 += aa[3] * bb[3]
		s4 += aa[4] * bb[4]
		s5 += aa[5] * bb[5]
		s6 += aa[6] * bb[6]
		s7 += aa[7] * bb[7]
	}

	sum := ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// CosineDistance returns 1 - dot(a, b) for L2-normalized unit vectors.
func CosineDistance(a, b []float32) float32 {
	d := 1.0 - DotProduct(a, b)
	return max(0.0, d)
}
