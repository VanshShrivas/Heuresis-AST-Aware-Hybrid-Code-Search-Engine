package hnsw

// DotProduct computes the inner product of two equal-length float32 slices.
// Using 4 independent accumulators breaks CPU floating-point dependency chains.
func DotProduct(a, b []float32) float32 {
	n := min(len(a), len(b))

	var s0, s1, s2, s3 float32
	i := 0
	limit := n - 3
	for ; i < limit; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}

	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// CosineDistance returns 1 - dot(a, b) for L2-normalized unit vectors.
// Smaller values mean closer vectors (0 = identical direction, 2 = opposite).
func CosineDistance(a, b []float32) float32 {
	d := 1.0 - DotProduct(a, b)
	return max(0.0, d)
}
