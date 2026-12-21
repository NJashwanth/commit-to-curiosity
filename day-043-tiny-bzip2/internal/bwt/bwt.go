package bwt

// Period returns the smallest p that divides len(s) with s equal to its
// rotation by p (len(s) itself if there is none), using the KMP failure
// function.
func Period(s []byte) int {
	n := len(s)
	if n == 0 {
		return 0
	}
	fail := make([]int32, n)
	k := int32(0)
	for i := 1; i < n; i++ {
		for k > 0 && s[i] != s[k] {
			k = fail[k-1]
		}
		if s[i] == s[k] {
			k++
		}
		fail[i] = k
	}
	p := n - int(fail[n-1])
	if n%p == 0 {
		return p
	}
	return n
}

// Rotations returns ptr, the start positions of the cyclic rotations of
// block in sorted order, and origPtr, the index in ptr where rotation 0 sits.
//
// Rotations are compared as cyclic strings. Equal rotations only exist when
// the block is a repetition of a shorter root; bzip2 then puts rotation 0 last
// among its equals (its sort leaves equal rotations in descending order of
// position), and so does this. The root's rotations are distinct, so they are
// sorted as suffixes of root+root, where comparing the first len(root)
// characters always decides.
func Rotations(block []byte) (ptr []int32, origPtr int) {
	n := len(block)
	if n == 0 {
		return nil, 0
	}
	p := Period(block)
	root := block[:p]
	rr := make([]byte, 2*p)
	copy(rr, root)
	copy(rr[p:], root)
	sa := SuffixArray(rr)
	reps := n / p
	ptr = make([]int32, 0, n)
	for _, s := range sa {
		if int(s) >= p {
			continue
		}
		if s == 0 {
			origPtr = len(ptr) + reps - 1
		}
		for r := reps - 1; r >= 0; r-- {
			ptr = append(ptr, s+int32(r*p))
		}
	}
	return ptr, origPtr
}

// BzipOrder sorts rotations the way bzip2's output needs: SA-IS through the
// primitive root for ordinary blocks, where the order is unique, and bzip2's
// own fallback sort for periodic blocks, where only bzip2's tie order gives
// its origPtr.
func BzipOrder(block []byte) ([]int32, int) {
	if len(block) > 0 && Period(block) < len(block) {
		return FallbackSort(block)
	}
	return Rotations(block)
}

// Transform returns the last column of the sorted rotation matrix and the
// row of the original block, in bzip2's order.
func Transform(block []byte) ([]byte, int) {
	ptr, orig := BzipOrder(block)
	n := len(block)
	out := make([]byte, n)
	for i, s := range ptr {
		j := int(s) - 1
		if j < 0 {
			j += n
		}
		out[i] = block[j]
	}
	return out, orig
}

// Inverse undoes Transform.
func Inverse(last []byte, origPtr int) []byte {
	n := len(last)
	if n == 0 {
		return nil
	}
	var count [257]int
	for _, b := range last {
		count[int(b)+1]++
	}
	for i := 1; i < 257; i++ {
		count[i] += count[i-1]
	}
	next := make([]int32, n)
	for i, b := range last {
		next[count[b]] = int32(i)
		count[b]++
	}
	out := make([]byte, n)
	p := next[origPtr]
	for i := 0; i < n; i++ {
		out[i] = last[p]
		p = next[p]
	}
	return out
}
