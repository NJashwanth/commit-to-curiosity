// Package bwt sorts a block's cyclic rotations (the Burrows-Wheeler
// transform) and inverts it.
package bwt

// SuffixArray returns the suffix array of s using SA-IS (Nong, Zhang and Chan
// 2009), linear time. It works on bytes; the recursion works on int32 names.
func SuffixArray(s []byte) []int32 {
	n := len(s)
	t := make([]int32, n+1)
	for i, b := range s {
		t[i] = int32(b) + 1
	}
	t[n] = 0 // unique smallest sentinel
	sa := make([]int32, n+1)
	sais(t, sa, 257)
	return sa[1:] // drop the sentinel, which always sorts first
}

// sais fills sa with the suffix array of t, whose last element must be a
// unique 0 and whose values are below k.
func sais(t []int32, sa []int32, k int) {
	n := len(t)
	if n == 1 {
		sa[0] = 0
		return
	}
	// Classify: S-type if t[i] < t[i+1], or equal and t[i+1] is S.
	stype := make([]bool, n)
	stype[n-1] = true
	for i := n - 2; i >= 0; i-- {
		stype[i] = t[i] < t[i+1] || (t[i] == t[i+1] && stype[i+1])
	}
	isLMS := func(i int) bool { return i > 0 && stype[i] && !stype[i-1] }

	// Character counts are fixed, so count once and rebuild bucket heads or
	// tails from them.
	cnt := make([]int32, k)
	for _, c := range t {
		cnt[c]++
	}
	bkt := make([]int32, k)
	bucketEnds := func(end bool) {
		sum := int32(0)
		for i, c := range cnt {
			sum += c
			if end {
				bkt[i] = sum
			} else {
				bkt[i] = sum - c
			}
		}
	}
	induce := func() {
		bucketEnds(false)
		for i := 0; i < n; i++ {
			j := sa[i] - 1
			if sa[i] > 0 && !stype[j] {
				sa[bkt[t[j]]] = j
				bkt[t[j]]++
			}
		}
		bucketEnds(true)
		for i := n - 1; i >= 0; i-- {
			j := sa[i] - 1
			if sa[i] > 0 && stype[j] {
				bkt[t[j]]--
				sa[bkt[t[j]]] = j
			}
		}
	}

	// Step 1: place LMS suffixes at bucket ends, induce, then name LMS
	// substrings.
	for i := range sa {
		sa[i] = -1
	}
	bucketEnds(true)
	for i := 1; i < n; i++ {
		if isLMS(i) {
			bkt[t[i]]--
			sa[bkt[t[i]]] = int32(i)
		}
	}
	induce()

	n1 := 0
	for i := 0; i < n; i++ {
		if isLMS(int(sa[i])) {
			sa[n1] = sa[i]
			n1++
		}
	}
	for i := n1; i < n; i++ {
		sa[i] = -1
	}
	name, prev := int32(0), -1
	for i := 0; i < n1; i++ {
		pos := int(sa[i])
		diff := false
		if prev < 0 {
			diff = true
		} else {
			for d := 0; ; d++ {
				if t[pos+d] != t[prev+d] || stype[pos+d] != stype[prev+d] {
					diff = true
					break
				}
				if d > 0 && (isLMS(pos+d) || isLMS(prev+d)) {
					break
				}
			}
		}
		if diff {
			name++
			prev = pos
		}
		sa[n1+pos/2] = name - 1
	}
	j := n - 1
	for i := n - 1; i >= n1; i-- {
		if sa[i] >= 0 {
			sa[j] = sa[i]
			j--
		}
	}

	// Step 2: sort the reduced string, recursing if names are not unique.
	s1 := sa[n-n1:]
	sa1 := sa[:n1]
	if int(name) < n1 {
		sais(s1, sa1, int(name))
	} else {
		for i := 0; i < n1; i++ {
			sa1[s1[i]] = int32(i)
		}
	}

	// Step 3: induce the full order from the sorted LMS suffixes.
	j = 0
	for i := 1; i < n; i++ {
		if isLMS(i) {
			s1[j] = int32(i)
			j++
		}
	}
	for i := 0; i < n1; i++ {
		sa1[i] = s1[sa1[i]]
	}
	for i := n1; i < n; i++ {
		sa[i] = -1
	}
	bucketEnds(true)
	for i := n1 - 1; i >= 0; i-- {
		p := sa[i]
		sa[i] = -1
		bkt[t[p]]--
		sa[bkt[t[p]]] = p
	}
	induce()
}
