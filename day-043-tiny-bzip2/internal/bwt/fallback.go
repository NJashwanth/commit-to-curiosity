package bwt

// FallbackSort is a port of fallbackSort from bzip2 1.0.8's blocksort.c: a
// one-character radix sort followed by Manber-Myers style doubling, where each
// round sorts every unfinished bucket by the bucket of the rotation H places
// later with a three-way quicksort whose pivot choice follows a tiny linear
// congruential generator. bzip2 uses it for blocks under 10,000 bytes and when
// its main sort runs out of budget, which periodic blocks always do.
//
// The result is a valid rotation order like Rotations. The only thing that
// can differ is the order of equal rotations, which in bzip2 falls out of the
// quicksort's swaps; reproducing those swaps exactly is the only way to get
// the same origPtr, and so the same file, for a periodic block.
func FallbackSort(block []byte) (ptr []int32, origPtr int) {
	n := len(block)
	if n == 0 {
		return nil, 0
	}
	fmap := make([]int32, n)
	eclass := make([]int32, n)
	bh := make([]bool, n+64)
	var ftab [257]int32
	for _, b := range block {
		ftab[b]++
	}
	for i := 1; i < 257; i++ {
		ftab[i] += ftab[i-1]
	}
	// Positions go into their byte's bucket from the end backwards, so equal
	// bytes start in descending position order.
	for i := 0; i < n; i++ {
		j := block[i]
		ftab[j]--
		fmap[ftab[j]] = int32(i)
	}
	for i := 0; i < 256; i++ {
		bh[ftab[i]] = true
	}
	for i := 0; i < 32; i++ {
		bh[n+2*i] = true
		bh[n+2*i+1] = false
	}
	for h := 1; ; h *= 2 {
		j := int32(0)
		for i := 0; i < n; i++ {
			if bh[i] {
				j = int32(i)
			}
			k := int(fmap[i]) - h
			if k < 0 {
				k += n
			}
			eclass[k] = j
		}
		notDone := 0
		r := -1
		for {
			k := r + 1
			for bh[k] {
				k++
			}
			l := k - 1
			if l >= n {
				break
			}
			for !bh[k] {
				k++
			}
			r = k - 1
			if r >= n {
				break
			}
			if r > l {
				notDone += r - l + 1
				fallbackQSort3(fmap, eclass, l, r)
				cc := int32(-1)
				for i := l; i <= r; i++ {
					cc1 := eclass[fmap[i]]
					if cc != cc1 {
						bh[i] = true
						cc = cc1
					}
				}
			}
		}
		if h*2 > n || notDone == 0 {
			break
		}
	}
	for i, p := range fmap {
		if p == 0 {
			origPtr = i
		}
	}
	return fmap, origPtr
}

func fallbackSimpleSort(fmap, eclass []int32, lo, hi int) {
	if lo == hi {
		return
	}
	if hi-lo > 3 {
		for i := hi - 4; i >= lo; i-- {
			tmp := fmap[i]
			ec := eclass[tmp]
			j := i + 4
			for ; j <= hi && ec > eclass[fmap[j]]; j += 4 {
				fmap[j-4] = fmap[j]
			}
			fmap[j-4] = tmp
		}
	}
	for i := hi - 1; i >= lo; i-- {
		tmp := fmap[i]
		ec := eclass[tmp]
		j := i + 1
		for ; j <= hi && ec > eclass[fmap[j]]; j++ {
			fmap[j-1] = fmap[j]
		}
		fmap[j-1] = tmp
	}
}

func fallbackQSort3(fmap, eclass []int32, loSt, hiSt int) {
	type span struct{ lo, hi int }
	stack := []span{{loSt, hiSt}}
	r := uint32(0)
	swap := func(a, b int) { fmap[a], fmap[b] = fmap[b], fmap[a] }
	vswap := func(p1, p2, n int) {
		for ; n > 0; n-- {
			swap(p1, p2)
			p1++
			p2++
		}
	}
	for len(stack) > 0 {
		s := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		lo, hi := s.lo, s.hi
		if hi-lo < 10 {
			fallbackSimpleSort(fmap, eclass, lo, hi)
			continue
		}
		r = (r*7621 + 1) % 32768
		var med int32
		switch r % 3 {
		case 0:
			med = eclass[fmap[lo]]
		case 1:
			med = eclass[fmap[(lo+hi)>>1]]
		default:
			med = eclass[fmap[hi]]
		}
		unLo, ltLo := lo, lo
		unHi, gtHi := hi, hi
		for {
			for unLo <= unHi {
				n := eclass[fmap[unLo]] - med
				if n == 0 {
					swap(unLo, ltLo)
					ltLo++
					unLo++
					continue
				}
				if n > 0 {
					break
				}
				unLo++
			}
			for unLo <= unHi {
				n := eclass[fmap[unHi]] - med
				if n == 0 {
					swap(unHi, gtHi)
					gtHi--
					unHi--
					continue
				}
				if n < 0 {
					break
				}
				unHi--
			}
			if unLo > unHi {
				break
			}
			swap(unLo, unHi)
			unLo++
			unHi--
		}
		if gtHi < ltLo {
			continue
		}
		n := min(ltLo-lo, unLo-ltLo)
		vswap(lo, unLo-n, n)
		m := min(hi-gtHi, gtHi-unHi)
		vswap(unLo, hi-m+1, m)
		n = lo + unLo - ltLo - 1
		m = hi - (gtHi - unHi) + 1
		if n-lo > hi-m {
			stack = append(stack, span{lo, n}, span{m, hi})
		} else {
			stack = append(stack, span{m, hi}, span{lo, n})
		}
	}
}
