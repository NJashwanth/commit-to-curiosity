package edwards

// TorsionPoints returns the eight points of the torsion subgroup as
// T[i] = i * T1, where T1 has order 8. T1 is found, not hard-coded: take
// the multiples of y = 2, 3, ... that are points, multiply each by L to
// kill its prime-order part, and keep the first result whose order is 8.
func TorsionPoints() [8]Point {
	var t1 Point
	for y := byte(2); ; y++ {
		var enc [32]byte
		enc[0] = y
		var p Point
		if _, err := p.SetBytes(enc[:], Strict); err != nil {
			continue
		}
		// q = L*p = (L-1)*p + p.
		var q Point
		q.Add(mulLMinus1(&p), &p)
		var q4 Point
		q4.Double(&q)
		q4.Double(&q4)
		if q4.IsIdentity() == 0 {
			t1 = q
			break
		}
	}
	var out [8]Point
	out[0] = Identity()
	for i := 1; i < 8; i++ {
		out[i].Add(&out[i-1], &t1)
	}
	return out
}

// NonCanonicalIdentity returns y = p + 1 = 2^255 - 18, an encoding of the
// identity that only lenient decoders accept.
func NonCanonicalIdentity() [32]byte {
	var b [32]byte
	b[0] = 0xee
	for i := 1; i < 31; i++ {
		b[i] = 0xff
	}
	b[31] = 0x7f
	return b
}
