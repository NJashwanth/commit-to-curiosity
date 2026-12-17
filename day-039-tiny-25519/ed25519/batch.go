package ed25519

import (
	"crypto/rand"
	"io"

	"tiny25519/edwards"
	"tiny25519/scalar"
)

// VerifyBatch checks many signatures at once with the cofactored equation
//
//	8 * ( (sum z_i S_i) B - sum z_i R_i - sum (z_i k_i) A_i ) = 0
//
// for random 128-bit z_i. A forger who does not know the z_i passes with
// probability about 2^-128. One multi-scalar multiplication shares its
// doublings across every term, which is where the speed comes from.
//
// It returns true only if every signature is valid under o's decoding
// rules with the cofactored equation (ZIP215 or RFC8032 options), so it
// agrees with VerifyWithOptions for those rule sets. A false result does
// not say which signature failed; callers fall back to one at a time.
func VerifyBatch(pubs []PublicKey, msgs, sigs [][]byte, o Options, rnd io.Reader) (bool, error) {
	n := len(pubs)
	if len(msgs) != n || len(sigs) != n {
		return false, ErrBatchMismatch
	}
	if rnd == nil {
		rnd = rand.Reader
	}
	oo := o
	oo.CompareREncoding = false
	scalars := make([]scalar.Scalar, 0, 2*n+1)
	points := make([]edwards.Point, 0, 2*n+1)
	var bCoef scalar.Scalar
	var buf [32]byte
	for i := 0; i < n; i++ {
		p, err := parse(pubs[i], msgs[i], sigs[i], oo)
		if err != nil {
			return false, nil
		}
		if _, err := io.ReadFull(rnd, buf[:16]); err != nil {
			return false, err
		}
		var z scalar.Scalar
		z.SetCanonicalBytes(buf[:]) // 128 bits, always below L
		var zS, zk scalar.Scalar
		zS.Mul(&z, &p.S)
		bCoef.Add(&bCoef, &zS)
		zk.Mul(&z, &p.k)
		// -z R and -(z k) A, written as z(-R) and (z k)(-A) so small-order
		// components are scaled by the true integers, as in single
		// verification.
		var negR, negA edwards.Point
		negR.Negate(&p.R)
		negA.Negate(&p.A)
		scalars = append(scalars, z, zk)
		points = append(points, negR, negA)
	}
	scalars = append(scalars, bCoef)
	points = append(points, edwards.Generator())
	var sum edwards.Point
	sum.VarTimeMultiScalarMult(scalars, points)
	sum.MultByCofactor(&sum)
	return sum.IsIdentity() == 1, nil
}
