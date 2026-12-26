package sgp4

import (
	"math"

	"tinysgp4/crmath"
)

// The elementary functions the propagator calls. Everything else it
// uses (+, -, *, /, sqrt, fmod, floor) is exactly specified by IEEE 754,
// so these four decide whether two builds agree to the last bit.
var (
	mSin   = math.Sin
	mCos   = math.Cos
	mAtan2 = math.Atan2
	mPow   = math.Pow
)

// MathLib names a set of elementary functions.
type MathLib int

const (
	// GoMath is Go's math package: fast, within an ulp or so.
	GoMath MathLib = iota
	// CorrectlyRounded is crmath: double-double evaluation rounded once.
	CorrectlyRounded
)

func (m MathLib) String() string {
	if m == CorrectlyRounded {
		return "correctly rounded"
	}
	return "Go math"
}

// UseMath switches the functions every Satellite uses. It is not safe to
// call while another goroutine is propagating.
func UseMath(m MathLib) {
	if m == CorrectlyRounded {
		mSin, mCos, mAtan2, mPow = crmath.Sin, crmath.Cos, crmath.Atan2, crmath.Pow
		return
	}
	mSin, mCos, mAtan2, mPow = math.Sin, math.Cos, math.Atan2, math.Pow
}
