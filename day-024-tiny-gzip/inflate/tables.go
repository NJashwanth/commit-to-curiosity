package inflate

// Tables from RFC 1951 section 3.2.5, shared with the compressor.

// LengthBase and LengthExtra give the base match length and the number of
// extra bits for length symbols 257..285 (index symbol-257).
var (
	LengthBase = [29]uint16{
		3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
		35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
	}
	LengthExtra = [29]uint8{
		0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
		3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
	}
)

// DistBase and DistExtra give the base distance and extra bits for
// distance symbols 0..29.
var (
	DistBase = [30]uint16{
		1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
		257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
		8193, 12289, 16385, 24577,
	}
	DistExtra = [30]uint8{
		0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
		7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
	}
)

// CodeLengthOrder is the order in which a dynamic block header lists the
// code lengths of the code-length alphabet.
var CodeLengthOrder = [19]uint8{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}

// Block types as stored in the 2-bit BTYPE field.
const (
	Stored  = 0
	Fixed   = 1
	Dynamic = 2
)

// EndOfBlock is the literal/length symbol that ends a block.
const EndOfBlock = 256

// MaxDistance is the size of the DEFLATE window.
const MaxDistance = 32768

// FixedLitLengths returns the code lengths of the fixed literal/length code
// (288 symbols; 286 and 287 are never valid in a stream).
func FixedLitLengths() []uint8 {
	l := make([]uint8, 288)
	for i := range l {
		switch {
		case i < 144:
			l[i] = 8
		case i < 256:
			l[i] = 9
		case i < 280:
			l[i] = 7
		default:
			l[i] = 8
		}
	}
	return l
}

// FixedDistLengths returns the code lengths of the fixed distance code
// (32 five-bit codes; 30 and 31 are never valid in a stream).
func FixedDistLengths() []uint8 {
	l := make([]uint8, 32)
	for i := range l {
		l[i] = 5
	}
	return l
}

// BlockTypeName returns "stored", "fixed", "dynamic" or "reserved".
func BlockTypeName(t int) string {
	switch t {
	case Stored:
		return "stored"
	case Fixed:
		return "fixed"
	case Dynamic:
		return "dynamic"
	}
	return "reserved"
}
