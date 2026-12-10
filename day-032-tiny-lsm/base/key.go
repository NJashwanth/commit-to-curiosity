// Package base defines internal keys: a user key followed by an 8-byte
// trailer holding a sequence number and a kind (set or delete).
//
// Internal keys sort by user key ascending, then by trailer descending,
// so the newest version of a key comes first.
package base

import (
	"bytes"
	"encoding/binary"
	"fmt"
)

// Kind says whether an entry sets a value or deletes the key.
type Kind uint8

const (
	KindDelete Kind = 0
	KindSet    Kind = 1
	// KindMax is the largest kind; seeking with it finds the newest
	// entry at or below a sequence number.
	KindMax = KindSet
)

// MaxSeq is the largest sequence number that fits in a trailer.
const MaxSeq = 1<<56 - 1

// TrailerLen is the size of the trailer in bytes.
const TrailerLen = 8

// MakeKey appends the internal key for (ukey, seq, kind) to dst.
func MakeKey(dst, ukey []byte, seq uint64, kind Kind) []byte {
	dst = append(dst, ukey...)
	return binary.LittleEndian.AppendUint64(dst, seq<<8|uint64(kind))
}

// SeekKey is the internal key that positions an iterator at the newest
// entry for ukey visible at seq.
func SeekKey(ukey []byte, seq uint64) []byte { return MakeKey(nil, ukey, seq, KindMax) }

// UserKey returns the user key part of an internal key.
func UserKey(ik []byte) []byte { return ik[:len(ik)-TrailerLen] }

// Trailer returns the packed sequence and kind.
func Trailer(ik []byte) uint64 { return binary.LittleEndian.Uint64(ik[len(ik)-TrailerLen:]) }

// Seq returns the sequence number of an internal key.
func Seq(ik []byte) uint64 { return Trailer(ik) >> 8 }

// KindOf returns the kind of an internal key.
func KindOf(ik []byte) Kind { return Kind(Trailer(ik) & 0xff) }

// Valid reports whether b is long enough to be an internal key with a
// known kind.
func Valid(ik []byte) bool {
	return len(ik) >= TrailerLen && KindOf(ik) <= KindMax
}

// Compare orders internal keys.
func Compare(a, b []byte) int {
	if c := bytes.Compare(UserKey(a), UserKey(b)); c != 0 {
		return c
	}
	ta, tb := Trailer(a), Trailer(b)
	switch {
	case ta > tb:
		return -1
	case ta < tb:
		return 1
	}
	return 0
}

// Format renders an internal key for debugging, like "apple#12,SET".
func Format(ik []byte) string {
	if len(ik) < TrailerLen {
		return fmt.Sprintf("BAD(%q)", ik)
	}
	k := "SET"
	if KindOf(ik) == KindDelete {
		k = "DEL"
	}
	return fmt.Sprintf("%q#%d,%s", UserKey(ik), Seq(ik), k)
}
