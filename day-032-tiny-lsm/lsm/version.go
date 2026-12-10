package lsm

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"sort"

	"tinylsm/base"
)

// FileMeta describes one table in a version.
type FileMeta struct {
	Num, Size, Entries uint64
	Smallest, Largest  []byte // internal keys
}

func (f *FileMeta) smallestUK() []byte { return base.UserKey(f.Smallest) }
func (f *FileMeta) largestUK() []byte  { return base.UserKey(f.Largest) }

// Version is an immutable list of the tables in each level. L0 is sorted
// by file number (oldest first) and its tables may overlap; every deeper
// level is sorted by key and its tables cover disjoint user key ranges.
//
// Readers hold a reference to the version they started on, so the tables
// they read stay on disk until they finish.
type Version struct {
	Levels [][]*FileMeta
	refs   int
}

func newVersion(numLevels int) *Version {
	return &Version{Levels: make([][]*FileMeta, numLevels)}
}

func levelBytes(files []*FileMeta) int64 {
	var n int64
	for _, f := range files {
		n += int64(f.Size)
	}
	return n
}

// overlapping returns the files of level whose user key range meets [lo, hi].
func (v *Version) overlapping(level int, lo, hi []byte) []*FileMeta {
	var out []*FileMeta
	for _, f := range v.Levels[level] {
		if bytes.Compare(f.largestUK(), lo) >= 0 && bytes.Compare(f.smallestUK(), hi) <= 0 {
			out = append(out, f)
		}
	}
	return out
}

// fileFor returns the only table in a sorted level that can hold ukey.
func (v *Version) fileFor(level int, ukey []byte) *FileMeta {
	files := v.Levels[level]
	i := sort.Search(len(files), func(i int) bool { return bytes.Compare(files[i].largestUK(), ukey) >= 0 })
	if i < len(files) && bytes.Compare(files[i].smallestUK(), ukey) <= 0 {
		return files[i]
	}
	return nil
}

// checkInvariants verifies that sorted levels are ordered and disjoint.
func (v *Version) checkInvariants() error {
	for l := 1; l < len(v.Levels); l++ {
		files := v.Levels[l]
		for i := 1; i < len(files); i++ {
			if bytes.Compare(files[i-1].largestUK(), files[i].smallestUK()) >= 0 {
				return fmt.Errorf("lsm: level %d tables %d and %d overlap", l, files[i-1].Num, files[i].Num)
			}
		}
	}
	return nil
}

// versionEdit is one record of the manifest: the change from one version
// to the next, plus the counters needed to recover.
type versionEdit struct {
	hasLog, hasNext, hasSeq bool
	logNum, nextFile        uint64
	lastSeq                 uint64
	added                   []levelFile
	deleted                 []levelNum
	pointers                []levelKey
}

type levelFile struct {
	level int
	meta  *FileMeta
}
type levelNum struct {
	level int
	num   uint64
}
type levelKey struct {
	level int
	key   []byte
}

const (
	tagLog = iota + 1
	tagNext
	tagSeq
	tagAdd
	tagDelete
	tagPointer
)

func putBytes(dst, b []byte) []byte {
	return append(binary.AppendUvarint(dst, uint64(len(b))), b...)
}

func (e *versionEdit) encode() []byte {
	var b []byte
	u := func(v uint64) { b = binary.AppendUvarint(b, v) }
	if e.hasLog {
		u(tagLog)
		u(e.logNum)
	}
	if e.hasNext {
		u(tagNext)
		u(e.nextFile)
	}
	if e.hasSeq {
		u(tagSeq)
		u(e.lastSeq)
	}
	for _, p := range e.pointers {
		u(tagPointer)
		u(uint64(p.level))
		b = putBytes(b, p.key)
	}
	for _, d := range e.deleted {
		u(tagDelete)
		u(uint64(d.level))
		u(d.num)
	}
	for _, a := range e.added {
		u(tagAdd)
		u(uint64(a.level))
		u(a.meta.Num)
		u(a.meta.Size)
		u(a.meta.Entries)
		b = putBytes(b, a.meta.Smallest)
		b = putBytes(b, a.meta.Largest)
	}
	return b
}

var errBadEdit = errors.New("lsm: malformed manifest record")

func decodeEdit(b []byte) (*versionEdit, error) {
	e := &versionEdit{}
	bad := false
	u := func() uint64 {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			bad = true
			return 0
		}
		b = b[n:]
		return v
	}
	bs := func() []byte {
		n := u()
		if bad || n > uint64(len(b)) {
			bad = true
			return nil
		}
		s := append([]byte(nil), b[:n]...)
		b = b[n:]
		return s
	}
	for len(b) > 0 && !bad {
		switch u() {
		case tagLog:
			e.hasLog, e.logNum = true, u()
		case tagNext:
			e.hasNext, e.nextFile = true, u()
		case tagSeq:
			e.hasSeq, e.lastSeq = true, u()
		case tagPointer:
			l := int(u())
			e.pointers = append(e.pointers, levelKey{l, bs()})
		case tagDelete:
			l := int(u())
			e.deleted = append(e.deleted, levelNum{l, u()})
		case tagAdd:
			l := int(u())
			m := &FileMeta{Num: u(), Size: u(), Entries: u()}
			m.Smallest, m.Largest = bs(), bs()
			e.added = append(e.added, levelFile{l, m})
		default:
			bad = true
		}
	}
	if bad {
		return nil, errBadEdit
	}
	return e, nil
}

// apply returns the version that results from applying e to v.
func apply(v *Version, e *versionEdit) (*Version, error) {
	nv := newVersion(len(v.Levels))
	gone := map[levelNum]bool{}
	for _, d := range e.deleted {
		gone[d] = true
	}
	for l, files := range v.Levels {
		for _, f := range files {
			if !gone[levelNum{l, f.Num}] {
				nv.Levels[l] = append(nv.Levels[l], f)
			}
		}
	}
	for _, a := range e.added {
		if a.level < 0 || a.level >= len(nv.Levels) {
			return nil, fmt.Errorf("lsm: edit adds table %d to level %d", a.meta.Num, a.level)
		}
		nv.Levels[a.level] = append(nv.Levels[a.level], a.meta)
	}
	sort.Slice(nv.Levels[0], func(i, j int) bool { return nv.Levels[0][i].Num < nv.Levels[0][j].Num })
	for l := 1; l < len(nv.Levels); l++ {
		files := nv.Levels[l]
		sort.Slice(files, func(i, j int) bool { return base.Compare(files[i].Smallest, files[j].Smallest) < 0 })
	}
	return nv, nv.checkInvariants()
}
