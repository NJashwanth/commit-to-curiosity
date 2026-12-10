package vfs

import (
	"errors"
	"io"
	"math/rand/v2"
	"os"
	"sort"
	"sync"
)

// MemFS is an in-memory FS that tracks, for every file, how many bytes
// have been synced. Crash returns the state a machine would come back
// with after losing power: synced bytes survive, unsynced bytes survive
// only partly (a random prefix, sometimes followed by zeros), and
// creates, removes and renames are durable as soon as they return.
//
// SetCrashPoint makes the filesystem capture that crash image by itself
// after a given number of mutating operations, so tests can crash a
// store in the middle of a flush, a compaction or a manifest write.
type MemFS struct {
	mu    sync.Mutex
	files map[string]*memFile
	ops   int64

	crashAt  int64
	crashRng *rand.Rand
	image    *MemFS

	// FailAt makes the mutating operation with this number fail with
	// ErrInjected (0 disables). Used to test error paths.
	FailAt int64
}

// ErrInjected is the error returned by an injected failure.
var ErrInjected = errors.New("vfs: injected failure")

type memFile struct {
	data   []byte
	synced int
}

// NewMem returns an empty MemFS.
func NewMem() *MemFS { return &MemFS{files: map[string]*memFile{}} }

// Ops returns the number of mutating operations so far.
func (m *MemFS) Ops() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.ops
}

// SetCrashPoint arranges for a crash image to be captured right after
// mutating operation number n (counting from the current one).
func (m *MemFS) SetCrashPoint(n int64, rng *rand.Rand) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.crashAt = m.ops + n
	m.crashRng = rng
	m.image = nil
}

// CrashImage returns the image captured at the crash point, or nil if
// the crash point has not been reached.
func (m *MemFS) CrashImage() *MemFS {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.image
}

// tick counts one mutating operation. Called with m.mu held.
func (m *MemFS) tick() error {
	m.ops++
	if m.FailAt != 0 && m.ops == m.FailAt {
		return ErrInjected
	}
	return nil
}

// after is called with m.mu held once a mutating operation has completed.
func (m *MemFS) after() {
	if m.crashAt != 0 && m.ops == m.crashAt && m.image == nil {
		m.image = m.crashLocked(m.crashRng)
	}
}

// Crash returns a new MemFS holding what would survive a power loss now.
func (m *MemFS) Crash(rng *rand.Rand) *MemFS {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.crashLocked(rng)
}

func (m *MemFS) crashLocked(rng *rand.Rand) *MemFS {
	out := NewMem()
	names := make([]string, 0, len(m.files))
	for n := range m.files {
		names = append(names, n)
	}
	sort.Strings(names) // deterministic use of rng
	for _, n := range names {
		f := m.files[n]
		keep := f.synced
		data := append([]byte(nil), f.data[:f.synced]...)
		if extra := len(f.data) - f.synced; extra > 0 && rng != nil {
			k := rng.IntN(extra + 1)
			data = append(data, f.data[f.synced:f.synced+k]...)
			if rng.IntN(4) == 0 && k < extra { // a torn page reads back as zeros
				z := rng.IntN(extra-k) + 1
				data = append(data, make([]byte, z)...)
			}
			keep = len(data)
		}
		out.files[n] = &memFile{data: data, synced: keep}
	}
	return out
}

type memWritable struct {
	fs     *MemFS
	f      *memFile
	closed bool
}

func (w *memWritable) Write(p []byte) (int, error) {
	w.fs.mu.Lock()
	defer w.fs.mu.Unlock()
	if w.closed {
		return 0, os.ErrClosed
	}
	if err := w.fs.tick(); err != nil {
		return 0, err
	}
	w.f.data = append(w.f.data, p...)
	w.fs.after()
	return len(p), nil
}

func (w *memWritable) Sync() error {
	w.fs.mu.Lock()
	defer w.fs.mu.Unlock()
	if w.closed {
		return os.ErrClosed
	}
	if err := w.fs.tick(); err != nil {
		return err
	}
	w.f.synced = len(w.f.data)
	w.fs.after()
	return nil
}

func (w *memWritable) Close() error {
	w.fs.mu.Lock()
	defer w.fs.mu.Unlock()
	w.closed = true
	return nil
}

// Create makes a new empty file, replacing any old one.
func (m *MemFS) Create(name string) (Writable, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.tick(); err != nil {
		return nil, err
	}
	f := &memFile{}
	m.files[name] = f
	m.after()
	return &memWritable{fs: m, f: f}, nil
}

type memReadable struct {
	data []byte
}

func (r *memReadable) ReadAt(p []byte, off int64) (int, error) {
	if off >= int64(len(r.data)) {
		return 0, io.EOF
	}
	n := copy(p, r.data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (r *memReadable) Size() int64  { return int64(len(r.data)) }
func (r *memReadable) Close() error { return nil }

// Open returns a reader over the file's current contents.
func (m *MemFS) Open(name string) (Readable, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	f, ok := m.files[name]
	if !ok {
		return nil, &os.PathError{Op: "open", Path: name, Err: os.ErrNotExist}
	}
	return &memReadable{data: f.data[:len(f.data):len(f.data)]}, nil
}

// Remove deletes a file.
func (m *MemFS) Remove(name string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.files[name]; !ok {
		return &os.PathError{Op: "remove", Path: name, Err: os.ErrNotExist}
	}
	if err := m.tick(); err != nil {
		return err
	}
	delete(m.files, name)
	m.after()
	return nil
}

// Rename moves a file atomically.
func (m *MemFS) Rename(oldname, newname string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	f, ok := m.files[oldname]
	if !ok {
		return &os.PathError{Op: "rename", Path: oldname, Err: os.ErrNotExist}
	}
	if err := m.tick(); err != nil {
		return err
	}
	delete(m.files, oldname)
	m.files[newname] = f
	m.after()
	return nil
}

// List returns the sorted file names.
func (m *MemFS) List() ([]string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	names := make([]string, 0, len(m.files))
	for n := range m.files {
		names = append(names, n)
	}
	sort.Strings(names)
	return names, nil
}

// Size returns the total bytes stored, for tests.
func (m *MemFS) Size() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	var n int64
	for _, f := range m.files {
		n += int64(len(f.data))
	}
	return n
}
