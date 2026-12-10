// Package vfs is the small filesystem interface the store writes through.
// The OS implementation is used in real runs; MemFS keeps files in memory
// and can simulate a crash that loses everything that was not synced.
package vfs

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
)

// Writable is a file opened for appending.
type Writable interface {
	Write(p []byte) (int, error)
	Sync() error
	Close() error
}

// Readable is a file opened for random reads.
type Readable interface {
	io.ReaderAt
	Size() int64
	Close() error
}

// FS is a flat directory of files.
type FS interface {
	Create(name string) (Writable, error) // truncates an existing file
	Open(name string) (Readable, error)
	Remove(name string) error
	Rename(oldname, newname string) error // atomic and durable
	List() ([]string, error)              // sorted names
}

// ErrNotExist is returned when a file is missing.
var ErrNotExist = os.ErrNotExist

// OS returns an FS rooted at dir, creating the directory if needed.
func OS(dir string) (FS, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return osFS{dir}, nil
}

type osFS struct{ dir string }

func (o osFS) path(name string) string { return filepath.Join(o.dir, name) }

func (o osFS) Create(name string) (Writable, error) {
	return os.OpenFile(o.path(name), os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
}

type osReadable struct {
	*os.File
	size int64
}

func (r osReadable) Size() int64 { return r.size }

func (o osFS) Open(name string) (Readable, error) {
	f, err := os.Open(o.path(name))
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	return osReadable{f, st.Size()}, nil
}

func (o osFS) Remove(name string) error { return os.Remove(o.path(name)) }

func (o osFS) Rename(oldname, newname string) error {
	if err := os.Rename(o.path(oldname), o.path(newname)); err != nil {
		return err
	}
	// Make the rename durable by syncing the directory.
	d, err := os.Open(o.dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}

func (o osFS) List() ([]string, error) {
	ents, err := os.ReadDir(o.dir)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, e := range ents {
		if !e.IsDir() {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	return names, nil
}

// IsNotExist reports whether err means a file is missing.
func IsNotExist(err error) bool { return errors.Is(err, os.ErrNotExist) }
