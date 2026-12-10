package lsm

import "tinylsm/vfs"

// Options configures a store. Zero values take the defaults below.
type Options struct {
	FS vfs.FS // defaults to the OS directory passed to Open

	MemtableSize     int64 // flush the memtable to L0 past this many bytes (4 MiB)
	BlockSize        int   // data block size (4 KiB)
	RestartInterval  int   // keys between restart points (16)
	BloomBitsPerKey  int   // bits per key in each table's filter (10); negative disables
	BlockCacheSize   int64 // LRU block cache (8 MiB)
	L0Trigger        int   // compact L0 when it has this many files (4)
	LevelBaseSize    int64 // target size of L1 (10 MiB)
	LevelMultiplier  int   // each level is this much larger than the one above (10)
	TargetFileSize   int64 // split compaction output at this size (2 MiB)
	NumLevels        int   // levels including L0 (7)
	ManifestRollSize int64 // start a fresh manifest past this size (4 MiB)

	// Sync makes every write durable before it returns. Without it, a
	// crash keeps a prefix of the writes: possibly not the last ones,
	// never a later write without an earlier one.
	Sync bool

	// DisableAutoCompaction leaves L0 files where they land (for
	// experiments); CompactAll still works.
	DisableAutoCompaction bool
}

func (o Options) withDefaults() Options {
	def := func(v *int64, d int64) {
		if *v <= 0 {
			*v = d
		}
	}
	defi := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&o.MemtableSize, 4<<20)
	defi(&o.BlockSize, 4096)
	defi(&o.RestartInterval, 16)
	if o.BloomBitsPerKey == 0 {
		o.BloomBitsPerKey = 10
	} else if o.BloomBitsPerKey < 0 {
		o.BloomBitsPerKey = 0
	}
	def(&o.BlockCacheSize, 8<<20)
	defi(&o.L0Trigger, 4)
	def(&o.LevelBaseSize, 10<<20)
	defi(&o.LevelMultiplier, 10)
	def(&o.TargetFileSize, 2<<20)
	defi(&o.NumLevels, 7)
	if o.NumLevels < 2 {
		o.NumLevels = 2
	}
	def(&o.ManifestRollSize, 4<<20)
	return o
}

// maxBytes is the target size of level l (l >= 1).
func (o Options) maxBytes(l int) int64 {
	n := o.LevelBaseSize
	for i := 1; i < l; i++ {
		n *= int64(o.LevelMultiplier)
	}
	return n
}
