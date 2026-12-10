package memtable

import (
	"fmt"
	"math/rand/v2"
	"sort"
	"sync"
	"testing"

	"tinylsm/base"
)

func TestSkiplistMatchesSort(t *testing.T) {
	s := New(1)
	rng := rand.New(rand.NewPCG(1, 2))
	var keys [][]byte
	for i := 0; i < 5000; i++ {
		k := base.MakeKey(nil, []byte(fmt.Sprintf("k%04d", rng.IntN(800))), uint64(i), base.Kind(rng.IntN(2)))
		keys = append(keys, k)
		s.Add(k, []byte{byte(i)})
	}
	sort.Slice(keys, func(i, j int) bool { return base.Compare(keys[i], keys[j]) < 0 })
	it := s.NewIter()
	i := 0
	for it.First(); it.Valid(); it.Next() {
		if base.Compare(it.Key(), keys[i]) != 0 {
			t.Fatalf("pos %d: %s vs %s", i, base.Format(it.Key()), base.Format(keys[i]))
		}
		i++
	}
	if i != len(keys) || s.Len() != len(keys) || s.Bytes() <= 0 {
		t.Fatalf("count %d len %d", i, s.Len())
	}
	if it.Err() != nil || it.Close() != nil {
		t.Fatal("err")
	}
	// SeekGE lands on the newest visible version.
	for trial := 0; trial < 500; trial++ {
		target := base.SeekKey([]byte(fmt.Sprintf("k%04d", rng.IntN(810))), uint64(rng.IntN(5000)))
		want := sort.Search(len(keys), func(i int) bool { return base.Compare(keys[i], target) >= 0 })
		it.SeekGE(target)
		if want == len(keys) {
			if it.Valid() {
				t.Fatal("expected end")
			}
			continue
		}
		if !it.Valid() || base.Compare(it.Key(), keys[want]) != 0 {
			t.Fatalf("seek %s", base.Format(target))
		}
		if it.Value() == nil {
			t.Fatal("nil value")
		}
	}
}

func TestConcurrentReaders(t *testing.T) {
	s := New(7)
	var wg sync.WaitGroup
	stop := make(chan struct{})
	for r := 0; r < 4; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				it := s.NewIter()
				var last []byte
				for it.First(); it.Valid(); it.Next() {
					if last != nil && base.Compare(last, it.Key()) >= 0 {
						panic("out of order")
					}
					last = it.Key()
				}
			}
		}()
	}
	for i := 0; i < 20000; i++ {
		s.Add(base.MakeKey(nil, []byte(fmt.Sprint(i*7919%20000)), uint64(i), base.KindSet), nil)
	}
	close(stop)
	wg.Wait()
	if s.Len() != 20000 {
		t.Fatal(s.Len())
	}
}
