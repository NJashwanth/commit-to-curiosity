package bz

import (
	"bytes"
	"testing"
)

func TestRecoverSkipsOnlyTheDamagedBlock(t *testing.T) {
	data := corpus(t, true)
	big := data[len(data)-1].data
	var infos []BlockInfo
	comp := (&Encoder{Level: 1, Info: func(b BlockInfo) { infos = append(infos, b) }}).Compress(big)
	if len(infos) < 3 {
		t.Fatalf("need 3 blocks, got %d", len(infos))
	}
	// Clean file: every block recovers and they rebuild the input.
	pieces := Recover(comp)
	if len(pieces) != len(infos) {
		t.Fatalf("%d pieces for %d blocks", len(pieces), len(infos))
	}
	var all []byte
	for i, p := range pieces {
		if !p.OK || p.BitOffset != infos[i].BitOffset || p.CRC != infos[i].CRC {
			t.Fatalf("piece %d: %+v", i, p)
		}
		all = append(all, p.Data...)
	}
	if !bytes.Equal(all, big) {
		t.Fatal("rebuilt data differs")
	}
	// Damage the middle of block 1.
	bad := append([]byte{}, comp...)
	mid := (infos[1].BitOffset + infos[1].Bits/2) / 8
	bad[mid] ^= 0x5A
	if _, err := Decompress(bad); err == nil {
		t.Fatal("damage not detected")
	}
	pieces = Recover(bad)
	off := 0
	for i, p := range pieces {
		want := big[off : off+infos[i].OutLen]
		off += infos[i].OutLen
		if i == 1 {
			if p.OK {
				t.Fatal("damaged block passed")
			}
			continue
		}
		if !p.OK || !bytes.Equal(p.Data, want) {
			t.Fatalf("block %d lost: %v", i, p.Err)
		}
	}
	// A file with no magic gives nothing.
	if len(Recover([]byte("hello"))) != 0 {
		t.Fatal("pieces from nothing")
	}
}

func TestStages(t *testing.T) {
	var src []byte
	for _, s := range corpus(t, false) {
		if s.name == "server.go" {
			src = s.data
		}
	}
	st := Stages(src, 9)
	if len(st) != 1 {
		t.Fatalf("%d blocks", len(st))
	}
	s := st[0]
	if s.Input != len(src) || s.RLE1 > s.Input || s.MTFSymbols > s.RLE1+1 {
		t.Fatalf("%+v", s)
	}
	// Text: about 4.5-5 bits per byte order 0, bzip2 well under that, and the
	// coded size within a few percent of the MTF entropy plus tables.
	if s.Order0 < 4 || s.Order0 > 5.5 || s.BitsPerByte > 2.5 || s.ZeroShare < 0.3 {
		t.Fatalf("%+v", s)
	}
	coded := float64(s.CodedBits-s.TableBits) / float64(s.Input)
	if coded < s.MTFEntropy*0.85 || coded > s.MTFEntropy*1.15 {
		t.Fatalf("coded %.3f vs entropy %.3f", coded, s.MTFEntropy)
	}
	if len(Stages(nil, 0)) != 0 {
		t.Fatal("empty")
	}
}
