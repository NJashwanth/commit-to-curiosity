package bz

import (
	"math"

	"tinybzip2/internal/bwt"
)

// StageSizes follows one block through every stage, for the explain command.
type StageSizes struct {
	Input       int     // original bytes in the block
	RLE1        int     // after the first run-length stage
	MTFSymbols  int     // symbols after MTF and the zero-run coding
	ZeroShare   float64 // share of MTF outputs that were position 0
	Order0      float64 // order-0 entropy of the input, bits per byte
	MTFEntropy  float64 // order-0 entropy of the MTF symbols, in bits per input byte
	CodedBits   int     // block bits as written
	TableBits   int     // bits spent describing tables and selectors
	BitsPerByte float64 // coded bits per input byte
}

func entropy(counts []int, total int) float64 {
	h := 0.0
	for _, c := range counts {
		if c > 0 {
			p := float64(c) / float64(total)
			h -= p * math.Log2(p)
		}
	}
	return h
}

// Stages reports what each stage does to each block of data.
func Stages(data []byte, level int) []StageSizes {
	e := Encoder{Level: level}
	var out []StageSizes
	for _, raw := range splitBlocks(data, e.level()) {
		s := StageSizes{RLE1: len(raw.data)}
		last, _ := bwt.Transform(raw.data)
		m := mtfEncode(last, &raw.inUse)
		zeros := 0
		// Count position-0 outputs straight from the BWT output.
		for i := 1; i < len(last); i++ {
			if last[i] == last[i-1] {
				zeros++
			}
		}
		if len(last) > 0 {
			s.ZeroShare = float64(zeros) / float64(len(last))
		}
		s.MTFSymbols = len(m.syms)
		counts := make([]int, len(m.freq))
		for i, f := range m.freq {
			counts[i] = int(f)
		}
		_, info := e.compressBlock(raw)
		s.Input = raw.inLen
		s.MTFEntropy = entropy(counts, len(m.syms)) * float64(len(m.syms)) / float64(max(1, raw.inLen))
		s.CodedBits = info.Bits
		s.TableBits = info.MapBits + info.SelectorBits + info.TableBits
		s.BitsPerByte = float64(info.Bits) / float64(max(1, raw.inLen))
		out = append(out, s)
	}
	// Order-0 entropy of each block's own input bytes.
	off := 0
	for i := range out {
		var counts [256]int
		for _, b := range data[off : off+out[i].Input] {
			counts[b]++
		}
		out[i].Order0 = entropy(counts[:], out[i].Input)
		off += out[i].Input
	}
	return out
}
