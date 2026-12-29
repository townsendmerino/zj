//go:build go1.27 && goexperiment.simd && amd64

package simd

import (
	"simd/archsimd"
	"unsafe"
)

var hasAVX2 = archsimd.X86.AVX2()

func SIMDEnabled() bool { return hasAVX2 }

// ClassifyBlock64 classifies all 64 bytes of p using AMD64 AVX2 256-bit VPCMPEQB + VPMOVMSKB.
func ClassifyBlock64(p *[64]byte, delim byte) BlockMasks {
	if !hasAVX2 {
		return classifySWAR64(p, delim)
	}
	return classifyAVX2(p, delim)
}

func classifyAVX2(p *[64]byte, delim byte) BlockMasks {
	lo := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[0])))
	hi := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[32])))

	vQuote := archsimd.BroadcastUint8x32('"')
	vBacksl := archsimd.BroadcastUint8x32('\\')
	vNL := archsimd.BroadcastUint8x32('\n')
	v20 := archsimd.BroadcastUint8x32(0x20)
	vLBrace := archsimd.BroadcastUint8x32('{')
	vRBrace := archsimd.BroadcastUint8x32('}')
	vColon := archsimd.BroadcastUint8x32(':')
	vDelim := archsimd.BroadcastUint8x32(delim)

	loFold := lo.Or(v20)
	hiFold := hi.Or(v20)

	return BlockMasks{
		Quotes:   uint64(lo.Equal(vQuote).ToBits()) | (uint64(hi.Equal(vQuote).ToBits()) << 32),
		Backsl:   uint64(lo.Equal(vBacksl).ToBits()) | (uint64(hi.Equal(vBacksl).ToBits()) << 32),
		Newlines: uint64(lo.Equal(vNL).ToBits()) | (uint64(hi.Equal(vNL).ToBits()) << 32),
		Open:     uint64(loFold.Equal(vLBrace).ToBits()) | (uint64(hiFold.Equal(vLBrace).ToBits()) << 32),
		Close:    uint64(loFold.Equal(vRBrace).ToBits()) | (uint64(hiFold.Equal(vRBrace).ToBits()) << 32),
		Colons:   uint64(lo.Equal(vColon).ToBits()) | (uint64(hi.Equal(vColon).ToBits()) << 32),
		Commas:   uint64(lo.Equal(vDelim).ToBits()) | (uint64(hi.Equal(vDelim).ToBits()) << 32),
	}
}

// ClassifyCSVBlock64 classifies Quotes, Newlines, and Delims across 64 bytes using pure-VEX AVX2.
func ClassifyCSVBlock64(p *[64]byte, delim byte) CSVMasks {
	if !hasAVX2 {
		return classifyCSVSWAR64(p, delim)
	}
	lo := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[0])))
	hi := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[32])))

	vQuote := archsimd.BroadcastUint8x32('"')
	vNL := archsimd.BroadcastUint8x32('\n')
	vDelim := archsimd.BroadcastUint8x32(delim)

	return CSVMasks{
		Quotes:   uint64(lo.Equal(vQuote).ToBits()) | (uint64(hi.Equal(vQuote).ToBits()) << 32),
		Newlines: uint64(lo.Equal(vNL).ToBits()) | (uint64(hi.Equal(vNL).ToBits()) << 32),
		Delims:   uint64(lo.Equal(vDelim).ToBits()) | (uint64(hi.Equal(vDelim).ToBits()) << 32),
	}
}

// ClassifySkipBlock64 classifies Quotes, Backsl, Open, and Close across 64 bytes using pure-VEX AVX2.
func ClassifySkipBlock64(p *[64]byte) SkipMasks {
	if !hasAVX2 {
		return classifySkipSWAR64(p)
	}
	lo := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[0])))
	hi := archsimd.LoadUint8x32Array((*[32]uint8)(unsafe.Pointer(&p[32])))

	vQuote := archsimd.BroadcastUint8x32('"')
	vBacksl := archsimd.BroadcastUint8x32('\\')
	v20 := archsimd.BroadcastUint8x32(0x20)
	vLBrace := archsimd.BroadcastUint8x32('{')
	vRBrace := archsimd.BroadcastUint8x32('}')

	loFold := lo.Or(v20)
	hiFold := hi.Or(v20)

	return SkipMasks{
		Quotes: uint64(lo.Equal(vQuote).ToBits()) | (uint64(hi.Equal(vQuote).ToBits()) << 32),
		Backsl: uint64(lo.Equal(vBacksl).ToBits()) | (uint64(hi.Equal(vBacksl).ToBits()) << 32),
		Open:   uint64(loFold.Equal(vLBrace).ToBits()) | (uint64(hiFold.Equal(vLBrace).ToBits()) << 32),
		Close:  uint64(loFold.Equal(vRBrace).ToBits()) | (uint64(hiFold.Equal(vRBrace).ToBits()) << 32),
	}
}
