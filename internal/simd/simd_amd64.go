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
	vLBrace := archsimd.BroadcastUint8x32('{')
	vLBrack := archsimd.BroadcastUint8x32('[')
	vRBrace := archsimd.BroadcastUint8x32('}')
	vRBrack := archsimd.BroadcastUint8x32(']')
	vColon := archsimd.BroadcastUint8x32(':')
	vDelim := archsimd.BroadcastUint8x32(delim)

	return BlockMasks{
		Quotes:   uint64(lo.Equal(vQuote).ToBits()) | (uint64(hi.Equal(vQuote).ToBits()) << 32),
		Backsl:   uint64(lo.Equal(vBacksl).ToBits()) | (uint64(hi.Equal(vBacksl).ToBits()) << 32),
		Newlines: uint64(lo.Equal(vNL).ToBits()) | (uint64(hi.Equal(vNL).ToBits()) << 32),
		Open:     uint64(lo.Equal(vLBrace).Or(lo.Equal(vLBrack)).ToBits()) | (uint64(hi.Equal(vLBrace).Or(hi.Equal(vLBrack)).ToBits()) << 32),
		Close:    uint64(lo.Equal(vRBrace).Or(lo.Equal(vRBrack)).ToBits()) | (uint64(hi.Equal(vRBrace).Or(hi.Equal(vRBrack)).ToBits()) << 32),
		Colons:   uint64(lo.Equal(vColon).ToBits()) | (uint64(hi.Equal(vColon).ToBits()) << 32),
		Commas:   uint64(lo.Equal(vDelim).ToBits()) | (uint64(hi.Equal(vDelim).ToBits()) << 32),
	}
}
