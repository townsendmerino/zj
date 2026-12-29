//go:build go1.27 && goexperiment.simd && arm64

package simd

import (
	"simd/archsimd"
	"unsafe"
)

func SIMDEnabled() bool { return true }

var bitWeights16 = [16]uint8{
	1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7,
	1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1 << 6, 1 << 7,
}

func movemask16NEON(m archsimd.Mask8x16, weights archsimd.Uint8x16) uint16 {
	w := weights.Masked(m)
	zipped := w.InterleaveLo(w.HiToLo())
	return zipped.ReshapeToUint16s().ReduceSum()
}

// ClassifyBlock64 classifies all 64 bytes of p using ARM64 NEON 128-bit vector comparisons.
func ClassifyBlock64(p *[64]byte, delim byte) BlockMasks {
	weights := archsimd.LoadUint8x16Array(&bitWeights16)
	vQuote := archsimd.BroadcastUint8x16('"')
	vBacksl := archsimd.BroadcastUint8x16('\\')
	vNL := archsimd.BroadcastUint8x16('\n')
	vLBrace := archsimd.BroadcastUint8x16('{')
	vLBrack := archsimd.BroadcastUint8x16('[')
	vRBrace := archsimd.BroadcastUint8x16('}')
	vRBrack := archsimd.BroadcastUint8x16(']')
	vColon := archsimd.BroadcastUint8x16(':')
	vDelim := archsimd.BroadcastUint8x16(delim)

	var m BlockMasks
	for k := range 4 {
		arr := (*[16]uint8)(unsafe.Pointer(&p[k*16]))
		v := archsimd.LoadUint8x16Array(arr)
		sh := uint(k * 16)
		m.Quotes |= uint64(movemask16NEON(v.Equal(vQuote), weights)) << sh
		m.Backsl |= uint64(movemask16NEON(v.Equal(vBacksl), weights)) << sh
		m.Newlines |= uint64(movemask16NEON(v.Equal(vNL), weights)) << sh
		m.Open |= uint64(movemask16NEON(v.Equal(vLBrace).Or(v.Equal(vLBrack)), weights)) << sh
		m.Close |= uint64(movemask16NEON(v.Equal(vRBrace).Or(v.Equal(vRBrack)), weights)) << sh
		m.Colons |= uint64(movemask16NEON(v.Equal(vColon), weights)) << sh
		m.Commas |= uint64(movemask16NEON(v.Equal(vDelim), weights)) << sh
	}
	return m
}
