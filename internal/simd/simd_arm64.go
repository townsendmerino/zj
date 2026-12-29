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

func pairSum8x16(a, b archsimd.Uint8x16) archsimd.Uint8x16 {
	return a.ConcatEven(b).Add(a.ConcatOdd(b))
}

// reduceMask64Stage2 reduces 4 16-byte masked weight vectors into a single 16-byte intermediate
// whose pairwise sums yield the 8 bytes of a 64-bit lane bitmask.
func reduceMask64Stage2(m0, m1, m2, m3 archsimd.Mask8x16, weights archsimd.Uint8x16) archsimd.Uint8x16 {
	p01 := pairSum8x16(weights.Masked(m0), weights.Masked(m1))
	p23 := pairSum8x16(weights.Masked(m2), weights.Masked(m3))
	return pairSum8x16(p01, p23)
}

// packTwoMasks64NEON packs two 64-bit lane masks simultaneously using pairwise NEON ADDP/UZP without ADDV stalls.
func packTwoMasks64NEON(a2, b2 archsimd.Uint8x16) (uint64, uint64) {
	u64 := pairSum8x16(a2, b2).ReshapeToUint64s()
	return u64.GetElem(0), u64.GetElem(1)
}

func packOneMask64NEON(a2 archsimd.Uint8x16) uint64 {
	return pairSum8x16(a2, a2).ReshapeToUint64s().GetElem(0)
}

// ClassifyBlock64 classifies all 64 bytes of p using ARM64 NEON 128-bit vector comparisons
// with pairwise bit-packing (7 UMOVs, 0 ADDVs) and (v | 0x20) brace/bracket folding.
func ClassifyBlock64(p *[64]byte, delim byte) BlockMasks {
	weights := archsimd.LoadUint8x16Array(&bitWeights16)
	v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[0])))
	v1 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[16])))
	v2 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[32])))
	v3 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[48])))

	vQuote := archsimd.BroadcastUint8x16('"')
	vBacksl := archsimd.BroadcastUint8x16('\\')
	vNL := archsimd.BroadcastUint8x16('\n')
	v20 := archsimd.BroadcastUint8x16(0x20)
	vLBrace := archsimd.BroadcastUint8x16('{')
	vRBrace := archsimd.BroadcastUint8x16('}')
	vColon := archsimd.BroadcastUint8x16(':')
	vDelim := archsimd.BroadcastUint8x16(delim)

	q2 := reduceMask64Stage2(v0.Equal(vQuote), v1.Equal(vQuote), v2.Equal(vQuote), v3.Equal(vQuote), weights)
	bs2 := reduceMask64Stage2(v0.Equal(vBacksl), v1.Equal(vBacksl), v2.Equal(vBacksl), v3.Equal(vBacksl), weights)
	quotes, backsl := packTwoMasks64NEON(q2, bs2)

	f0 := v0.Or(v20)
	f1 := v1.Or(v20)
	f2 := v2.Or(v20)
	f3 := v3.Or(v20)
	op2 := reduceMask64Stage2(f0.Equal(vLBrace), f1.Equal(vLBrace), f2.Equal(vLBrace), f3.Equal(vLBrace), weights)
	cl2 := reduceMask64Stage2(f0.Equal(vRBrace), f1.Equal(vRBrace), f2.Equal(vRBrace), f3.Equal(vRBrace), weights)
	openM, closeM := packTwoMasks64NEON(op2, cl2)

	nl2 := reduceMask64Stage2(v0.Equal(vNL), v1.Equal(vNL), v2.Equal(vNL), v3.Equal(vNL), weights)
	co2 := reduceMask64Stage2(v0.Equal(vColon), v1.Equal(vColon), v2.Equal(vColon), v3.Equal(vColon), weights)
	nls, colons := packTwoMasks64NEON(nl2, co2)

	cm2 := reduceMask64Stage2(v0.Equal(vDelim), v1.Equal(vDelim), v2.Equal(vDelim), v3.Equal(vDelim), weights)
	commas := packOneMask64NEON(cm2)

	return BlockMasks{
		Quotes:   quotes,
		Backsl:   backsl,
		Newlines: nls,
		Open:     openM,
		Close:    closeM,
		Colons:   colons,
		Commas:   commas,
	}
}

// ClassifyCSVBlock64 classifies Quotes, Newlines, and Delims across 64 bytes in 3 UMOVs (0 ADDVs).
func ClassifyCSVBlock64(p *[64]byte, delim byte) CSVMasks {
	weights := archsimd.LoadUint8x16Array(&bitWeights16)
	v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[0])))
	v1 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[16])))
	v2 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[32])))
	v3 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[48])))

	vQuote := archsimd.BroadcastUint8x16('"')
	vNL := archsimd.BroadcastUint8x16('\n')
	vDelim := archsimd.BroadcastUint8x16(delim)

	q2 := reduceMask64Stage2(v0.Equal(vQuote), v1.Equal(vQuote), v2.Equal(vQuote), v3.Equal(vQuote), weights)
	nl2 := reduceMask64Stage2(v0.Equal(vNL), v1.Equal(vNL), v2.Equal(vNL), v3.Equal(vNL), weights)
	quotes, nls := packTwoMasks64NEON(q2, nl2)

	d2 := reduceMask64Stage2(v0.Equal(vDelim), v1.Equal(vDelim), v2.Equal(vDelim), v3.Equal(vDelim), weights)
	delims := packOneMask64NEON(d2)

	return CSVMasks{
		Quotes:   quotes,
		Newlines: nls,
		Delims:   delims,
	}
}

// ClassifySkipBlock64 classifies Quotes, Backsl, Open, and Close across 64 bytes in 4 UMOVs (0 ADDVs).
func ClassifySkipBlock64(p *[64]byte) SkipMasks {
	weights := archsimd.LoadUint8x16Array(&bitWeights16)
	v0 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[0])))
	v1 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[16])))
	v2 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[32])))
	v3 := archsimd.LoadUint8x16Array((*[16]uint8)(unsafe.Pointer(&p[48])))

	vQuote := archsimd.BroadcastUint8x16('"')
	vBacksl := archsimd.BroadcastUint8x16('\\')
	v20 := archsimd.BroadcastUint8x16(0x20)
	vLBrace := archsimd.BroadcastUint8x16('{')
	vRBrace := archsimd.BroadcastUint8x16('}')

	q2 := reduceMask64Stage2(v0.Equal(vQuote), v1.Equal(vQuote), v2.Equal(vQuote), v3.Equal(vQuote), weights)
	bs2 := reduceMask64Stage2(v0.Equal(vBacksl), v1.Equal(vBacksl), v2.Equal(vBacksl), v3.Equal(vBacksl), weights)
	quotes, backsl := packTwoMasks64NEON(q2, bs2)

	f0 := v0.Or(v20)
	f1 := v1.Or(v20)
	f2 := v2.Or(v20)
	f3 := v3.Or(v20)
	op2 := reduceMask64Stage2(f0.Equal(vLBrace), f1.Equal(vLBrace), f2.Equal(vLBrace), f3.Equal(vLBrace), weights)
	cl2 := reduceMask64Stage2(f0.Equal(vRBrace), f1.Equal(vRBrace), f2.Equal(vRBrace), f3.Equal(vRBrace), weights)
	openM, closeM := packTwoMasks64NEON(op2, cl2)

	return SkipMasks{
		Quotes: quotes,
		Backsl: backsl,
		Open:   openM,
		Close:  closeM,
	}
}
