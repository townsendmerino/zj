//go:build !go1.27 || !goexperiment.simd || (!arm64 && !amd64)

package simd

func SIMDEnabled() bool { return false }

func ClassifyBlock64(p *[64]byte, delim byte) BlockMasks {
	return classifySWAR64(p, delim)
}

func ClassifyCSVBlock64(p *[64]byte, delim byte) CSVMasks {
	return classifyCSVSWAR64(p, delim)
}

func ClassifySkipBlock64(p *[64]byte) SkipMasks {
	return classifySkipSWAR64(p)
}
