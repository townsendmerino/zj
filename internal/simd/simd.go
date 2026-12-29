// Package simd provides 64-byte vectorized structural bitmask classification (ARM64 NEON,
// AMD64 AVX2, and 64-bit SWAR fallback) for streaming JSON, JSONL, CSV, and TSV scanning.
package simd

import (
	"encoding/binary"
	"math/bits"
)

// BlockMasks holds 64-bit lane bitmasks (bit i corresponds to byte p[i]) for one 64-byte chunk.
type BlockMasks struct {
	Quotes   uint64 // '"' (0x22)
	Backsl   uint64 // '\\' (0x5C)
	Newlines uint64 // '\n' (0x0A)
	Open     uint64 // '{' (0x7B) or '[' (0x5B)
	Close    uint64 // '}' (0x7D) or ']' (0x5D)
	Colons   uint64 // ':' (0x3A)
	Commas   uint64 // ',' (0x2C) or custom field delimiter (e.g. '\t')
}

// CSVMasks holds the 3 structural lane bitmasks needed by RFC-4180 CSV and TSV scanners.
type CSVMasks struct {
	Quotes   uint64 // '"' (0x22)
	Newlines uint64 // '\n' (0x0A)
	Delims   uint64 // ',' or custom field delimiter
}

// SkipMasks holds the 4 structural lane bitmasks needed to skip balanced JSON containers.
type SkipMasks struct {
	Quotes uint64 // '"' (0x22)
	Backsl uint64 // '\\' (0x5C)
	Open   uint64 // '{' (0x7B) or '[' (0x5B)
	Close  uint64 // '}' (0x7D) or ']' (0x5D)
}

// ScanState carries quote-parity, odd-backslash, and RFC-4180 CSV cell-start state across consecutive 64-byte blocks.
type ScanState struct {
	PrevInString uint64 // 0x0000000000000000 or 0xFFFFFFFFFFFFFFFF
	PrevEscaped  uint64 // 0 or 1 (1 when byte 63 of prior block was an unescaped '\\')
	NotCellStart bool   // CSV only: false at byte 0 or immediately after an unquoted delimiter / '\n' / '\r'
	pendingQuote bool   // CSV only: prior block ended on '"' closing/doubling candidate
}

// ResolveEscaped computes the bitmask of byte positions inside a 64-byte block that are escaped
// by an odd run of preceding backslashes in O(1) branchless carry arithmetic, updating state.PrevEscaped.
func ResolveEscaped(backsl uint64, state *ScanState) uint64 {
	if (backsl | state.PrevEscaped) == 0 {
		return 0
	}
	const (
		evenBits = 0x5555555555555555
		oddBits  = 0xAAAAAAAAAAAAAAAA
	)
	prev := state.PrevEscaped
	b := backsl &^ prev
	starts := b &^ (b << 1)
	evenSum, _ := bits.Add64(b, starts&evenBits, 0)
	oddSum, oddCarry := bits.Add64(b, starts&oddBits, 0)
	state.PrevEscaped = oddCarry
	return prev | ((evenSum ^ b) & oddBits) | ((oddSum ^ b) & evenBits)
}

// PrefixXOR64 computes the cumulative bitwise prefix XOR across all 64 bits of x.
func PrefixXOR64(x uint64) uint64 {
	x ^= x << 1
	x ^= x << 2
	x ^= x << 4
	x ^= x << 8
	x ^= x << 16
	x ^= x << 32
	return x
}

// ResolveJSONBlock resolves escaped quotes and returns the active in-string mask plus unquoted structural masks.
func ResolveJSONBlock(m BlockMasks, state *ScanState) (inStr, open, closeB, colons, commas, newlines uint64) {
	esc := ResolveEscaped(m.Backsl, state)
	q := m.Quotes &^ esc
	inStr = PrefixXOR64(q) ^ state.PrevInString
	state.PrevInString = uint64(int64(inStr) >> 63)
	notStr := ^inStr
	return inStr, m.Open & notStr, m.Close & notStr, m.Colons & notStr, m.Commas & notStr, m.Newlines & notStr
}

// ResolveSkipBlock resolves escaped quotes and returns the active in-string mask plus unquoted open/close masks.
func ResolveSkipBlock(m SkipMasks, state *ScanState) (inStr, open, closeB uint64) {
	esc := ResolveEscaped(m.Backsl, state)
	q := m.Quotes &^ esc
	inStr = PrefixXOR64(q) ^ state.PrevInString
	state.PrevInString = uint64(int64(inStr) >> 63)
	notStr := ^inStr
	return inStr, m.Open & notStr, m.Close & notStr
}

// ResolveCSVBlockBytes resolves RFC-4180 cell-start quote parity from a full BlockMasks struct.
func ResolveCSVBlockBytes(raw []byte, m BlockMasks, delim byte, state *ScanState) (inStr, delims, newlines uint64) {
	return ResolveCSVMasks(raw, CSVMasks{Quotes: m.Quotes, Newlines: m.Newlines, Delims: m.Commas}, delim, state)
}

// ResolveCSVMasks resolves RFC-4180 cell-start quote parity (ignoring stray quotes inside
// unquoted cells such as `5" nail`) and returns unquoted field delimiters and record newlines.
func ResolveCSVMasks(raw []byte, m CSVMasks, delim byte, state *ScanState) (inStr, delims, newlines uint64) {
	n := len(raw)
	if n == 0 {
		return 0, 0, 0
	}
	if state.PrevInString == 0 && m.Quotes == 0 {
		state.pendingQuote = false
		delims = m.Delims
		newlines = m.Newlines
		for k := n - 1; k >= 0; k-- {
			c := raw[k]
			if c == '\r' {
				continue
			}
			state.NotCellStart = !(c == delim || c == '\n')
			break
		}
		return 0, delims, newlines
	}
	if state.PrevInString != 0 && m.Quotes == 0 {
		if n < 64 {
			return ^uint64(0) >> uint(64-n), 0, 0
		}
		return ^uint64(0), 0, 0
	}

	// Branchless PrefixXOR64 fast path for clean 64B RFC-4180 blocks: verifies every 0->1 quote
	// transition sits at cell-start or doubled-quote position, falling back to scalar on stray mid-field quotes.
	if n == 64 && raw[63] != '\r' && delim != '"' {
		candInStr := PrefixXOR64(m.Quotes) ^ state.PrevInString
		openQ := m.Quotes & candInStr
		closeQ := m.Quotes &^ candInStr
		dCand := m.Delims &^ candInStr
		nlCand := m.Newlines &^ candInStr
		var validOpen uint64
		if state.PrevInString == 0 && (!state.NotCellStart || state.pendingQuote) {
			validOpen = 1
		}
		validOpen |= (dCand | nlCand | closeQ) << 1
		if (openQ &^ validOpen) == 0 {
			state.PrevInString = uint64(int64(candInStr) >> 63)
			state.pendingQuote = (closeQ >> 63) != 0
			state.NotCellStart = ((dCand | nlCand) >> 63) == 0
			return candInStr, dCand, nlCand
		}
	}

	inQ := state.PrevInString != 0
	atStart := !state.NotCellStart
	for i := 0; i < n; i++ {
		c := raw[i]
		bit := uint64(1) << uint(i)
		if inQ {
			if c == '"' {
				inQ = false
				atStart = false
				state.pendingQuote = true
			} else {
				inStr |= bit
			}
			continue
		}
		if state.pendingQuote {
			state.pendingQuote = false
			if c == '"' {
				inQ = true
				inStr |= bit
				continue
			}
		}
		if c == '"' && atStart {
			inQ = true
			inStr |= bit
			atStart = false
			continue
		}
		if c == delim {
			delims |= bit
			atStart = true
		} else if c == '\n' {
			newlines |= bit
			atStart = true
		} else if c == '\r' {
			// keep atStart unchanged across '\r'
		} else {
			atStart = false
		}
	}
	if inQ {
		state.PrevInString = ^uint64(0)
	} else {
		state.PrevInString = 0
	}
	state.NotCellStart = !atStart
	return inStr, delims, newlines
}

// ClassifyTail classifies a tail slice shorter than 64 bytes using exact scalar bit accumulation.
func ClassifyTail(b []byte, delim byte) BlockMasks {
	var m BlockMasks
	for i, c := range b {
		bit := uint64(1) << uint(i)
		switch c {
		case '"':
			m.Quotes |= bit
		case '\\':
			m.Backsl |= bit
		case '\n':
			m.Newlines |= bit
		case '{', '[':
			m.Open |= bit
		case '}', ']':
			m.Close |= bit
		case ':':
			m.Colons |= bit
		}
		if c == delim {
			m.Commas |= bit
		}
	}
	return m
}

// ClassifyCSVTail classifies a CSV/TSV tail slice shorter than 64 bytes.
func ClassifyCSVTail(b []byte, delim byte) CSVMasks {
	var m CSVMasks
	for i, c := range b {
		bit := uint64(1) << uint(i)
		if c == '"' {
			m.Quotes |= bit
		} else if c == '\n' {
			m.Newlines |= bit
		}
		if c == delim {
			m.Delims |= bit
		}
	}
	return m
}

// ClassifySkipTail classifies a JSON container-skip tail slice shorter than 64 bytes.
func ClassifySkipTail(b []byte) SkipMasks {
	var m SkipMasks
	for i, c := range b {
		bit := uint64(1) << uint(i)
		switch c {
		case '"':
			m.Quotes |= bit
		case '\\':
			m.Backsl |= bit
		case '{', '[':
			m.Open |= bit
		case '}', ']':
			m.Close |= bit
		}
	}
	return m
}

func classifySWAR64(p *[64]byte, delim byte) BlockMasks {
	var m BlockMasks
	bDelim := uint64(delim) * 0x0101010101010101
	for blk := range 8 {
		w := binary.LittleEndian.Uint64(p[blk*8:])
		wFold := w | 0x2020202020202020
		shift := uint(blk * 8)
		m.Quotes |= uint64(swarEqMask8(w, 0x2222222222222222)) << shift
		m.Backsl |= uint64(swarEqMask8(w, 0x5C5C5C5C5C5C5C5C)) << shift
		m.Newlines |= uint64(swarEqMask8(w, 0x0A0A0A0A0A0A0A0A)) << shift
		m.Open |= uint64(swarEqMask8(wFold, 0x7B7B7B7B7B7B7B7B)) << shift
		m.Close |= uint64(swarEqMask8(wFold, 0x7D7D7D7D7D7D7D7D)) << shift
		m.Colons |= uint64(swarEqMask8(w, 0x3A3A3A3A3A3A3A3A)) << shift
		m.Commas |= uint64(swarEqMask8(w, bDelim)) << shift
	}
	return m
}

func classifyCSVSWAR64(p *[64]byte, delim byte) CSVMasks {
	var m CSVMasks
	bDelim := uint64(delim) * 0x0101010101010101
	for blk := range 8 {
		w := binary.LittleEndian.Uint64(p[blk*8:])
		shift := uint(blk * 8)
		m.Quotes |= uint64(swarEqMask8(w, 0x2222222222222222)) << shift
		m.Newlines |= uint64(swarEqMask8(w, 0x0A0A0A0A0A0A0A0A)) << shift
		m.Delims |= uint64(swarEqMask8(w, bDelim)) << shift
	}
	return m
}

func classifySkipSWAR64(p *[64]byte) SkipMasks {
	var m SkipMasks
	for blk := range 8 {
		w := binary.LittleEndian.Uint64(p[blk*8:])
		wFold := w | 0x2020202020202020
		shift := uint(blk * 8)
		m.Quotes |= uint64(swarEqMask8(w, 0x2222222222222222)) << shift
		m.Backsl |= uint64(swarEqMask8(w, 0x5C5C5C5C5C5C5C5C)) << shift
		m.Open |= uint64(swarEqMask8(wFold, 0x7B7B7B7B7B7B7B7B)) << shift
		m.Close |= uint64(swarEqMask8(wFold, 0x7D7D7D7D7D7D7D7D)) << shift
	}
	return m
}

func swarEqMask8(w, broadcast uint64) uint8 {
	x := w ^ broadcast
	nz7 := ((x & 0x7F7F7F7F7F7F7F7F) + 0x7F7F7F7F7F7F7F7F) | x
	hi := ^nz7 & 0x8080808080808080
	return uint8((hi * 0x0002040810204081) >> 56)
}
