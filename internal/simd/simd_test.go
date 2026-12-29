package simd

import (
	"math/bits"
	"math/rand/v2"
	"testing"
)

func referenceResolveEscaped(backsl uint64, state *ScanState) uint64 {
	if (backsl | state.PrevEscaped) == 0 {
		return 0
	}
	escaped := state.PrevEscaped
	rem := backsl &^ escaped
	var nextEsc uint64
	for rem != 0 {
		pos := bits.TrailingZeros64(rem)
		if pos == 63 {
			nextEsc = 1
			break
		}
		escaped |= uint64(1) << (pos + 1)
		rem &^= uint64(3) << pos
	}
	state.PrevEscaped = nextEsc
	return escaped
}

func referenceResolveCSV(raw []byte, delim byte, state *ScanState) (inStr, delims, newlines uint64) {
	inQ := state.PrevInString != 0
	atStart := !state.NotCellStart
	for i := 0; i < len(raw); i++ {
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

func TestSIMDMatchesSWARAndTail(t *testing.T) {
	delims := []byte{',', '\t', '|'}
	rng := rand.New(rand.NewPCG(42, 1337))
	alphabet := []byte{'"', '\\', '\n', '{', '[', '}', ']', ':', ',', '\t', ' ', 'a', '0', '\r', 0x00, 0xFF, 0x5B ^ 0x20, 0x7D ^ 0x20}

	for _, delim := range delims {
		for lane := range 64 {
			for _, ch := range alphabet {
				var blk [64]byte
				for i := range blk {
					blk[i] = 'x'
				}
				blk[lane] = ch
				got := ClassifyBlock64(&blk, delim)
				want := ClassifyTail(blk[:], delim)
				if got != want {
					t.Fatalf("lane=%d ch=%q delim=%q: SIMD=%+v != Tail=%+v", lane, ch, delim, got, want)
				}
				if sw := classifySWAR64(&blk, delim); got != sw {
					t.Fatalf("lane=%d ch=%q delim=%q: SIMD=%+v != SWAR=%+v", lane, ch, delim, got, sw)
				}
				gotCSV := ClassifyCSVBlock64(&blk, delim)
				wantCSV := ClassifyCSVTail(blk[:], delim)
				if gotCSV != wantCSV || gotCSV != classifyCSVSWAR64(&blk, delim) {
					t.Fatalf("lane=%d ch=%q delim=%q: CSV=%+v want=%+v", lane, ch, delim, gotCSV, wantCSV)
				}
				gotSkip := ClassifySkipBlock64(&blk)
				wantSkip := ClassifySkipTail(blk[:])
				if gotSkip != wantSkip || gotSkip != classifySkipSWAR64(&blk) {
					t.Fatalf("lane=%d ch=%q: Skip=%+v want=%+v", lane, ch, gotSkip, wantSkip)
				}
			}
		}

		for iter := range 3000 {
			var blk [64]byte
			for i := range blk {
				blk[i] = alphabet[rng.IntN(len(alphabet))]
			}
			got := ClassifyBlock64(&blk, delim)
			want := ClassifyTail(blk[:], delim)
			if got != want || got != classifySWAR64(&blk, delim) {
				t.Fatalf("iter=%d delim=%q: SIMD=%+v != want=%+v", iter, delim, got, want)
			}
			if ClassifyCSVBlock64(&blk, delim) != ClassifyCSVTail(blk[:], delim) {
				t.Fatalf("iter=%d CSV mismatch", iter)
			}
			if ClassifySkipBlock64(&blk) != ClassifySkipTail(blk[:]) {
				t.Fatalf("iter=%d Skip mismatch", iter)
			}
		}
	}
}

func TestBranchlessResolveEscapedAndCSVEquivalence(t *testing.T) {
	rng := rand.New(rand.NewPCG(99, 2026))
	var stFast, stRef ScanState
	patterns := []uint64{0, 1, ^uint64(0), ^uint64(1), 0x5555555555555555, 0xAAAAAAAAAAAAAAAA, 1 << 63, 3 << 62, 7 << 61}
	for iter := range 10000 {
		var mask uint64
		if iter < len(patterns) {
			mask = patterns[iter]
		} else {
			mask = rng.Uint64() & (rng.Uint64() | rng.Uint64())
		}
		got := ResolveEscaped(mask, &stFast)
		want := referenceResolveEscaped(mask, &stRef)
		if got != want || stFast != stRef {
			t.Fatalf("iter=%d mask=0x%x: got=(0x%x, %+v) want=(0x%x, %+v)", iter, mask, got, stFast, want, stRef)
		}
	}

	csvAlpha := []byte{'"', ',', '\n', '\r', 'a', '5', ' '}
	stFast = ScanState{}
	stRef = ScanState{}
	for iter := range 5000 {
		var blk [64]byte
		for i := range blk {
			blk[i] = csvAlpha[rng.IntN(len(csvAlpha))]
		}
		cm := ClassifyCSVBlock64(&blk, ',')
		in1, d1, n1 := ResolveCSVMasks(blk[:], cm, ',', &stFast)
		in2, d2, n2 := referenceResolveCSV(blk[:], ',', &stRef)
		if in1 != in2 || d1 != d2 || n1 != n2 || stFast != stRef {
			t.Fatalf("CSV iter=%d:\ngot =(%x, %x, %x, %+v)\nwant=(%x, %x, %x, %+v)\nraw=%q",
				iter, in1, d1, n1, stFast, in2, d2, n2, stRef, blk[:])
		}
	}
}

func TestResolveEscapedBoundaryStraddle(t *testing.T) {
	var b0, b1 [64]byte
	for i := range 64 {
		b0[i] = 'a'
		b1[i] = 'a'
	}
	b0[0] = '"'
	b0[63] = '\\'
	b1[0] = '"'
	b1[10] = ','
	b1[20] = '"'
	b1[21] = ','

	var st ScanState
	_, _, _, _, commas0, _ := ResolveJSONBlock(ClassifyBlock64(&b0, ','), &st)
	if commas0 != 0 || st.PrevInString == 0 || st.PrevEscaped != 1 {
		t.Fatalf("after b0: commas0=%x PrevInString=%x PrevEscaped=%d", commas0, st.PrevInString, st.PrevEscaped)
	}
	_, _, _, _, commas1, _ := ResolveJSONBlock(ClassifyBlock64(&b1, ','), &st)
	wantCommas1 := uint64(1) << 21
	if commas1 != wantCommas1 {
		t.Fatalf("after b1: commas1=0x%x, want 0x%x", commas1, wantCommas1)
	}

	b0[62] = '\\'
	b0[63] = '\\'
	st = ScanState{}
	ResolveJSONBlock(ClassifyBlock64(&b0, ','), &st)
	if st.PrevEscaped != 0 {
		t.Fatalf("double backslash at 62..63 left PrevEscaped=%d, want 0", st.PrevEscaped)
	}
	_, _, _, _, commas1b, _ := ResolveJSONBlock(ClassifyBlock64(&b1, ','), &st)
	if (commas1b & (uint64(1) << 10)) == 0 {
		t.Fatalf("expected b1[10] comma to be unquoted after closing quote at b1[0], got 0x%x", commas1b)
	}
}

func TestResolveCSVDoubledQuoteStraddle(t *testing.T) {
	var b0, b1 [64]byte
	for i := range 64 {
		b0[i] = 'x'
		b1[i] = 'y'
	}
	b0[1] = ','
	b0[2] = '"'
	b0[63] = '"'
	b1[0] = '"'
	b1[5] = ','
	b1[8] = '"'
	b1[9] = ','

	var st ScanState
	_, d0, _ := ResolveCSVBlockBytes(b0[:], ClassifyBlock64(&b0, ','), ',', &st)
	if d0 != (uint64(1) << 1) {
		t.Fatalf("unexpected delim in b0: 0x%x", d0)
	}
	_, d1, _ := ResolveCSVBlockBytes(b1[:], ClassifyBlock64(&b1, ','), ',', &st)
	want := uint64(1) << 9
	if d1 != want {
		t.Fatalf("CSV straddle delims=0x%x, want 0x%x", d1, want)
	}
}

func FuzzSIMDClassifier(f *testing.F) {
	f.Add(make([]byte, 64), byte(','))
	f.Add([]byte(`{"a":"hello \"world\"","b":[1,2,3],"c":{"nested":true}}`+"\n12345678"), byte(','))
	f.Fuzz(func(t *testing.T, data []byte, delim byte) {
		if len(data) < 64 {
			return
		}
		blk := (*[64]byte)(data[:64])
		got := ClassifyBlock64(blk, delim)
		want := classifySWAR64(blk, delim)
		if got != want {
			t.Fatalf("SIMD != SWAR: got=%+v want=%+v", got, want)
		}
		if ClassifyCSVBlock64(blk, delim) != classifyCSVSWAR64(blk, delim) {
			t.Fatalf("CSV SIMD != SWAR")
		}
		if ClassifySkipBlock64(blk) != classifySkipSWAR64(blk) {
			t.Fatalf("Skip SIMD != SWAR")
		}
	})
}
