package simd

import (
	"math/rand/v2"
	"testing"
)

func TestSIMDMatchesSWARAndTail(t *testing.T) {
	delims := []byte{',', '\t', '|'}
	rng := rand.New(rand.NewPCG(42, 1337))
	alphabet := []byte{'"', '\\', '\n', '{', '[', '}', ']', ':', ',', '\t', ' ', 'a', '0', 0x00, 0xFF}

	for _, delim := range delims {
		// 1. Single-byte position sweep across all 64 lanes for every structural character:
		for lane := range 64 {
			for _, ch := range alphabet {
				var blk [64]byte
				for i := range blk {
					blk[i] = 'x'
				}
				blk[lane] = ch
				got := ClassifyBlock64(&blk, delim)
				want := classifySWAR64(&blk, delim)
				if got != want {
					t.Fatalf("lane=%d ch=%q delim=%q: SIMD=%+v != SWAR=%+v", lane, ch, delim, got, want)
				}
			}
		}

		// 2. Random dense structural blocks:
		for iter := range 2000 {
			var blk [64]byte
			for i := range blk {
				blk[i] = alphabet[rng.IntN(len(alphabet))]
			}
			got := ClassifyBlock64(&blk, delim)
			want := classifySWAR64(&blk, delim)
			if got != want {
				t.Fatalf("iter=%d delim=%q: SIMD=%+v != SWAR=%+v", iter, delim, got, want)
			}
		}
	}
}

func TestResolveEscapedBoundaryStraddle(t *testing.T) {
	// Case 1: Odd backslash at byte 63 escapes quote at byte 0 of next block.
	var b0, b1 [64]byte
	for i := range 64 {
		b0[i] = 'a'
		b1[i] = 'a'
	}
	b0[0] = '"'
	b0[63] = '\\'
	b1[0] = '"'  // escaped quote!
	b1[10] = ',' // still inside string!
	b1[20] = '"' // real closing quote!
	b1[21] = ',' // real unquoted comma!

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

	// Case 2: Even double-backslash at bytes 62..63 does NOT escape quote at byte 0 of next block!
	b0[62] = '\\'
	b0[63] = '\\'
	st = ScanState{}
	ResolveJSONBlock(ClassifyBlock64(&b0, ','), &st)
	if st.PrevEscaped != 0 {
		t.Fatalf("double backslash at 62..63 left PrevEscaped=%d, want 0", st.PrevEscaped)
	}
	_, _, _, _, commas1b, _ := ResolveJSONBlock(ClassifyBlock64(&b1, ','), &st)
	// Now b1[0] closes the string, so b1[10] is an unquoted comma!
	if (commas1b & (uint64(1) << 10)) == 0 {
		t.Fatalf("expected b1[10] comma to be unquoted after closing quote at b1[0], got 0x%x", commas1b)
	}
}

func TestResolveCSVDoubledQuoteStraddle(t *testing.T) {
	// Quoted CSV field opens at cell start (after comma at b0[1]), has doubled quote "" straddling b0[63] and b1[0],
	// then embedded comma at b1[5], closes at b1[8], comma at b1[9].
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
	})
}
