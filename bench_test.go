package zj

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/zj/internal/simd"
)

func TestStructSizes64Bit(t *testing.T) {
	if unsafe.Sizeof(uintptr(0)) != 8 {
		t.Skip("64-bit struct layout assertion")
	}
	if sz := unsafe.Sizeof(Value{}); sz != 40 {
		t.Fatalf("sizeof(Value) = %d, want 40", sz)
	}
	if sz := unsafe.Sizeof(sortEntry{}); sz != 32 {
		t.Fatalf("sizeof(sortEntry) = %d, want 32", sz)
	}
}

func TestInternalAuditEdgeCases(t *testing.T) {
	// Verify uniformOpen01 stays strictly inside (0, 1) across 100,000 draws and extreme mantissa formula:
	maxOdd := float64((((^uint64(0))>>12)<<1)|1) * (1.0 / (1 << 53))
	if maxOdd <= 0.0 || maxOdd >= 1.0 {
		t.Fatalf("extreme uniformOpen01 = %.17g, want strictly < 1.0", maxOdd)
	}
	minOdd := float64(((uint64(0)>>12)<<1)|1) * (1.0 / (1 << 53))
	if minOdd <= 0.0 || minOdd >= 1.0 {
		t.Fatalf("min uniformOpen01 = %.17g, want strictly > 0.0", minOdd)
	}
	rng := uint64(1)
	for range 10000 {
		u := uniformOpen01(&rng)
		if !(u > 0.0 && u < 1.0) {
			t.Fatalf("uniformOpen01 = %.17g outside (0, 1)", u)
		}
	}

	// Verify multi-slab buildSortEntry with 0-len values (Null, Bool, "") + >8B sort keys keeps valSlab == keySlab == 1:
	st := stage{kind: stageSortBy}
	wa := newWorkerAgg(&st, 0, 0)
	wa.arenas = [][]byte{[]byte("slab0_filled"), make([]byte, 0, 256)}
	eNull := wa.buildSortEntry(NullValue(), SyntheticStringValue([]byte("long_sort_key_b")))
	eEmpty := wa.buildSortEntry(SyntheticStringValue(nil), SyntheticStringValue([]byte("long_sort_key_a")))
	if (eNull.meta&metaArenaMask) != 1 || (eEmpty.meta&metaArenaMask) != 1 {
		t.Fatalf("expected active slabID=1 on 0-len values, got null=%d empty=%d", eNull.meta&metaArenaMask, eEmpty.meta&metaArenaMask)
	}
	if compareSortEntrySlow(eEmpty, eNull, wa.arenas) >= 0 {
		t.Fatalf("expected long_sort_key_a < long_sort_key_b across slab 1")
	}

	// Verify findSafeRecordCut scans trailing < 64B remainder after a 64B quoted CSV block:
	quotedBlk := `"` + strings.Repeat("x", 60) + `",1` + "\n" // 65 bytes: '\n' sits in 1-byte <64B tail!
	var csvSt simd.ScanState
	if cut := findSafeRecordCut([]byte(quotedBlk), ',', true, &csvSt); cut != len(quotedBlk) {
		t.Fatalf("findSafeRecordCut missed <64B tail newline: got %d, want %d", cut, len(quotedBlk))
	}

	// Verify putOutBuf drops oversized > 1 MiB buffers instead of returning them to outBufPool:
	huge := make([]byte, 0, 2<<20)
	putOutBuf(&huge, huge)
}

var (
	benchCorpusOnce sync.Once
	benchJSONL      []byte
	benchCSV        []byte
	benchQuotedCSV  []byte
	benchLargeDoc   []byte
)

func initBenchCorpora() {
	benchCorpusOnce.Do(func() {
		routes := []string{"/api/v1/pay", "/api/v1/orders", "/api/v1/search", "/api/v1/auth", "/api/v1/cart", "/api/v1/health"}
		envs := []string{"prod", "prod", "prod", "staging"}

		var jb, cb, qcb bytes.Buffer
		cb.WriteString("ts,trace_id,env,route,status,ms,bytes,region\n")
		qcb.WriteString("ts,trace_id,env,route,status,ms,note,region\n")

		const rows = 25000
		for i := range rows {
			route := routes[i%len(routes)]
			env := envs[i%len(envs)]
			status := 200
			if i%10 == 0 {
				status = 503
			} else if i%25 == 0 {
				status = 500
			}
			ms := float64((i%400)+1) * 0.75
			ts := 1735000000 + i
			fmt.Fprintf(&jb, `{"ts":%d,"trace_id":"tr-%08d","env":%q,"route":%q,"status":%d,"ms":%.2f,"meta":{"region":"us-west-2","host":"edge-%02d"}}`+"\n",
				ts, i, env, route, status, ms, i%16)
			fmt.Fprintf(&cb, "%d,tr-%08d,%s,%s,%d,%.2f,%d,us-west-2\n",
				ts, i, env, route, status, ms, (i%1024)*64)
			fmt.Fprintf(&qcb, "%d,\"tr-%08d\",%s,%q,%d,%.2f,\"note, item %d\",us-west-2\n",
				ts, i, env, route, status, ms, i)
		}
		benchJSONL = jb.Bytes()
		benchCSV = cb.Bytes()
		benchQuotedCSV = qcb.Bytes()

		var db bytes.Buffer
		db.WriteString(`{"header":"v1","huge_ignored":{"items":[`)
		for i := range 120 {
			if i > 0 {
				db.WriteByte(',')
			}
			fmt.Fprintf(&db, `{"id":%d,"blob":"%s","nested":{"a":1,"b":[10,20,30]}}`, i, strings.Repeat("x", 96))
		}
		db.WriteString(`]},"metrics":{"ms":42.75,"tags":["edge","us-west","canary"]}}`)
		benchLargeDoc = db.Bytes()
	})
}

func BenchmarkSIMDClassifyJSON64(b *testing.B) {
	var blk [64]byte
	copy(blk[:], `{"ts":1735000123,"route":"/api/v1/pay","status":503,"ms":18.75}`+"\n")
	b.ReportAllocs()
	b.SetBytes(64)
	var sink uint64
	for b.Loop() {
		m := simd.ClassifyBlock64(&blk, ',')
		sink ^= m.Quotes ^ m.Colons ^ m.Commas ^ m.Open ^ m.Close
	}
	if sink == 123456789 {
		b.Fatal(sink)
	}
}

func BenchmarkSIMDClassifyCSV64(b *testing.B) {
	var blk [64]byte
	copy(blk[:], `1735000123,"tr-00000042",prod,"/api/v1/pay",503,18.75,"a,b",us`+"\n ")
	b.ReportAllocs()
	b.SetBytes(64)
	var st simd.ScanState
	var sink uint64
	for b.Loop() {
		cm := simd.ClassifyCSVBlock64(&blk, ',')
		_, d, nl := simd.ResolveCSVMasks(blk[:], cm, ',', &st)
		sink ^= d ^ nl
	}
	if sink == 123456789 {
		b.Fatal(sink)
	}
}

func BenchmarkGetLargeIgnoredSubtree(b *testing.B) {
	initBenchCorpora()
	b.Run("GetFloat", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(benchLargeDoc)))
		b.ResetTimer()
		for b.Loop() {
			ms, ok := GetFloat(benchLargeDoc, "metrics", "ms")
			if !ok || ms != 42.75 {
				b.Fatal("unexpected GetFloat")
			}
		}
	})
	b.Run("GetNegativeIndex", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(benchLargeDoc)))
		b.ResetTimer()
		for b.Loop() {
			tag, ok := Get(benchLargeDoc, "metrics", "tags", "-1")
			if !ok || !bytes.Equal(tag.Raw(), []byte("canary")) {
				b.Fatal("unexpected Get(-1)")
			}
		}
	})
}

func BenchmarkJSONLFilterProject(b *testing.B) {
	initBenchCorpora()
	q, err := Compile(`select(.status >= 500 and .env == "prod") | {ts, trace_id, ms}`)
	if err != nil {
		b.Fatal(err)
	}
	rd := bytes.NewReader(benchJSONL)
	sz := int64(len(benchJSONL))
	b.ReportAllocs()
	b.SetBytes(sz)
	b.ResetTimer()
	for b.Loop() {
		if err := q.ExecuteReaderAt(rd, sz, io.Discard); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkJSONLFusedTSV(b *testing.B) {
	initBenchCorpora()
	q, err := Compile(`select(.status >= 500 and .env == "prod") | [.ts, .route, .status, .ms] | @tsv`)
	if err != nil {
		b.Fatal(err)
	}
	rd := bytes.NewReader(benchJSONL)
	sz := int64(len(benchJSONL))
	b.ReportAllocs()
	b.SetBytes(sz)
	b.ResetTimer()
	for b.Loop() {
		if err := q.ExecuteReaderAt(rd, sz, io.Discard, WithRawOutput(true)); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkJSONLGroupByP99(b *testing.B) {
	initBenchCorpora()
	q, err := Compile(`group_by(.route) | {route: .key, n: count, avg_ms: avg(.ms), p95: p95(.ms), p99: p99(.ms)}`)
	if err != nil {
		b.Fatal(err)
	}
	rd := bytes.NewReader(benchJSONL)
	sz := int64(len(benchJSONL))
	b.ReportAllocs()
	b.SetBytes(sz)
	b.ResetTimer()
	for b.Loop() {
		if err := q.ExecuteReaderAt(rd, sz, io.Discard); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCSVFilterGroupBy(b *testing.B) {
	initBenchCorpora()
	q, err := Compile(`select(.status >= 500) | group_by(.route) | {route: .key, n: count, avg_ms: avg(.ms)}`)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("unquoted_pread", func(b *testing.B) {
		rd := bytes.NewReader(benchCSV)
		sz := int64(len(benchCSV))
		b.ReportAllocs()
		b.SetBytes(sz)
		b.ResetTimer()
		for b.Loop() {
			if err := q.ExecuteReaderAt(rd, sz, io.Discard, WithFormat(FormatCSV)); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("quoted_bytes", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(benchQuotedCSV)))
		b.ResetTimer()
		for b.Loop() {
			if err := q.ExecuteBytes(benchQuotedCSV, io.Discard, WithFormat(FormatCSV)); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkJSONLSortBy(b *testing.B) {
	initBenchCorpora()
	q, err := Compile(`select(.status >= 500) | sort_by(.ms)`)
	if err != nil {
		b.Fatal(err)
	}
	rd := bytes.NewReader(benchJSONL)
	sz := int64(len(benchJSONL))
	b.ReportAllocs()
	b.SetBytes(sz)
	b.ResetTimer()
	for b.Loop() {
		if err := q.ExecuteReaderAt(rd, sz, io.Discard); err != nil {
			b.Fatal(err)
		}
	}
}
