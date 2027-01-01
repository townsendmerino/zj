package zj_test

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/zj"
)

type jitterChunkReader struct {
	data []byte
	pos  int
	step int
}

func (r *jitterChunkReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := min(len(p), min(r.step, len(r.data)-r.pos))
	copy(p[:n], r.data[r.pos:r.pos+n])
	r.pos += n
	return n, nil
}

type slowFirstFlushWriter struct {
	buf   bytes.Buffer
	calls atomic.Int64
}

func (w *slowFirstFlushWriter) Write(p []byte) (int, error) {
	if w.calls.Add(1) <= 2 {
		time.Sleep(2 * time.Millisecond)
	}
	return w.buf.Write(p)
}

// Finding 1 + 8D: ExecuteStream reorder-window permit-acquisition order (zero deadlock) & 2 MiB initCarry slicing.
func TestAudit1_ExecuteStreamReorderWindowNoDeadlock(t *testing.T) {
	var jb, cb bytes.Buffer
	cb.WriteString("k,v\n")
	// ~3.4 MiB JSONL (>= 12 x 264 KiB agg chunks, >= 4 x 1 MiB stream chunks) & ~2.5 MiB CSV
	for i := range 55000 {
		fmt.Fprintf(&jb, `{"k":"g%d","v":%d,"pad":"0123456789abcdef0123456789"}`+"\n", i%5, i+1)
		fmt.Fprintf(&cb, "g%d,%d\n", i%5, i+1)
	}
	jsonlBytes := jb.Bytes()
	csvBytes := cb.Bytes()

	cases := []struct {
		name  string
		query string
		data  []byte
		opts  []zj.Option
	}{
		{
			name:  "non_reducer_tight_window_w2_mem512k",
			query: `select(.v > 0) | .v`,
			data:  jsonlBytes,
			opts:  []zj.Option{zj.WithWorkers(2), zj.WithMaxMemory(512 << 10)},
		},
		{
			name:  "non_reducer_tight_window_w4_mem300k",
			query: `select(.v > 0) | .v`,
			data:  jsonlBytes,
			opts:  []zj.Option{zj.WithWorkers(4), zj.WithMaxMemory(300 << 10)},
		},
		{
			name:  "order_sensitive_agg_w2",
			query: `group_by(.k) | {k: .key, n: count, s: sum(.v)}`,
			data:  jsonlBytes,
			opts:  []zj.Option{zj.WithWorkers(2)},
		},
		{
			name:  "order_sensitive_agg_csv_w2_mem600k",
			query: `group_by(.k) | {k: .key, n: count, s: sum(.v)}`,
			data:  csvBytes,
			opts:  []zj.Option{zj.WithFormat(zj.FormatCSV), zj.WithWorkers(2), zj.WithMaxMemory(600 << 10)},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q, err := zj.Compile(tc.query)
			if err != nil {
				t.Fatal(err)
			}
			var want bytes.Buffer
			if err := q.ExecuteBytes(tc.data, &want, tc.opts...); err != nil {
				t.Fatalf("ExecuteBytes: %v", err)
			}

			done := make(chan error, 1)
			sw := &slowFirstFlushWriter{}
			go func() {
				jr := &jitterChunkReader{data: tc.data, step: 131071}
				done <- q.ExecuteStream(jr, sw, tc.opts...)
			}()

			select {
			case err := <-done:
				if err != nil {
					t.Fatalf("ExecuteStream failed: %v", err)
				}
			case <-time.After(10 * time.Second):
				t.Fatal("ExecuteStream deadlocked in reorder window")
			}

			if !bytes.Equal(sw.buf.Bytes(), want.Bytes()) {
				t.Fatalf("ExecuteStream output mismatch (got %d bytes, want %d bytes)", sw.buf.Len(), want.Len())
			}
		})
	}
}

// Finding 2: execMultiLineJSONStreamInto leading .[] stage-index transition & phantom record suppression.
func TestAudit2_MultiLineJSONStreamLeadingIterAndPhantomRecords(t *testing.T) {
	prefixes := []struct {
		name      string
		prefix    string
		wantPlus1 string
		wantCnt   string
		wantSum   string
	}{
		{"empty_obj_before_array", "{}\n[1, 2]\n", "2\n3\n", "2\n", "3\n"},
		{"nonempty_obj_before_array", "{\"a\": 10}\n[1, 2]\n", "11\n2\n3\n", "3\n", "13\n"},
		{"scalar_before_array", "123\n[1, 2]\n", "2\n3\n", "2\n", "3\n"},
		{"array_then_obj_then_array", "[\n  1,\n  2\n]\n{\n  \"a\": 10\n}\n[\n  4\n]\n", "2\n3\n11\n5\n", "4\n", "17\n"},
	}

	queries := []struct {
		q   string
		sel func(p struct {
			name      string
			prefix    string
			wantPlus1 string
			wantCnt   string
			wantSum   string
		}) string
	}{
		{`.[] | . + 1`, func(p struct{ name, prefix, wantPlus1, wantCnt, wantSum string }) string { return p.wantPlus1 }},
		{`.[] | count`, func(p struct{ name, prefix, wantPlus1, wantCnt, wantSum string }) string { return p.wantCnt }},
		{`.[] | sum(.)`, func(p struct{ name, prefix, wantPlus1, wantCnt, wantSum string }) string { return p.wantSum }},
	}

	// Pad with > 2.2 MiB of trailing whitespace so ExecuteReaderAt (> 64 KiB) and ExecuteStream (> 2 MiB)
	// exercise execMultiLineJSONStreamInto directly instead of delegating small inputs to ExecuteBytes.
	bigPad := strings.Repeat(" \n", (1150 << 10))

	for _, pf := range prefixes {
		small := []byte(pf.prefix)
		large := []byte(pf.prefix + bigPad)
		for _, qc := range queries {
			q, err := zj.Compile(qc.q)
			if err != nil {
				t.Fatal(err)
			}
			want := qc.sel(pf)
			for _, fm := range []zj.Format{zj.FormatJSON, zj.FormatAuto} {
				var outB, outRA, outSt bytes.Buffer
				if err := q.ExecuteBytes(small, &outB, zj.WithFormat(fm)); err != nil {
					t.Fatalf("%s/%s ExecuteBytes(fmt=%v): %v", pf.name, qc.q, fm, err)
				}
				if outB.String() != want {
					t.Fatalf("%s/%s ExecuteBytes(fmt=%v) = %q, want %q", pf.name, qc.q, fm, outB.String(), want)
				}
				if err := q.ExecuteReaderAt(bytes.NewReader(large), int64(len(large)), &outRA, zj.WithFormat(fm)); err != nil {
					t.Fatalf("%s/%s ExecuteReaderAt(fmt=%v): %v", pf.name, qc.q, fm, err)
				}
				if outRA.String() != want {
					t.Fatalf("%s/%s ExecuteReaderAt(fmt=%v) = %q, want %q", pf.name, qc.q, fm, outRA.String(), want)
				}
				if err := q.ExecuteStream(&jitterChunkReader{data: large, step: 262139}, &outSt, zj.WithFormat(fm)); err != nil {
					t.Fatalf("%s/%s ExecuteStream(fmt=%v): %v", pf.name, qc.q, fm, err)
				}
				if outSt.String() != want {
					t.Fatalf("%s/%s ExecuteStream(fmt=%v) = %q, want %q", pf.name, qc.q, fm, outSt.String(), want)
				}
			}
		}
	}

	// Verify malformed multi-line containers never emit interior keys/values as phantom top-level records:
	malformedDoc := "{\n  \"phantom\": 1,\n  \"bad\": [1, 2}\n}\n{\"good\": 99}\n" +
		"[\n  \"phantom_elem\",\n  {\"bad_inner\": 1]\n]\n[\"ok\"]\n"
	malformedLarge := []byte(malformedDoc + bigPad)
	qIdent, err := zj.Compile(`.`)
	if err != nil {
		t.Fatal(err)
	}
	const wantClean = "{\"good\":99}\n[\"ok\"]\n"
	for _, runFn := range []struct {
		name string
		exec func(*bytes.Buffer) error
	}{
		{"ExecuteBytes", func(b *bytes.Buffer) error {
			return qIdent.ExecuteBytes([]byte(malformedDoc), b, zj.WithFormat(zj.FormatJSON))
		}},
		{"ExecuteReaderAt", func(b *bytes.Buffer) error {
			return qIdent.ExecuteReaderAt(bytes.NewReader(malformedLarge), int64(len(malformedLarge)), b, zj.WithFormat(zj.FormatJSON))
		}},
		{"ExecuteStream", func(b *bytes.Buffer) error {
			return qIdent.ExecuteStream(&jitterChunkReader{data: malformedLarge, step: 131071}, b, zj.WithFormat(zj.FormatJSON))
		}},
	} {
		var out bytes.Buffer
		if err := runFn.exec(&out); err != nil {
			t.Fatalf("phantom test %s: %v", runFn.name, err)
		}
		if out.String() != wantClean {
			t.Fatalf("phantom test %s emitted phantom records:\ngot:  %q\nwant: %q", runFn.name, out.String(), wantClean)
		}
	}
}

// Finding 3: Session sort_by/reverse arena reuse, WithMaxMemory slab accounting, >65,536 slab-ID safety,
// rollback memory leak prevention, and post-Finish() error guard.
func TestAudit3_SessionArenaReuseSlabWrapRollbackAndPostFinish(t *testing.T) {
	// 1. 1,200 small files in a Session with WithMaxMemory(1<<20) share one 64 KiB slab and succeed:
	for _, qStr := range []string{`sort_by(.x) | .x`, `reverse | .x`} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		sess := q.NewSession(&out, zj.WithMaxMemory(1<<20), zj.WithWorkers(4))
		for i := range 1200 {
			rec := []byte(fmt.Sprintf(`{"x":%d}`+"\n", 1200-i))
			if err := sess.ExecuteBytes(rec); err != nil {
				t.Fatalf("%s small file %d under 1 MiB maxMemory failed: %v", qStr, i, err)
			}
		}
		if err := sess.Finish(); err != nil {
			t.Fatalf("%s Finish failed: %v", qStr, err)
		}
		lines := strings.Split(strings.TrimSuffix(out.String(), "\n"), "\n")
		if len(lines) != 1200 {
			t.Fatalf("%s emitted %d lines, want 1200", qStr, len(lines))
		}
		if strings.HasPrefix(qStr, "sort_by") && (lines[0] != "1" || lines[1199] != "1200") {
			t.Fatalf("sort_by session wrong endpoints: first=%q last=%q", lines[0], lines[1199])
		}
		if strings.HasPrefix(qStr, "reverse") && (lines[0] != "1" || lines[1199] != "1200") {
			t.Fatalf("reverse session wrong endpoints: first=%q last=%q", lines[0], lines[1199])
		}
	}

	// 2. Feeding > 1 MiB of sort_by records across small files into a Session with WithMaxMemory(1<<20) must return ErrLimitExceeded:
	{
		qSort, _ := zj.Compile(`sort_by(.s)`)
		sess := qSort.NewSession(io.Discard, zj.WithMaxMemory(1<<20))
		payload := strings.Repeat("A", 1024)
		var hitLimit bool
		for i := range 1500 {
			rec := []byte(fmt.Sprintf(`{"id":%d,"s":%q}`+"\n", i, payload))
			if err := sess.ExecuteBytes(rec); errors.Is(err, zj.ErrLimitExceeded) {
				hitLimit = true
				break
			} else if err != nil {
				t.Fatalf("unexpected error before ErrLimitExceeded: %v", err)
			}
		}
		if !hitLimit {
			t.Fatal("expected ErrLimitExceeded when Session sort_by arenas exceed WithMaxMemory(1<<20)")
		}
	}

	// 3. > 65,536 (66,000) distinct inputs in a Session for sort_by and reverse never wrap uint16 0xFFFF slab IDs:
	for _, qStr := range []string{`sort_by(.k) | .v`, `reverse | .v`} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		sess := q.NewSession(&out, zj.WithRawOutput(true))
		const nFiles = 66000
		for i := range nFiles {
			// Use >8-byte sort keys so compareSortEntrySlow / unpackArenaValue dereference arena offsets on every item.
			rec := []byte(fmt.Sprintf(`{"k":"key_prefix_%06d","v":"val_%06d"}`+"\n", nFiles-1-i, i))
			if err := sess.ExecuteBytes(rec); err != nil {
				t.Fatalf("%s file %d: %v", qStr, i, err)
			}
		}
		if err := sess.Finish(); err != nil {
			t.Fatalf("%s 66,000-file Finish: %v", qStr, err)
		}
		lines := strings.Split(strings.TrimSuffix(out.String(), "\n"), "\n")
		if len(lines) != nFiles {
			t.Fatalf("%s emitted %d lines, want %d", qStr, len(lines), nFiles)
		}
		// Both queries reverse 0..65999 -> val_065999 first, val_000000 last!
		if lines[0] != "val_065999" || lines[nFiles-1] != "val_000000" || lines[65536] != fmt.Sprintf("val_%06d", nFiles-1-65536) {
			t.Fatalf("%s slab wraparound corruption: [0]=%q [65536]=%q [last]=%q",
				qStr, lines[0], lines[65536], lines[nFiles-1])
		}
	}

	// 4. Rollback memory-leak check across multiLineJSONError / errEmbeddedCSVNewline in Session:
	{
		var mlFile bytes.Buffer
		for i := range 1400 { // > 70 KiB single-line JSONL prefix so ExecuteReaderAt starts in parallel JSONL mode
			fmt.Fprintf(&mlFile, `{"id":%d,"pad":"0123456789abcdef0123456789abcdef0123456789"}`+"\n", i)
		}
		mlFile.WriteString("{\n  \"id\": 99999,\n  \"pad\": \"pretty\"\n}\n")
		mlBytes := mlFile.Bytes()

		for _, qStr := range []string{`limit(50000) | count`, `sort_by(.id) | count`, `reverse | count`} {
			q, err := zj.Compile(qStr)
			if err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			// 4 MiB maxMemory is plenty for 10 x 1,401 records (~750 KiB), but would overflow if rolled-back arenas leaked!
			sess := q.NewSession(&out, zj.WithMaxMemory(4<<20), zj.WithWorkers(4))
			for rep := range 8 {
				if err := sess.ExecuteReaderAt(bytes.NewReader(mlBytes), int64(len(mlBytes))); err != nil {
					t.Fatalf("%s fallback rep %d leaked memory or failed: %v", qStr, rep, err)
				}
			}
			if err := sess.Finish(); err != nil {
				t.Fatalf("%s Finish: %v", qStr, err)
			}
			wantTotal := fmt.Sprintf("%d\n", 8*1401)
			if out.String() != wantTotal {
				t.Fatalf("%s after 8 fallback files = %q, want %q", qStr, out.String(), wantTotal)
			}
		}
	}

	// 5. Post-Finish() guard on Session.ExecuteBytes, ExecuteReaderAt, and ExecuteStream:
	for _, qStr := range []string{`.`, `count`, `sort_by(.a)`, `limit(1)`} {
		q, _ := zj.Compile(qStr)
		var out bytes.Buffer
		sess := q.NewSession(&out)
		if err := sess.ExecuteBytes([]byte(`{"a":1}` + "\n")); err != nil {
			t.Fatal(err)
		}
		if err := sess.Finish(); err != nil {
			t.Fatal(err)
		}
		snap := out.String()
		sample := []byte(`{"a":2}` + "\n")
		for _, call := range []struct {
			name string
			fn   func() error
		}{
			{"ExecuteBytes", func() error { return sess.ExecuteBytes(sample) }},
			{"ExecuteReaderAt", func() error { return sess.ExecuteReaderAt(bytes.NewReader(sample), int64(len(sample))) }},
			{"ExecuteStream", func() error { return sess.ExecuteStream(bytes.NewReader(sample)) }},
		} {
			err := call.fn()
			if err == nil || !strings.Contains(err.Error(), "session already finished") {
				t.Fatalf("%s post-Finish %s returned %v, want 'zj: session already finished'", qStr, call.name, err)
			}
			if out.String() != snap {
				t.Fatalf("%s post-Finish %s mutated output from %q to %q", qStr, call.name, snap, out.String())
			}
		}
	}
}

// Finding 4: CSV/TSV positional columns ($1, $2, ...) after csvNeedsRoot (limit, sort_by, reverse, . | $N),
// including empty header names, duplicate headers, trailing empty cells, and --no-header mode.
func TestAudit4_CSVPositionalDollarColsAfterCSVNeedsRoot(t *testing.T) {
	datasets := []struct {
		name      string
		raw       []byte
		fmt       zj.Format
		hasHeader bool
	}{
		{
			name:      "standard_header",
			raw:       []byte("id,score,tag\n10,30,c\n20,10,a\n30,20,b\n"),
			fmt:       zj.FormatCSV,
			hasHeader: true,
		},
		{
			name:      "leading_empty_header",
			raw:       []byte(",b,c\n99,2,x\n88,1,y\n"),
			fmt:       zj.FormatCSV,
			hasHeader: true,
		},
		{
			name:      "middle_and_trailing_empty_headers_and_cells",
			raw:       []byte("a,,\n10,20,\n30,\"40\",trailing\n"),
			fmt:       zj.FormatCSV,
			hasHeader: true,
		},
		{
			name:      "duplicate_headers",
			raw:       []byte("dup,dup,k\n11,22,2\n33,44,1\n"),
			fmt:       zj.FormatCSV,
			hasHeader: true,
		},
		{
			name:      "no_header_csv",
			raw:       []byte("10,\"30\",c\n20,10,\"a,b\"\n30,20,\n"),
			fmt:       zj.FormatCSV,
			hasHeader: false,
		},
		{
			name:      "tsv_with_empty_header",
			raw:       []byte("\tcol2\tcol3\n99\t2\tok\n77\t1\tgo\n"),
			fmt:       zj.FormatTSV,
			hasHeader: true,
		},
	}

	// Verify specific bug case `,b\n99,2` -> `limit(5) | $2` == `2` (NOT `99`):
	{
		got, err := reproExec(t, `limit(5) | $2`, []byte(",b\n99,2\n"), zj.WithFormat(zj.FormatCSV))
		if err != nil || got != "2\n" {
			t.Fatalf("empty header `,b\\n99,2` limit(5) | $2 = %q (%v), want \"2\\n\"", got, err)
		}
	}

	for _, ds := range datasets {
		t.Run(ds.name, func(t *testing.T) {
			opts := []zj.Option{zj.WithFormat(ds.fmt), zj.WithCSVHeader(ds.hasHeader), zj.WithStrict(true)}
			wantDirect, err := reproExec(t, `[$1, $2, $3]`, ds.raw, opts...)
			if err != nil {
				t.Fatalf("direct [$1,$2,$3]: %v", err)
			}
			for _, qStr := range []string{
				`. | [$1, $2, $3]`,
				`limit(10) | [$1, $2, $3]`,
				`reverse | reverse | [$1, $2, $3]`,
			} {
				got := assertFourWayParity(t, ds.name, ds.raw, qStr, opts...)
				if string(got) != wantDirect {
					t.Fatalf("%s query %q:\ngot:  %q\nwant: %q", ds.name, qStr, string(got), wantDirect)
				}
			}

			// Also verify sort_by($2) | $1 and reverse | $1 match sort_by/reverse over pre-projected [$1, $2]:
			wantSort, err := reproExec(t, `[$1, $2] | sort_by(.[1]) | .[0]`, ds.raw, opts...)
			if err != nil {
				t.Fatal(err)
			}
			gotSort := assertFourWayParity(t, ds.name+"_sort", ds.raw, `sort_by($2) | $1`, opts...)
			if string(gotSort) != wantSort {
				t.Fatalf("%s sort_by($2) | $1 = %q, want %q", ds.name, string(gotSort), wantSort)
			}

			wantRev, err := reproExec(t, `$1 | reverse`, ds.raw, opts...)
			if err != nil {
				t.Fatal(err)
			}
			gotRev := assertFourWayParity(t, ds.name+"_rev", ds.raw, `reverse | $1`, opts...)
			if string(gotRev) != wantRev {
				t.Fatalf("%s reverse | $1 = %q, want %q", ds.name, string(gotRev), wantRev)
			}
		})
	}
}

// Finding 5: FormatAuto TSV trailing/leading empty tab columns with JSON col, ExecuteReaderAt >64 KiB peek parity,
// NaN/Infinity tolerance after banner/cut, and parallel --strict -j 8 chunk-boundary fallback race.
func TestAudit5_AutoDetectAndParallelStrictFallbackRace(t *testing.T) {
	// 5A. TSV with JSON in col 1 + empty trailing '\t' (or empty col 1 + JSON in col 2) must detect as FormatTSV:
	tsvTrailingEmpty := []byte("payload\terror\n{\"a\":1}\t\n{\"a\":2}\t\n")
	if got := assertFourWayParity(t, "tsv_trailing_tab", tsvTrailingEmpty, `[.payload, .error]`); string(got) != "[\"{\\\"a\\\":1}\",\"\"]\n[\"{\\\"a\\\":2}\",\"\"]\n" {
		t.Fatalf("TSV with JSON col 1 + empty col 2 misclassified: %q", string(got))
	}
	tsvLeadingEmpty := []byte("error\tpayload\n\t{\"a\":1}\n\t{\"a\":2}\n")
	if got := assertFourWayParity(t, "tsv_leading_tab", tsvLeadingEmpty, `[.error, .payload]`); string(got) != "[\"\",\"{\\\"a\\\":1}\"]\n[\"\",\"{\\\"a\\\":2}\"]\n" {
		t.Fatalf("TSV with empty col 1 + JSON col 2 misclassified: %q", string(got))
	}
	// Tab-containing banner above clean JSONL lines must still detect as FormatJSONL:
	bannerTabJSONL := []byte("# export\tv2\n{\"a\":1}\n{\"a\":2}\n")
	if got := assertFourWayParity(t, "banner_tab_jsonl", bannerTabJSONL, `.a`); string(got) != "1\n2\n" {
		t.Fatalf("tab banner above JSONL misclassified: %q", string(got))
	}

	// 5B. ExecuteReaderAt > 64 KiB peek window parity when line 2 is > 64 KiB (<= 256 KiB):
	{
		bigVal := strings.Repeat("x", 90<<10)
		var buf bytes.Buffer
		buf.WriteString(`cut_mid_record, "status": 200}` + "\n")
		fmt.Fprintf(&buf, `{"k":1,"blob":%q}`+"\n", bigVal)
		for i := 2; i <= 5; i++ {
			fmt.Fprintf(&buf, `{"k":%d,"blob":"short"}`+"\n", i)
		}
		// Pad beyond 64 KiB easily (already ~91 KiB):
		data := buf.Bytes()
		got := assertFourWayParity(t, "readerat_gt64k_detect", data, `.k`)
		if string(got) != "1\n2\n3\n4\n5\n" {
			t.Fatalf("ExecuteReaderAt >64 KiB detect mismatch: %q", string(got))
		}
	}

	// 5C. zj-1 + zj-4: NaN / Infinity in first 4 lines after banner or mid-record cut still detects as FormatJSONL:
	{
		nanAfterBanner := []byte("# training export, run 7\n" +
			`{"step":1,"loss":NaN}` + "\n" +
			`{"step":2,"loss":0.5}` + "\n" +
			`{"step":3,"loss":Infinity}` + "\n" +
			`{"step":4,"loss":0.25}` + "\n")
		got := assertFourWayParity(t, "nan_after_banner", nanAfterBanner, `.step`)
		if string(got) != "2\n4\n" {
			t.Fatalf("NaN after banner misclassified as CSV: got %q, want \"2\\n4\\n\"", string(got))
		}
		// Real CSV with {"a":NaN} in col 1 and ,col2 outside {...} must STILL detect as FormatCSV:
		csvWithNaNJSONCol := []byte("payload,status\n{\"a\":NaN},200\n{\"a\":1},500\n")
		gotCSV, err := reproExec(t, `select(.status == 500) | .payload`, csvWithNaNJSONCol)
		if err != nil || gotCSV != "\"{\\\"a\\\":1}\"\n" {
			t.Fatalf("CSV with NaN JSON col 1 misclassified: got %q, err %v", gotCSV, err)
		}
	}

	// 5D. Parallel --strict -j 8 chunk-boundary fallback race on BOTH multi-line JSON and multi-line quoted CSV:
	{
		// Build 70 KiB single-line JSONL + ~250 KiB valid pretty JSON object + ~900 KiB JSONL (crossing 264 KiB and 1 MiB!):
		var jBuf bytes.Buffer
		expectedSum := 0
		id := 0
		for jBuf.Len() < 70<<10 {
			id++
			expectedSum += 1
			fmt.Fprintf(&jBuf, `{"id":%d,"v":1,"pad":"0123456789abcdef0123456789abcdef"}`+"\n", id)
		}
		// Pretty-printed ~250 KiB valid JSON object crossing the 264 KiB aggChunkSize boundary:
		id++
		expectedSum += 10
		jBuf.WriteString("{\n  \"id\": " + fmt.Sprint(id) + ",\n  \"v\": 10,\n  \"arr\": [\n")
		for k := range 8000 {
			if k > 0 {
				jBuf.WriteString(",\n")
			}
			fmt.Fprintf(&jBuf, "    {\"i\": %d, \"s\": \"pretty_line_item\"}", k)
		}
		jBuf.WriteString("\n  ]\n}\n")
		for jBuf.Len() < 980<<10 {
			id++
			expectedSum += 1
			fmt.Fprintf(&jBuf, `{"id":%d,"v":1,"pad":"0123456789abcdef0123456789abcdef"}`+"\n", id)
		}
		// Second ~250 KiB pretty-printed JSON object crossing the 1 MiB preadChunkSize boundary:
		id++
		expectedSum += 10
		jBuf.WriteString("{\n  \"id\": " + fmt.Sprint(id) + ",\n  \"v\": 10,\n  \"arr\": [\n")
		for k := range 8000 {
			if k > 0 {
				jBuf.WriteString(",\n")
			}
			fmt.Fprintf(&jBuf, "    {\"i\": %d, \"s\": \"pretty_line_item\"}", k)
		}
		jBuf.WriteString("\n  ]\n}\n")
		hybridJSON := jBuf.Bytes()

		for _, qStr := range []string{`sum(.v)`, `select(.v >= 10) | .id`, `sort_by(.id) | limit(2) | .id`, `reverse | limit(2) | .id`, `limit(5) | count`} {
			q, err := zj.Compile(qStr)
			if err != nil {
				t.Fatal(err)
			}
			var want bytes.Buffer
			if err := q.ExecuteBytes(hybridJSON, &want, zj.WithStrict(true), zj.WithWorkers(1)); err != nil {
				t.Fatalf("w=1 strict hybridJSON %s: %v", qStr, err)
			}
			for rep := range 10 {
				var gotB, gotRA bytes.Buffer
				if err := q.ExecuteBytes(hybridJSON, &gotB, zj.WithStrict(true), zj.WithWorkers(8)); err != nil {
					t.Fatalf("rep %d ExecuteBytes(-j 8 --strict) %s raced: %v", rep, qStr, err)
				}
				if err := q.ExecuteReaderAt(bytes.NewReader(hybridJSON), int64(len(hybridJSON)), &gotRA, zj.WithStrict(true), zj.WithWorkers(8)); err != nil {
					t.Fatalf("rep %d ExecuteReaderAt(-j 8 --strict) %s raced: %v", rep, qStr, err)
				}
				if !bytes.Equal(gotB.Bytes(), want.Bytes()) || !bytes.Equal(gotRA.Bytes(), want.Bytes()) {
					t.Fatalf("rep %d %s output mismatch: want=%q gotB=%q gotRA=%q", rep, qStr, want.String(), gotB.String(), gotRA.String())
				}
			}
		}

		// Build 70 KiB unquoted CSV (no '"' in 64 KiB peek!) + multi-line quoted CSV cells crossing 264 KiB & 1 MiB:
		var cBuf bytes.Buffer
		cBuf.WriteString("id,note,v\n")
		cid := 0
		for cBuf.Len() < 70<<10 {
			cid++
			fmt.Fprintf(&cBuf, "%d,plain_unquoted_row_padding_0123456789,1\n", cid)
		}
		cid++
		cBuf.WriteString(fmt.Sprintf("%d,\"quoted_start\n", cid))
		for k := range 7500 {
			fmt.Fprintf(&cBuf, "embedded_csv_line_%05d_with_padding\n", k)
		}
		cBuf.WriteString("quoted_end\",10\n")
		for cBuf.Len() < 980<<10 {
			cid++
			fmt.Fprintf(&cBuf, "%d,plain_unquoted_row_padding_0123456789,1\n", cid)
		}
		cid++
		cBuf.WriteString(fmt.Sprintf("%d,\"quoted_start_1mb\n", cid))
		for k := range 7500 {
			fmt.Fprintf(&cBuf, "embedded_csv_line_%05d_with_padding\n", k)
		}
		cBuf.WriteString("quoted_end_1mb\",10\n")
		hybridCSV := cBuf.Bytes()

		for _, qStr := range []string{`sum(.v)`, `select(.v >= 10) | .id`, `sort_by(.id) | limit(2) | .id`, `reverse | limit(2) | .id`, `limit(5) | count`} {
			q, err := zj.Compile(qStr)
			if err != nil {
				t.Fatal(err)
			}
			var want bytes.Buffer
			if err := q.ExecuteBytes(hybridCSV, &want, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(1)); err != nil {
				t.Fatalf("w=1 strict hybridCSV %s: %v", qStr, err)
			}
			for rep := range 10 {
				var gotRA bytes.Buffer
				if err := q.ExecuteReaderAt(bytes.NewReader(hybridCSV), int64(len(hybridCSV)), &gotRA, zj.WithFormat(zj.FormatCSV), zj.WithStrict(true), zj.WithWorkers(8)); err != nil {
					t.Fatalf("rep %d CSV ExecuteReaderAt(-j 8 --strict) %s raced: %v", rep, qStr, err)
				}
				if !bytes.Equal(gotRA.Bytes(), want.Bytes()) {
					t.Fatalf("rep %d CSV %s mismatch: want=%q got=%q", rep, qStr, want.String(), gotRA.String())
				}
			}
		}
	}
}

// Finding 6: WithFaultSafe(true) across multi-batch execRecordSlices (sort_by / reverse) and BOM inputs.
func TestAudit6_FaultSafeMultiBatchRecordSlices(t *testing.T) {
	var pretty bytes.Buffer
	pretty.WriteString("\xEF\xBB\xBF")
	// > 5,000 multi-line records (> 4,096 batchSize so multiple worker goroutines run in execRecordSlices)
	for i := range 5200 {
		fmt.Fprintf(&pretty, "{\n  \"id\": %d,\n  \"k\": %d\n}\n", i, 5200-i)
	}
	data := pretty.Bytes()
	for _, qStr := range []string{`sort_by(.k) | limit(3) | .id`, `reverse | limit(3) | .id`} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q.ExecuteBytes(data, &out, zj.WithFaultSafe(true), zj.WithFormat(zj.FormatJSON), zj.WithWorkers(4)); err != nil {
			t.Fatalf("%s WithFaultSafe failed: %v", qStr, err)
		}
		if out.String() != "5199\n5198\n5197\n" {
			t.Fatalf("%s WithFaultSafe got %q", qStr, out.String())
		}
	}
}

// Finding 7: Query-independent non-strict malformed-record skip parity across count, ., .step, and select(...) | count.
func TestAudit7_NonStrictMalformedRecordSkipParity(t *testing.T) {
	corpus := []byte(strings.Join([]string{
		`{"step":1,"nested":{"ok":true}}`,
		`{"step":2,"nested":{"loss":NaN}}`,            // unreferenced malformed nested number
		`{"step":3,"nested":[1, 2,]}`,                 // unreferenced trailing comma in nested array
		`{"step":4,"nested":[1, 2}}`,                  // unreferenced mismatched bracket
		`{"step":0,"deferred":{"loss":Infinity}}`,     // aborted by select(.step > 0) before deferred slot!
		`{"step":5,"bad_str":"unrecognized\qescape"}`, // invalid string escape in unreferenced field
		`{"bad\qkey":1,"step":6}`,                     // invalid string escape in key
		`{"step":7,"arr":[{"a":+1}]}`,                 // leading plus in deep unreferenced object
		`{"step":8,"nested":{"ok":42}}`,
	}, "\n") + "\n")

	queries := []struct {
		q       string
		wantOut string
	}{
		{`count`, "2\n"},
		{`select(.step > 0) | count`, "2\n"},
		{`.step`, "1\n8\n"},
		{`.`, "{\"step\":1,\"nested\":{\"ok\":true}}\n{\"step\":8,\"nested\":{\"ok\":42}}\n"},
		{`sort_by(.step) | .step`, "1\n8\n"},
		{`group_by(.step) | {s: .key, n: count}`, "{\"s\":1,\"n\":1}\n{\"s\":8,\"n\":1}\n"},
	}

	for _, qc := range queries {
		q, err := zj.Compile(qc.q)
		if err != nil {
			t.Fatal(err)
		}
		for _, eng := range []struct {
			name string
			run  func(*bytes.Buffer, *zj.Stats) error
		}{
			{"ExecuteBytes", func(b *bytes.Buffer, st *zj.Stats) error {
				return q.ExecuteBytes(corpus, b, zj.WithStats(st))
			}},
			{"ExecuteReaderAt", func(b *bytes.Buffer, st *zj.Stats) error {
				return q.ExecuteReaderAt(bytes.NewReader(corpus), int64(len(corpus)), b, zj.WithStats(st))
			}},
			{"ExecuteStream", func(b *bytes.Buffer, st *zj.Stats) error {
				return q.ExecuteStream(&jitterChunkReader{data: corpus, step: 37}, b, zj.WithStats(st))
			}},
		} {
			var out bytes.Buffer
			var st zj.Stats
			if err := eng.run(&out, &st); err != nil {
				t.Fatalf("%s/%s: %v", qc.q, eng.name, err)
			}
			if out.String() != qc.wantOut {
				t.Fatalf("%s/%s out = %q, want %q", qc.q, eng.name, out.String(), qc.wantOut)
			}
			if st.RecordsRead != 2 || st.RecordsSkipped != 7 {
				t.Fatalf("%s/%s stats = %+v, want RecordsRead=2 RecordsSkipped=7", qc.q, eng.name, st)
			}
		}
	}
}

// Finding 8: Unified quantile merging (single-file <=64 shards vs Session), Value.Int64() fractional rejection,
// and mixed-type min/max jq type ordering.
func TestAudit8_QuantileParityInt64FractionAndMixedMinMax(t *testing.T) {
	// 8A. Quantile parity between single-file (>65,536 records across <=64 shards) and multi-file Session:
	{
		var buf bytes.Buffer
		for i := range 90000 { // > 65,536 Vitter L reservoir threshold, ~1.8 MiB (~7 x 264 KiB shards <= 64)
			fmt.Fprintf(&buf, `{"r":"r%d","ms":%d}`+"\n", i%2, (i*37)%10000)
		}
		data := buf.Bytes()

		for _, qStr := range []string{`p99(.ms)`, `p50(.ms)`, `group_by(.r) | {r: .key, p95: p95(.ms), p99: p99(.ms)}`} {
			q, err := zj.Compile(qStr)
			if err != nil {
				t.Fatal(err)
			}
			var outBytes1, outBytes4, outSessBytes, outRA1, outRA4, outSessRA bytes.Buffer
			if err := q.ExecuteBytes(data, &outBytes1, zj.WithWorkers(1)); err != nil {
				t.Fatal(err)
			}
			if err := q.ExecuteBytes(data, &outBytes4, zj.WithWorkers(4)); err != nil {
				t.Fatal(err)
			}
			sessB := q.NewSession(&outSessBytes, zj.WithWorkers(4))
			if err := sessB.ExecuteBytes(data); err != nil {
				t.Fatal(err)
			}
			if err := sessB.ExecuteBytes(nil); err != nil {
				t.Fatal(err)
			}
			if err := sessB.Finish(); err != nil {
				t.Fatal(err)
			}
			if outBytes4.String() != outBytes1.String() || outSessBytes.String() != outBytes1.String() {
				t.Fatalf("ExecuteBytes vs Session quantile mismatch for %s:\nb1:   %q\nb4:   %q\nsess: %q",
					qStr, outBytes1.String(), outBytes4.String(), outSessBytes.String())
			}

			if err := q.ExecuteReaderAt(bytes.NewReader(data), int64(len(data)), &outRA1, zj.WithWorkers(1)); err != nil {
				t.Fatal(err)
			}
			if err := q.ExecuteReaderAt(bytes.NewReader(data), int64(len(data)), &outRA4, zj.WithWorkers(4)); err != nil {
				t.Fatal(err)
			}
			sessRA := q.NewSession(&outSessRA, zj.WithWorkers(4))
			if err := sessRA.ExecuteReaderAt(bytes.NewReader(data), int64(len(data))); err != nil {
				t.Fatal(err)
			}
			if err := sessRA.ExecuteBytes(nil); err != nil {
				t.Fatal(err)
			}
			if err := sessRA.Finish(); err != nil {
				t.Fatal(err)
			}
			if outRA4.String() != outRA1.String() || outSessRA.String() != outRA1.String() {
				t.Fatalf("ExecuteReaderAt vs Session quantile mismatch for %s:\nra1:  %q\nra4:  %q\nsess: %q",
					qStr, outRA1.String(), outRA4.String(), outSessRA.String())
			}
		}
	}

	// 8C-1. Value.Int64() rejects fractional numbers and [10,20] | has(0.5) returns false (matching jq):
	{
		if iv, ok := zj.FloatValue(0.5).Int64(); ok || iv != 0 {
			t.Fatalf("FloatValue(0.5).Int64() = (%d, %v), want (0, false)", iv, ok)
		}
		if iv, ok := zj.FloatValue(-1.25).Int64(); ok || iv != 0 {
			t.Fatalf("FloatValue(-1.25).Int64() = (%d, %v), want (0, false)", iv, ok)
		}
		if iv, ok := zj.FloatValue(42.0).Int64(); !ok || iv != 42 {
			t.Fatalf("FloatValue(42.0).Int64() = (%d, %v), want (42, true)", iv, ok)
		}
		if iv, ok := zj.GetInt([]byte(`{"x":0.5}`), "x"); ok || iv != 0 {
			t.Fatalf("GetInt(0.5) = (%d, %v), want (0, false)", iv, ok)
		}
		gotHas, err := reproExec(t, `[has(0), has(0.5), has(1 / 2), has(2 / 2), has(-0.5), has(1.9)]`, []byte("[10,20]\n"))
		if err != nil || gotHas != "[true,false,false,true,false,false]\n" {
			t.Fatalf("array has(fractional) = %q (%v), want [true,false,false,true,false,false]", gotHas, err)
		}
	}

	// 8C-2. Mixed-type min / max follow jq type ordering (bool < number < string < array < object):
	{
		// Build > 600 KiB multi-shard input so mergeScalarFrom across shards is also exercised!
		pad := strings.Repeat("p", 64)
		var mixBuf bytes.Buffer
		// Group "b_num_str": mixes true, 100, -5, "aaa" -> min=true, max="aaa"
		// Group "num_str_arr_obj": mixes 42, "hello", [1], {"a":1} -> min=42, max={"a":1}
		// Group "pure_num": mixes null, 10, -3.5, 25 -> min=-3.5, max=25
		for i := range 3500 {
			switch i % 4 {
			case 0:
				fmt.Fprintf(&mixBuf, `{"g":"b_num_str","v":100,"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"num_str_arr_obj","v":"hello","p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"pure_num","v":10,"p":%q}`+"\n", pad)
			case 1:
				fmt.Fprintf(&mixBuf, `{"g":"b_num_str","v":"aaa","p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"num_str_arr_obj","v":42,"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"pure_num","v":null,"p":%q}`+"\n", pad)
			case 2:
				fmt.Fprintf(&mixBuf, `{"g":"b_num_str","v":true,"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"num_str_arr_obj","v":[1],"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"pure_num","v":-3.5,"p":%q}`+"\n", pad)
			case 3:
				fmt.Fprintf(&mixBuf, `{"g":"b_num_str","v":-5,"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"num_str_arr_obj","v":{"a":1},"p":%q}`+"\n", pad)
				fmt.Fprintf(&mixBuf, `{"g":"pure_num","v":25,"p":%q}`+"\n", pad)
			}
		}
		mixData := mixBuf.Bytes()

		gotGrp := assertFourWayParity(t, "mixed_min_max_group", mixData, `group_by(.g) | {g: .key, mn: min(.v), mx: max(.v)}`)
		const wantGrp = `{"g":"b_num_str","mn":true,"mx":"aaa"}` + "\n" +
			`{"g":"num_str_arr_obj","mn":42,"mx":{"a":1}}` + "\n" +
			`{"g":"pure_num","mn":-3.5,"mx":25}` + "\n"
		if string(gotGrp) != wantGrp {
			t.Fatalf("mixed-type group_by min/max:\ngot:  %s\nwant: %s", string(gotGrp), wantGrp)
		}

		gotTop := assertFourWayParity(t, "mixed_min_max_top", mixData, `{mn: min(.v), mx: max(.v)}`)
		const wantTop = `{"mn":true,"mx":{"a":1}}` + "\n"
		if string(gotTop) != wantTop {
			t.Fatalf("mixed-type top-level min/max = %q, want %q", string(gotTop), wantTop)
		}
	}
}
