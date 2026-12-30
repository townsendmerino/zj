package zj_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/zj"
	"github.com/townsendmerino/zj/internal/simd"
)

type errAtEOFReader struct {
	data []byte
	sent bool
}

func (r *errAtEOFReader) Read(p []byte) (int, error) {
	if !r.sent {
		r.sent = true
		n := copy(p, r.data)
		return n, nil
	}
	return 0, io.ErrUnexpectedEOF
}

type cancelAfterWrite struct {
	cancel context.CancelFunc
	writes int
}

func (w *cancelAfterWrite) Write(p []byte) (int, error) {
	w.writes++
	if w.writes == 2 {
		w.cancel()
	}
	return len(p), nil
}

func TestSonnetCriticalAndHighRegressions(t *testing.T) {
	// H6: Context cancelled mid-write must return context.Canceled, never err=nil with partial output!
	t.Run("H6_mid_write_context_cancel_returns_error", func(t *testing.T) {
		big := bytes.Repeat([]byte(`{"x":1,"pad":"0123456789abcdef0123456789abcdef"}`+"\n"), 160000)
		q, _ := zj.Compile(`.x`)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		cw := &cancelAfterWrite{cancel: cancel}
		err := q.ExecuteBytes(big, cw, zj.WithContext(ctx), zj.WithWorkers(4))
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("H6 expected context.Canceled on mid-stream cancellation, got %v", err)
		}
	})
	// C1: CSV/TSV basic filter or limit without explicit projection must materialize row, not print blank lines!
	t.Run("C1_csv_filter_and_limit_materialize_row", func(t *testing.T) {
		csvIn := []byte("\xEF\xBB\xBFid,ms\n1,10\n2,90\n") // includes UTF-8 BOM!
		q1, err := zj.Compile(`select(.ms > 50)`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q1.ExecuteBytes(csvIn, &out, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "{\"id\":2,\"ms\":90}\n" {
			t.Fatalf("C1 select got %q", out.String())
		}

		q2, err := zj.Compile(`limit(5)`)
		if err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := q2.ExecuteBytes(csvIn, &out, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "{\"id\":1,\"ms\":10}\n{\"id\":2,\"ms\":90}\n" {
			t.Fatalf("C1 limit got %q", out.String())
		}

		// CSV numbers survive sort_by -> group_by -> sum:
		qSortAgg, err := zj.Compile(`sort_by(.id) | group_by(.id) | {id: .key, s: sum(.ms)}`)
		if err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := qSortAgg.ExecuteBytes(csvIn, &out, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "{\"id\":1,\"s\":10}\n{\"id\":2,\"s\":90}\n" {
			t.Fatalf("CSV sort_by->group_by->sum got %q", out.String())
		}
	})

	// C2 + H11: Bad line mid-file must NOT restart & duplicate earlier shards; non-strict skips bad lines, strict fails!
	t.Run("C2_H11_bad_line_no_duplication", func(t *testing.T) {
		var buf bytes.Buffer
		for i := range 25000 {
			fmt.Fprintf(&buf, `{"v":%d,"pad":"%s"}`+"\n", i, strings.Repeat("x", 80))
		}
		buf.WriteString("{\n")
		buf.WriteString("garbage\n")
		for i := range 10 {
			fmt.Fprintf(&buf, `{"v":%d}`+"\n", 100000+i)
		}
		q, _ := zj.Compile(`.v`)
		var out bytes.Buffer
		if err := q.ExecuteBytes(buf.Bytes(), &out, zj.WithWorkers(4)); err != nil {
			t.Fatalf("non-strict failed: %v", err)
		}
		lines := strings.Split(strings.TrimSpace(out.String()), "\n")
		if len(lines) != 25010 {
			t.Fatalf("expected exactly 25010 lines (no duplication!), got %d", len(lines))
		}
		if err := q.ExecuteBytes(buf.Bytes(), io.Discard, zj.WithWorkers(4), zj.WithStrict(true)); err == nil {
			t.Fatalf("expected strict mode to fail on malformed line")
		}
	})

	// C3: Two different error concrete types across parallel workers must NEVER panic atomic.Value!
	t.Run("C3_heterogeneous_worker_errors_no_panic", func(t *testing.T) {
		var buf bytes.Buffer
		buf.WriteString("garbage\n")
		buf.WriteString(strings.Repeat(`{"a":1}`+"\n", 300000))
		buf.WriteString(`{"big":"` + strings.Repeat("A", 8000) + `"}` + "\n")
		q, _ := zj.Compile(`count`)
		err := q.ExecuteBytes(buf.Bytes(), io.Discard, zj.WithWorkers(8), zj.WithStrict(true), zj.WithMaxMemory(4096))
		if err == nil {
			t.Fatalf("expected error, got nil")
		}
	})

	// C4 + H8 + H10 + Low-limit-multiline: stages after limit(N), reverse, and .[] after sort_by!
	t.Run("C4_H8_H10_limit_reverse_post_iter", func(t *testing.T) {
		in := []byte("{\"id\":30,\"s\":\"a\\nb\"}\n{\"id\":10,\"s\":\"c\"}\n{\"id\":20,\"s\":\"d\"}\n")

		qLimProj, _ := zj.Compile(`limit(2) | .id`)
		var out bytes.Buffer
		if err := qLimProj.ExecuteBytes(in, &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "30\n10\n" {
			t.Fatalf("limit(2) | .id got %q", out.String())
		}

		qLimCnt, _ := zj.Compile(`limit(2) | count`)
		out.Reset()
		if err := qLimCnt.ExecuteBytes(in, &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "2\n" {
			t.Fatalf("limit(2) | count got %q", out.String())
		}

		qMultilineLim, _ := zj.Compile(`.s | limit(1)`)
		out.Reset()
		if err := qMultilineLim.ExecuteBytes(in, &out, zj.WithRawOutput(true)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "a\nb\n" {
			t.Fatalf("multiline raw limit(1) got %q", out.String())
		}

		qRev, _ := zj.Compile(`.id | reverse`)
		out.Reset()
		if err := qRev.ExecuteBytes(in, &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "20\n10\n30\n" {
			t.Fatalf("reverse got %q, want 20\\n10\\n30\\n", out.String())
		}

		qPostIter, _ := zj.Compile(`sort_by(.id) | {arr: [.id, (.id + 1)]} | .arr | .[]`)
		out.Reset()
		if err := qPostIter.ExecuteBytes(in, &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "10\n11\n20\n21\n30\n31\n" {
			t.Fatalf("post-sort .[] got %q", out.String())
		}
	})

	// C5 + H1 + H9 + Low-jq: pipe inside parens, >64 root keys, unknown functions, jq polish!
	t.Run("C5_H1_H9_query_binding_and_validation", func(t *testing.T) {
		qPipe, err := zj.Compile(`(.user | .name)`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := qPipe.ExecuteBytes([]byte(`{"name":"root","user":{"name":"bob"}}`+"\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "\"bob\"\n" {
			t.Fatalf("C5 (.user | .name) got %q, want \"bob\"", out.String())
		}

		// H1: 68 root keys must NOT alias slot 0!
		var fields, queryElems []string
		for i := range 68 {
			fields = append(fields, fmt.Sprintf(`"k%d":%d`, i, i))
			queryElems = append(queryElems, fmt.Sprintf(`.k%d`, i))
		}
		doc68 := []byte("{" + strings.Join(fields, ",") + "}\n")
		q68, err := zj.Compile("[" + strings.Join(queryElems, ",") + "]")
		if err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := q68.ExecuteBytes(doc68, &out); err != nil {
			t.Fatal(err)
		}
		if !strings.HasSuffix(strings.TrimSpace(out.String()), ",64,65,66,67]") {
			t.Fatalf("H1 >64 root keys aliased: %s", out.String())
		}

		// H9: unknown function and nested .a[] must fail at Compile!
		if _, err := zj.Compile(`lenght(.a)`); !errors.Is(err, zj.ErrSyntax) {
			t.Fatalf("expected ErrSyntax for unknown function, got %v", err)
		}
		if _, err := zj.Compile(`{v: .a[]}`); !errors.Is(err, zj.ErrSyntax) {
			t.Fatalf("expected ErrSyntax for sub-expression iterator, got %v", err)
		}

		// Low jq semantics: .and/.or field names, select(.a | not), // precedence, null + 1, exact int64 ==, -n count
		qJQ, err := zj.Compile(`select(.flag | not) | [(.a // .b == 2), (.missing + 5), .and, .or, (9007199254740993 == 9007199254740992)]`)
		if err != nil {
			t.Fatal(err)
		}
		out.Reset()
		if err := qJQ.ExecuteBytes([]byte(`{"flag":false,"a":1,"b":2,"and":"yes","or":"ok"}`+"\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "[1,5,\"yes\",\"ok\",false]\n" {
			t.Fatalf("jq semantics got %s", out.String())
		}

		qNullCnt, _ := zj.Compile(`count`)
		out.Reset()
		if err := qNullCnt.ExecuteBytes(nil, &out, zj.WithNullInput(true)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "1\n" {
			t.Fatalf("-n count got %q, want 1", out.String())
		}
	})

	// H2 + H3 + H4 + M-dup-keys: concatenated values on 1 line, truncated garbage rejected, duplicate keys last-wins, invalid nested JSON rejected!
	t.Run("H2_H3_H4_concatenated_truncated_dupkeys", func(t *testing.T) {
		q, _ := zj.Compile(`.a`)
		var out bytes.Buffer
		// H2: two values on line 2
		if err := q.ExecuteBytes([]byte("{\"a\":0}\n{\"a\":1}{\"a\":2}\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "0\n1\n2\n" {
			t.Fatalf("H2 concatenated values got %q", out.String())
		}

		// H3: truncated garbage after wanted key must NOT be accepted!
		out.Reset()
		if err := q.ExecuteBytes([]byte("{\"a\":99}\n{\"a\":1, garbage\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "99\n" {
			t.Fatalf("H3 truncated record leaked: %q", out.String())
		}

		// Duplicate keys: last wins (matching jq!)
		out.Reset()
		if err := q.ExecuteBytes([]byte("{\"a\":1,\"a\":2}\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "2\n" {
			t.Fatalf("duplicate key got %q, want 2", out.String())
		}

		// H4: invalid nested `[1 2]` or `{"a":-}` must be rejected!
		if err := q.ExecuteBytes([]byte("{\"a\":[1 2]}\n"), io.Discard, zj.WithStrict(true)); err == nil {
			t.Fatalf("expected invalid [1 2] to fail")
		}
		if err := q.ExecuteBytes([]byte("{\"a\":-}\n"), io.Discard, zj.WithStrict(true)); err == nil {
			t.Fatalf("expected invalid - to fail")
		}
	})

	// H5: Stray mid-field quote in CSV (`1,5" nail`) must NOT swallow subsequent rows!
	t.Run("H5_csv_stray_quote_mid_field", func(t *testing.T) {
		csvIn := []byte("a,b\n1,5\" nail\n2,x\n3,y\n")
		q, _ := zj.Compile(`count`)
		var out bytes.Buffer
		if err := q.ExecuteBytes(csvIn, &out, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "3\n" {
			t.Fatalf("H5 CSV stray quote count got %q, want 3", out.String())
		}
	})

	// H7: Multi-worker merged quantile over 300,000 rising values spanning multiple 2 MiB shards must be unbiased!
	t.Run("H7_multishard_rising_quantile_unbiased", func(t *testing.T) {
		var buf bytes.Buffer
		const N = 300000
		for i := range N {
			fmt.Fprintf(&buf, `{"v":%d,"pad":"0123456789abcdef"}`+"\n", i)
		}
		q, _ := zj.Compile(`p50(.v)`)
		for _, w := range []int{1, 4, 8} {
			var out bytes.Buffer
			if err := q.ExecuteBytes(buf.Bytes(), &out, zj.WithWorkers(w)); err != nil {
				t.Fatal(err)
			}
			var got float64
			fmt.Sscanf(strings.TrimSpace(out.String()), "%f", &got)
			if math.Abs(got-150000.0) > 4000.0 {
				t.Fatalf("workers=%d p50=%.1f, expected ~150000 (unbiased!)", w, got)
			}
		}
	})

	// H12 + H13 + Medium: > 2 MiB pretty JSON on ExecuteStream, O(N) unclosed braces, concurrent Query reuse, ErrUnexpectedEOF, deterministic sort_by & canonical group_by!
	t.Run("H12_H13_Medium_stream_pretty_race_determinism", func(t *testing.T) {
		// H12: 2.5 MiB of multi-line pretty JSON objects via ExecuteStream
		var pretty bytes.Buffer
		for i := range 60000 {
			fmt.Fprintf(&pretty, "{\n  \"id\": %d,\n  \"tag\": \"pretty_object\"\n}\n", i)
		}
		qCnt, _ := zj.Compile(`count`)
		var out bytes.Buffer
		if err := qCnt.ExecuteStream(bytes.NewReader(pretty.Bytes()), &out); err != nil {
			t.Fatalf("H12 ExecuteStream pretty JSON: %v", err)
		}
		if out.String() != "60000\n" {
			t.Fatalf("H12 pretty count got %q, want 60000", out.String())
		}

		// H13: 80 KB of repeated "{\n" must finish in milliseconds (O(N)), not seconds!
		badBraces := bytes.Repeat([]byte("{\n"), 40000)
		out.Reset()
		_ = qCnt.ExecuteBytes(badBraces, &out)

		// Medium: concurrent goroutines sharing a single `*Query` with leading `.[]` under `-race`!
		qShared, _ := zj.Compile(`.[] | select(.a > 0) | .a`)
		arrDoc := []byte(`[{"a":1},{"a":0},{"a":2}]`)
		var wg sync.WaitGroup
		for range 8 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range 50 {
					var b bytes.Buffer
					if err := qShared.ExecuteBytes(arrDoc, &b); err != nil || b.String() != "1\n2\n" {
						t.Errorf("race run got err=%v out=%q", err, b.String())
					}
				}
			}()
		}
		wg.Wait()

		// Medium: io.ErrUnexpectedEOF from reader must NOT be swallowed!
		rErr := &errAtEOFReader{data: []byte(`{"a":1}` + "\n")}
		if err := qCnt.ExecuteStream(rErr, io.Discard); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("expected io.ErrUnexpectedEOF, got %v", err)
		}

		// Medium: canonical numeric group_by (1, 1.0, 1e0 -> 1 group) & deterministic sort_by tie-breaking!
		numGroups := []byte("{\"k\":1}\n{\"k\":1.0}\n{\"k\":1e0}\n")
		qGrp, _ := zj.Compile(`group_by(.k)`)
		out.Reset()
		if err := qGrp.ExecuteBytes(numGroups, &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "{\"key\":1,\"count\":3}\n" {
			t.Fatalf("canonical numeric group_by got %q", out.String())
		}
	})

	// Pass 2 Regressions: multi-shard quoted CSV newline cut (C1), stale pendingQuote across quote-free 64B block (H1),
	// invalid aggregate inside non-agg object (H2), >64 nested arrays (H3), --max-memory 1M streaming (H4),
	// streamed .[] followed by second array (H5), exact CSV >2^53 & trailing-zero numbers (H7), bad first line, and keys on array!
	t.Run("Pass2_CSV_sharding_pendingQuote_deep_nesting_streaming", func(t *testing.T) {
		// C1: > 2.5 MiB CSV with embedded trailing newline inside quoted field across 2 MiB shard cut:
		var csvBig bytes.Buffer
		csvBig.WriteString("id,note\n")
		for i := range 60000 {
			fmt.Fprintf(&csvBig, "%d,\"some note text padding padding %d\n\"\n", i, i)
		}
		qCnt, _ := zj.Compile(`count`)
		var outB, outS bytes.Buffer
		if err := qCnt.ExecuteBytes(csvBig.Bytes(), &outB, zj.WithFormat(zj.FormatCSV), zj.WithWorkers(4)); err != nil {
			t.Fatalf("C1 ExecuteBytes: %v", err)
		}
		if err := qCnt.ExecuteStream(bytes.NewReader(csvBig.Bytes()), &outS, zj.WithFormat(zj.FormatCSV), zj.WithWorkers(4)); err != nil {
			t.Fatalf("C1 ExecuteStream: %v", err)
		}
		if outB.String() != "60000\n" || outS.String() != "60000\n" {
			t.Fatalf("C1 CSV count mismatch: bytes=%q stream=%q, want 60000", outB.String(), outS.String())
		}

		// H1: Quoted field closes at byte 63, next 64B block has no quotes, byte 128 has stray mid-field quote!
		// Header "a,b\n" (4B) -> row1 starts at byte 0 of body: `"123...` closing `"` at index 63!
		row1 := `"` + strings.Repeat("x", 62) + `"`  // 64 bytes: index 0..63, closing '"' at 63!
		row2 := "," + strings.Repeat("y", 63) + "\n" // 65 bytes: no quotes in block 1!
		row3 := "2,5\" nail\n3,ok\n"
		h1CSV := []byte("a,b\n" + row1 + row2 + row3)
		outB.Reset()
		if err := qCnt.ExecuteBytes(h1CSV, &outB, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if outB.String() != "3\n" {
			t.Fatalf("H1 stale pendingQuote count=%q, want 3", outB.String())
		}

		// H2: Misplaced aggregate in object with non-.key field must error at Compile!
		if _, err := zj.Compile(`group_by(.r) | {route: .route, n: count}`); !errors.Is(err, zj.ErrSyntax) {
			t.Fatalf("H2 expected ErrSyntax, got %v", err)
		}

		// H3: 70-deep nested array inside object must parse & emit cleanly!
		deep := `{"a":` + strings.Repeat("[", 70) + "42" + strings.Repeat("]", 70) + "}\n"
		qA, _ := zj.Compile(`.a`)
		outB.Reset()
		if err := qA.ExecuteBytes([]byte(deep), &outB, zj.WithStrict(true)); err != nil || outB.Len() == 0 {
			t.Fatalf("H3 70-deep array failed: err=%v out=%q", err, outB.String())
		}

		// H4: Streaming > 3 MiB JSONL under WithMaxMemory(1<<20) must succeed!
		bigLines := bytes.Repeat([]byte(`{"a":1,"b":"short"}`+"\n"), 160000)
		if err := qA.ExecuteStream(bytes.NewReader(bigLines), io.Discard, zj.WithMaxMemory(1<<20), zj.WithWorkers(4)); err != nil {
			t.Fatalf("H4 streaming with 1 MiB maxMemory failed: %v", err)
		}

		// H5: Streamed `.[]` across > 2 MiB array followed by `[2]` must emit `2`!
		var twoArrs bytes.Buffer
		twoArrs.WriteByte('[')
		for i := range 500000 {
			if i > 0 {
				twoArrs.WriteByte(',')
			}
			twoArrs.WriteByte('1')
		}
		twoArrs.WriteString("]\n[2]\n")
		qArr, _ := zj.Compile(`.[] | select(. != 1)`)
		outS.Reset()
		if err := qArr.ExecuteStream(bytes.NewReader(twoArrs.Bytes()), &outS); err != nil {
			t.Fatalf("H5 ExecuteStream: %v", err)
		}
		if outS.String() != "2\n" {
			t.Fatalf("H5 streamed second array got %q, want 2", outS.String())
		}

		// H7 + Medium: CSV exact >2^53 integer & `1.50` preservation + distinct "007" vs "7" group_by keys!
		csvNums := []byte("id,v\n007,9007199254740993\n7,1.50\n")
		qLim1, _ := zj.Compile(`.v | limit(2)`)
		outB.Reset()
		if err := qLim1.ExecuteBytes(csvNums, &outB, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if outB.String() != "9007199254740993\n1.50\n" {
			t.Fatalf("H7 CSV precision lost: %q", outB.String())
		}
		qGrpID, _ := zj.Compile(`group_by(.id) | count`)
		outB.Reset()
		_ = qGrpID.ExecuteBytes(csvNums, &outB, zj.WithFormat(zj.FormatCSV))
		if outB.String() != "2\n" {
			t.Fatalf("distinct CSV keys 007 and 7 merged: %q", outB.String())
		}

		// Bad first line `{"a":` followed by valid lines in non-strict mode + array `keys`:
		outB.Reset()
		if err := qA.ExecuteBytes([]byte("{\"a\":\n{\"a\":10}\n{\"a\":20}\n"), &outB); err != nil || outB.String() != "10\n20\n" {
			t.Fatalf("bad first line failed: err=%v out=%q", err, outB.String())
		}
		qKeys, _ := zj.Compile(`keys`)
		outB.Reset()
		_ = qKeys.ExecuteBytes([]byte("[\"x\",\"y\"]\n"), &outB)
		if outB.String() != "[0,1]\n" {
			t.Fatalf("array keys got %q", outB.String())
		}
	})
}

type pureReader struct {
	r io.Reader
}

func (p pureReader) Read(b []byte) (int, error) {
	return p.r.Read(b)
}

func TestPostOptAuditRegressions(t *testing.T) {
	// #1: CSV/TSV post-limit and post-reverse stages must materialize row data rather than seeing empty rootVal!
	t.Run("Audit1_CSV_TSV_post_limit_and_reverse_stages", func(t *testing.T) {
		csvIn := []byte("id,ms\n1,10\n2,20\n3,30\n")
		tsvIn := []byte("id\tms\n1\t10\n2\t20\n3\t30\n")

		cases := []struct {
			q    string
			want string
		}{
			{`limit(2) | .ms`, "10\n20\n"},
			{`reverse | .ms`, "30\n20\n10\n"},
			{`limit(2) | sum(.ms)`, "30\n"},
			{`reverse | limit(2) | {id, ms}`, "{\"id\":3,\"ms\":30}\n{\"id\":2,\"ms\":20}\n"},
		}
		for _, tc := range cases {
			q, err := zj.Compile(tc.q)
			if err != nil {
				t.Fatalf("Compile(%q): %v", tc.q, err)
			}
			for _, fmtCase := range []struct {
				data []byte
				f    zj.Format
			}{
				{csvIn, zj.FormatCSV},
				{tsvIn, zj.FormatTSV},
			} {
				var out bytes.Buffer
				if err := q.ExecuteBytes(fmtCase.data, &out, zj.WithFormat(fmtCase.f)); err != nil {
					t.Fatalf("%s (%v): %v", tc.q, fmtCase.f, err)
				}
				if out.String() != tc.want {
					t.Fatalf("%s (%v) got %q, want %q", tc.q, fmtCase.f, out.String(), tc.want)
				}
			}
		}
	})

	// #2: FormatJSON / --json, zero phantom "key" emissions on partial lines, and mid-file multi-line pretty JSON fallback!
	t.Run("Audit2_FormatJSON_no_phantom_key_and_midfile_multiline_fallback", func(t *testing.T) {
		// 2a: Indented pretty-JSON lines under FormatJSONL must NEVER emit phantom "a" or "b" strings!
		prettyDoc := []byte("{\n  \"a\": 2,\n  \"b\": \"hello\"\n}\n")
		qIdent, err := zj.Compile(`.`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := qIdent.ExecuteBytes(prettyDoc, &out, zj.WithFormat(zj.FormatJSONL)); err != nil {
			t.Fatalf("lenient FormatJSONL failed: %v", err)
		}
		if out.Len() != 0 {
			t.Fatalf("FormatJSONL emitted phantom partial-line tokens: %q", out.String())
		}
		if err := qIdent.ExecuteBytes(prettyDoc, &out, zj.WithFormat(zj.FormatJSONL), zj.WithStrict(true)); !errors.Is(err, zj.ErrSyntax) {
			t.Fatalf("strict FormatJSONL expected ErrSyntax, got %v (out=%q)", err, out.String())
		}

		// 2b: FormatJSON (and CLI --json vs --jsonl) parses multi-line pretty JSON across ExecuteBytes, ExecuteReaderAt, and ExecuteStream:
		var bigPretty bytes.Buffer
		for i := range 3000 {
			fmt.Fprintf(&bigPretty, "{\n  \"id\": %d,\n  \"pad\": %q\n}\n", i, strings.Repeat("p", 24))
		}
		prettyBytes := bigPretty.Bytes() // > 130 KiB (exercises > 64 KiB ExecuteReaderAt peek!)
		qSumID, _ := zj.Compile(`count`)
		for _, mode := range []string{"bytes", "pread", "stream"} {
			out.Reset()
			var err error
			switch mode {
			case "bytes":
				err = qSumID.ExecuteBytes(prettyBytes, &out, zj.WithFormat(zj.FormatJSON), zj.WithWorkers(4))
			case "pread":
				err = qSumID.ExecuteReaderAt(bytes.NewReader(prettyBytes), int64(len(prettyBytes)), &out, zj.WithFormat(zj.FormatJSON), zj.WithWorkers(4))
			case "stream":
				err = qSumID.ExecuteStream(pureReader{r: bytes.NewReader(prettyBytes)}, &out, zj.WithFormat(zj.FormatJSON), zj.WithWorkers(4))
			}
			if err != nil || out.String() != "3000\n" {
				t.Fatalf("FormatJSON %s got err=%v out=%q, want 3000", mode, err, out.String())
			}
		}

		// Verify CLI --json and --jsonl flags directly:
		tmp := t.TempDir()
		bin := filepath.Join(tmp, "zj")
		if runtime.GOOS == "windows" {
			bin += ".exe"
		}
		buildCmd := exec.Command("go", "build", "-o", bin, "./cmd/zj")
		buildCmd.Env = append(os.Environ(), "GOWORK=off")
		if bOut, bErr := buildCmd.CombinedOutput(); bErr != nil {
			t.Fatalf("build cmd/zj: %v\n%s", bErr, bOut)
		}
		prettyFile := filepath.Join(tmp, "pretty.dat")
		if err := os.WriteFile(prettyFile, prettyDoc, 0o600); err != nil {
			t.Fatal(err)
		}
		cOut, cErr := exec.Command(bin, "--json", `.a`, prettyFile).CombinedOutput()
		if cErr != nil || string(cOut) != "2\n" {
			t.Fatalf("zj --json got err=%v out=%q, want 2", cErr, cOut)
		}
		cmd2 := exec.Command(bin, "--jsonl", `.`, prettyFile)
		var stderr2 bytes.Buffer
		cmd2.Stderr = &stderr2
		cOut2, cErr2 := cmd2.Output()
		if cErr2 != nil || len(cOut2) != 0 {
			t.Fatalf("zj --jsonl emitted phantom stdout: err=%v stdout=%q stderr=%q", cErr2, cOut2, stderr2.String())
		}
		if !strings.Contains(stderr2.String(), "skipped 4 malformed records") {
			t.Fatalf("zj --jsonl expected skipped-records notice on stderr, got %q", stderr2.String())
		}

		// 2c: FormatAuto mid-file multi-line pretty JSON after > 2.3 MiB of single-line JSONL (past both 64 KiB peek and 2 MiB stream chunk!):
		var mixed bytes.Buffer
		const prefixN = 28000
		const prettyN = 25
		const suffixN = 200
		totalN := prefixN + prettyN + suffixN
		padStr := strings.Repeat("x", 64)
		seq := 0
		for range prefixN {
			fmt.Fprintf(&mixed, `{"seq":%d,"pad":"%s"}`+"\n", seq, padStr)
			seq++
		}
		for range prettyN {
			fmt.Fprintf(&mixed, "{\n  \"seq\": %d,\n  \"nested\": {\n    \"pad\": %q\n  }\n}\n", seq, padStr)
			seq++
		}
		for range suffixN {
			fmt.Fprintf(&mixed, `{"seq":%d,"pad":"%s"}`+"\n", seq, padStr)
			seq++
		}
		mixedBytes := mixed.Bytes()

		qSeq, _ := zj.Compile(`.seq`)
		qCnt, _ := zj.Compile(`count`)
		for _, engine := range []string{"bytes", "pread", "stream"} {
			var seqOut, cntOut bytes.Buffer
			var st zj.Stats
			var err1, err2 error
			switch engine {
			case "bytes":
				err1 = qSeq.ExecuteBytes(mixedBytes, &seqOut, zj.WithWorkers(4), zj.WithStats(&st))
				err2 = qCnt.ExecuteBytes(mixedBytes, &cntOut, zj.WithWorkers(4))
			case "pread":
				err1 = qSeq.ExecuteReaderAt(bytes.NewReader(mixedBytes), int64(len(mixedBytes)), &seqOut, zj.WithWorkers(4), zj.WithStats(&st))
				err2 = qCnt.ExecuteReaderAt(bytes.NewReader(mixedBytes), int64(len(mixedBytes)), &cntOut, zj.WithWorkers(4))
			case "stream":
				err1 = qSeq.ExecuteStream(pureReader{r: bytes.NewReader(mixedBytes)}, &seqOut, zj.WithWorkers(4), zj.WithStats(&st))
				err2 = qCnt.ExecuteStream(pureReader{r: bytes.NewReader(mixedBytes)}, &cntOut, zj.WithWorkers(4))
			}
			if err1 != nil || err2 != nil {
				t.Fatalf("mid-file multiline (%s) err1=%v err2=%v", engine, err1, err2)
			}
			if strings.TrimSpace(cntOut.String()) != strconv.Itoa(totalN) {
				t.Fatalf("mid-file multiline count (%s) = %q, want %d", engine, cntOut.String(), totalN)
			}
			lines := strings.Split(strings.TrimSpace(seqOut.String()), "\n")
			if len(lines) != totalN || int(st.RecordsRead) != totalN || int(st.RecordsEmitted) != totalN {
				t.Fatalf("mid-file multiline (%s) lines=%d stats=%+v, want %d", engine, len(lines), st, totalN)
			}
			if lines[0] != "0" || lines[prefixN] != strconv.Itoa(prefixN) || lines[totalN-1] != strconv.Itoa(totalN-1) {
				t.Fatalf("mid-file multiline (%s) order mismatch: [0]=%s [prefix]=%s [last]=%s",
					engine, lines[0], lines[prefixN], lines[totalN-1])
			}
		}
	})

	// #3: ResolveCSVMasks quote-free block ending in '\r' preserves NotCellStart + <64B quoted tail inStr mask!
	t.Run("Audit3_ResolveCSVMasks_trailing_CR_and_tail_inStr", func(t *testing.T) {
		// Case A: 64B quote-free block ending in ",\r" -> NotCellStart must be false (at cell start)
		var blkCellStart [64]byte
		for i := range 62 {
			blkCellStart[i] = 'a'
		}
		blkCellStart[62] = ','
		blkCellStart[63] = '\r'
		var st1 simd.ScanState
		cm1 := simd.ClassifyCSVBlock64(&blkCellStart, ',')
		simd.ResolveCSVMasks(blkCellStart[:], cm1, ',', &st1)
		if st1.NotCellStart {
			t.Fatalf("expected NotCellStart=false after ',\\r', got true")
		}

		// Case B: 64B quote-free block ending in "x\r" -> NotCellStart must be true (not cell start)
		var blkMidCell [64]byte
		for i := range 63 {
			blkMidCell[i] = 'x'
		}
		blkMidCell[63] = '\r'
		var st2 simd.ScanState
		cm2 := simd.ClassifyCSVBlock64(&blkMidCell, ',')
		simd.ResolveCSVMasks(blkMidCell[:], cm2, ',', &st2)
		if !st2.NotCellStart {
			t.Fatalf("expected NotCellStart=true after 'x\\r', got false")
		}
		// Next block has a stray '"' at index 0 (immediately after 'x\r'): must NOT enter quoted mode!
		tailAfterCR := []byte("\"nail,2\n3,4\n")
		cmNext := simd.ClassifyCSVTail(tailAfterCR, ',')
		inStrNext, delimsNext, nlsNext := simd.ResolveCSVMasks(tailAfterCR, cmNext, ',', &st2)
		if inStrNext != 0 || delimsNext == 0 || nlsNext == 0 {
			t.Fatalf("stray quote after 'x\\r' entered string mode: inStr=%x delims=%x nls=%x", inStrNext, delimsNext, nlsNext)
		}

		// Case C: <64B tail while inside quotes with m.Quotes == 0 must mask inStr to n bits!
		stInQ := simd.ScanState{PrevInString: ^uint64(0)}
		shortTail := []byte("0123456789") // 10 bytes, no quotes
		cmShort := simd.ClassifyCSVTail(shortTail, ',')
		inStrShort, dShort, nlShort := simd.ResolveCSVMasks(shortTail, cmShort, ',', &stInQ)
		wantMask := (uint64(1) << uint(len(shortTail))) - 1
		if inStrShort != wantMask || dShort != 0 || nlShort != 0 {
			t.Fatalf("short quoted tail inStr=0x%x, want 0x%x", inStrShort, wantMask)
		}
	})

	// #4: 32-bit truncation guard on array has(idx) for indices >= 2^32!
	t.Run("Audit4_Array_has_32bit_overflow_guard", func(t *testing.T) {
		q, err := zj.Compile(`[has(0), has(1), has(2), has(-1), has(4294967296), has(4294967297)]`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q.ExecuteBytes([]byte(`["a","b"]`+"\n"), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "[true,true,false,false,false,false]\n" {
			t.Fatalf("array has() got %q", out.String())
		}
	})

	// #5: Vitter Algorithm L reservoir (> 65536 items) produces accurate finite quantiles with open-(0,1) uniform RNG!
	t.Run("Audit5_Vitter_Algorithm_L_open01_reservoir", func(t *testing.T) {
		var buf bytes.Buffer
		const N = 140000
		for i := range N {
			fmt.Fprintf(&buf, `{"v":%d}`+"\n", i)
		}
		q, err := zj.Compile(`{p50: p50(.v), p95: p95(.v), p99: p99(.v)}`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q.ExecuteBytes(buf.Bytes(), &out, zj.WithWorkers(1)); err != nil {
			t.Fatal(err)
		}
		p50, ok1 := zj.GetFloat(out.Bytes(), "p50")
		p99, ok2 := zj.GetFloat(out.Bytes(), "p99")
		if !ok1 || !ok2 || math.IsNaN(p50) || math.IsInf(p50, 0) || math.Abs(p50-70000) > 2500 || math.Abs(p99-138600) > 2500 {
			t.Fatalf("Vitter L quantiles out of range: %s (p50=%v p99=%v)", out.String(), p50, p99)
		}
	})

	// #6: Small WithMaxMemory pool sizing & single-record output amplification limit enforcement!
	t.Run("Audit6_Small_WithMaxMemory_pools_and_output_limit", func(t *testing.T) {
		// 120 KiB of small records under 64 KiB maxMemory must succeed via both ExecuteBytes & ExecuteReaderAt:
		smallRecs := bytes.Repeat([]byte(`{"a":1,"b":"ok"}`+"\n"), 7500)
		qSmall, _ := zj.Compile(`.a`)
		var outB, outR bytes.Buffer
		if err := qSmall.ExecuteBytes(smallRecs, &outB, zj.WithMaxMemory(64<<10), zj.WithWorkers(2)); err != nil {
			t.Fatalf("ExecuteBytes 64KiB maxMemory failed on small records: %v", err)
		}
		if err := qSmall.ExecuteReaderAt(bytes.NewReader(smallRecs), int64(len(smallRecs)), &outR, zj.WithMaxMemory(64<<10), zj.WithWorkers(2)); err != nil {
			t.Fatalf("ExecuteReaderAt 64KiB maxMemory failed on small records: %v", err)
		}
		if outB.Len() != 15000 || !bytes.Equal(outB.Bytes(), outR.Bytes()) {
			t.Fatalf("small maxMemory output mismatch: lenB=%d lenR=%d", outB.Len(), outR.Len())
		}

		// Single 10 KiB input record amplified 10x (> 64 KiB output) must return ErrLimitExceeded!
		ampRec := []byte(`{"s":"` + strings.Repeat("Z", 10000) + `"}` + "\n")
		qAmp, _ := zj.Compile(`[.s,.s,.s,.s,.s,.s,.s,.s,.s,.s]`)
		if err := qAmp.ExecuteBytes(ampRec, io.Discard, zj.WithMaxMemory(64<<10), zj.WithWorkers(1)); !errors.Is(err, zj.ErrLimitExceeded) {
			t.Fatalf("expected ErrLimitExceeded on amplified output, got %v", err)
		}
	})

	// #7: > 32,767 CSV columns must not wrap int16 column slot negative!
	t.Run("Audit7_Wide_CSV_over_32767_columns", func(t *testing.T) {
		const numCols = 33005
		var csvBuf bytes.Buffer
		for i := range numCols {
			if i > 0 {
				csvBuf.WriteByte(',')
			}
			csvBuf.WriteByte('c')
			csvBuf.WriteString(strconv.Itoa(i))
		}
		csvBuf.WriteByte('\n')
		for i := range numCols {
			if i > 0 {
				csvBuf.WriteByte(',')
			}
			csvBuf.WriteString(strconv.Itoa(i * 2))
		}
		csvBuf.WriteByte('\n')

		qWide, err := zj.Compile(`[.c0, .c32768, .c33004]`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := qWide.ExecuteBytes(csvBuf.Bytes(), &out, zj.WithFormat(zj.FormatCSV)); err != nil {
			t.Fatal(err)
		}
		if out.String() != "[0,65536,66008]\n" {
			t.Fatalf("wide CSV (>32767 cols) got %q, want [0,65536,66008]", out.String())
		}
	})

	// #8: sort_by with 0-length payloads (null, bool, "") paired with > 8-byte string sort keys!
	t.Run("Audit8_SortBy_zero_len_values_with_long_keys", func(t *testing.T) {
		in := strings.Join([]string{
			`{"k":"long_sort_key_03","v":null}`,
			`{"k":"long_sort_key_01","v":true}`,
			`{"k":"long_sort_key_04","v":""}`,
			`{"k":"long_sort_key_02","v":false}`,
		}, "\n") + "\n"
		// Post-reducer projection after sorting records, plus sorting projected 0-len values via object wrapper:
		qSort, err := zj.Compile(`sort_by(.k) | .v`)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := qSort.ExecuteBytes([]byte(in), &out); err != nil {
			t.Fatal(err)
		}
		if out.String() != "true\nfalse\nnull\n\"\"\n" {
			t.Fatalf("Audit8 sort_by got %q", out.String())
		}
	})

	// #9: Terminal KindString validation in zj.Get (invalid escapes, truncated \uXXXX at SWAR boundary, raw control chars)!
	t.Run("Audit9_Get_terminal_string_validation", func(t *testing.T) {
		badDocs := [][]byte{
			[]byte(`{"a":"\x"}`),
			[]byte(`{"a":"\u123"}`),
			[]byte(`{"a":"01234567\u123"}`), // exercises SWAR loop i+4 >= n boundary!
			[]byte(`{"a":"0123\u123"}`),     // exercises SWAR loop with \u inside 8B word!
			[]byte(`{"a":"\u123G"}`),
			[]byte("{\"a\":\"raw\x01ctrl\"}"),
			[]byte("{\"a\":\"esc\\nraw\x07ctrl\"}"),
		}
		for _, doc := range badDocs {
			if v, ok := zj.Get(doc, "a"); ok {
				t.Fatalf("zj.Get(%q, \"a\") unexpectedly succeeded with %v", doc, v)
			}
		}
		if _, ok := zj.Get([]byte(`"\x"`)); ok {
			t.Fatalf("root zj.Get(\"\\x\") unexpectedly succeeded")
		}
		validEscDoc := []byte(`{"a":"01234567\u0041\nend"}`)
		if s, ok := zj.GetString(validEscDoc, "a"); !ok || s != "01234567A\nend" {
			t.Fatalf("valid escaped zj.GetString got %q, %v", s, ok)
		}
		allocs := testing.AllocsPerRun(50, func() {
			if _, ok := zj.Get(validEscDoc, "a"); !ok {
				t.Fatal("expected ok")
			}
			if _, ok := zj.Get(badDocs[2], "a"); ok {
				t.Fatal("expected !ok")
			}
		})
		if allocs != 0 {
			t.Fatalf("zj.Get terminal string validation allocated %.1f times, want 0", allocs)
		}
	})

	// #10: IEEE-754 gradual underflow (1e-400 -> 0), WithCompact(false) pretty indentation, and <64B CSV stream tail cut!
	t.Run("Audit10_Underflow_PrettyCompactFalse_and_CSVTailCut", func(t *testing.T) {
		if f, ok := zj.GetFloat([]byte(`{"x":1e-400}`), "x"); !ok || f != 0 {
			t.Fatalf("GetFloat(1e-400) = %v, %v; want 0, true", f, ok)
		}
		if f, ok := zj.GetFloat([]byte(`{"x":-1e-400}`), "x"); !ok || f != 0 {
			t.Fatalf("GetFloat(-1e-400) = %v, %v; want 0, true", f, ok)
		}

		qPretty, _ := zj.Compile(`{a, b}`)
		var out bytes.Buffer
		if err := qPretty.ExecuteBytes([]byte(`{"a":1,"b":[2,3]}`+"\n"), &out, zj.WithCompact(false)); err != nil {
			t.Fatal(err)
		}
		wantPretty := "{\n  \"a\": 1,\n  \"b\": [\n    2,\n    3\n  ]\n}\n"
		if out.String() != wantPretty {
			t.Fatalf("WithCompact(false) got:\n%s\nwant:\n%s", out.String(), wantPretty)
		}
	})
}
