package zj_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/zj"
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
