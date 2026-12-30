package zj_test

// Reproductions of the open findings from the December 2026 correctness review (zj at
// v0.2.1). Each test asserts the behavior the review recommends, so it fails until its
// finding is fixed. They are skipped by default so the suite stays green; run them with
//
//	ZJ_REVIEW_REPRO=1 go test -run TestRepro ./...
//
// When a finding is fixed, delete the reviewRepro call at the top of its test and the test
// becomes an ordinary regression test. The tests that go through the command line are in
// cmd/zj/review_repro_test.go.

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/townsendmerino/zj"
)

func reviewRepro(t *testing.T, finding string) {
	t.Helper()
	if os.Getenv("ZJ_REVIEW_REPRO") == "" {
		t.Skipf("reproduces open review finding %s; set ZJ_REVIEW_REPRO=1 to run it", finding)
	}
}

func reproExec(t *testing.T, query string, data []byte, opts ...zj.Option) (string, error) {
	t.Helper()
	q, err := zj.Compile(query)
	if err != nil {
		t.Fatalf("Compile(%q): %v", query, err)
	}
	var out bytes.Buffer
	err = q.ExecuteBytes(data, &out, opts...)
	return out.String(), err
}

func reproExecStream(t *testing.T, query string, data []byte, opts ...zj.Option) (string, error) {
	t.Helper()
	q, err := zj.Compile(query)
	if err != nil {
		t.Fatalf("Compile(%q): %v", query, err)
	}
	var out bytes.Buffer
	err = q.ExecuteStream(bytes.NewReader(data), &out, opts...)
	return out.String(), err
}

// zj-1. With no format given, zj chooses the format from the first line alone: if that line
// is not one complete JSON value, a tab in it means TSV and a comma means CSV. A JSONL stream
// that starts in the middle of a record (tail -c, a byte-range download, a split -b chunk)
// usually has such a first line, and so does a file with a banner line above the records.
// Every later record is then read as a CSV row under a header made of that line, so field
// lookups give null and filters match nothing, with no error.
//
// Complete JSON records further down are better evidence than one bad first line. zj should
// either read them as JSON, which is what it does when told the format, or refuse to guess.
// The control case, where the cut line has no comma or tab in it, passes today.
func TestReproJSONLCutMidRecordIsNotReadAsCSV(t *testing.T) {
	var log bytes.Buffer
	for i := range 40 {
		fmt.Fprintf(&log, `{"ts":%d,"route":"/r%d","status":%d,"ms":%d}`+"\n",
			1700000000+i, i%3, []int{200, 404, 500, 503}[i%4], 10+i)
	}
	whole := log.Bytes()
	firstLineLen := bytes.IndexByte(whole, '\n')

	cases := []struct {
		name string
		data []byte
	}{
		{"cut after the first comma", whole[20:]},
		{"cut inside a number", whole[7:]},
		{"banner line with a comma", append([]byte("# export, v2\n"), whole...)},
		{"banner line with a tab", append([]byte("# export\tv2\n"), whole...)},
		{"cut line has no comma or tab (control)", whole[firstLineLen-3:]},
	}
	queries := []string{`.status`, `select(.status >= 500) | .ms`, `group_by(.route) | {r: .key, n: count}`}
	entryPoints := []struct {
		name string
		exec func(*testing.T, string, []byte, ...zj.Option) (string, error)
	}{
		{"ExecuteBytes", reproExec},
		{"ExecuteStream", reproExecStream},
	}

	for _, tc := range cases {
		for _, ep := range entryPoints {
			t.Run(tc.name+"/"+ep.name, func(t *testing.T) {
				firstLine := tc.data[:bytes.IndexByte(tc.data, '\n')]
				for _, query := range queries {
					want, err := ep.exec(t, query, tc.data, zj.WithFormat(zj.FormatJSONL))
					if err != nil {
						t.Fatalf("%s with the format given: %v", query, err)
					}
					got, err := ep.exec(t, query, tc.data)
					if err != nil {
						continue // refusing to guess is an acceptable answer
					}
					if got != want {
						t.Errorf("first line %q, query %s:\n  with no format given: %s\n  read as JSONL:        %s",
							firstLine, query, reproHead(got), reproHead(want))
					}
				}
			})
		}
	}
}

func TestRandomByteOffsetCutJSONLAutoDetect(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261230, 0x7a6a31))

	var objLog, arrLog bytes.Buffer
	for i := range 32 {
		fmt.Fprintf(&objLog, `{"ts":%d,"msg":"item, %d\twith\ttabs","tags":["a","b,c"],"nested":{"k":%d},"status":%d}`+"\n",
			1700000000+i, i, i*3, []int{200, 404, 500, 503}[i%4])
		fmt.Fprintf(&arrLog, `[%d,"row, %d\ttab",{"ok":%v},%d]`+"\n",
			i, i, i%2 == 0, 100+i)
	}
	corpora := []struct {
		name  string
		whole []byte
		query string
	}{
		{"objects", objLog.Bytes(), `select(.status >= 500) | .ts`},
		{"arrays", arrLog.Bytes(), `.[0]`},
	}

	qReaderAt := func(t *testing.T, query string, data []byte, opts ...zj.Option) (string, error) {
		t.Helper()
		q, err := zj.Compile(query)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		err = q.ExecuteReaderAt(bytes.NewReader(data), int64(len(data)), &out, opts...)
		return out.String(), err
	}

	for _, corp := range corpora {
		// Leave at least two complete records at the tail so auto-detection has JSONL evidence after any cut.
		lastNL := bytes.LastIndexByte(corp.whole[:len(corp.whole)-1], '\n')
		prevNL := bytes.LastIndexByte(corp.whole[:lastNL], '\n')
		maxCut := prevNL
		for trial := range 120 {
			cut := rng.IntN(maxCut)
			slice := corp.whole[cut:]
			if trial%5 == 0 {
				slice = []byte(strings.ReplaceAll(string(slice), "\n", "\r\n"))
			}
			want, err := reproExec(t, corp.query, slice, zj.WithFormat(zj.FormatJSONL))
			if err != nil {
				t.Fatalf("%s trial %d cut=%d explicit JSONL: %v", corp.name, trial, cut, err)
			}
			for _, ep := range []struct {
				name string
				fn   func(*testing.T, string, []byte, ...zj.Option) (string, error)
			}{
				{"ExecuteBytes", reproExec},
				{"ExecuteReaderAt", qReaderAt},
				{"ExecuteStream", reproExecStream},
			} {
				got, err := ep.fn(t, corp.query, slice)
				if err != nil {
					t.Fatalf("%s trial %d cut=%d %s: %v", corp.name, trial, cut, ep.name, err)
				}
				if got != want {
					t.Fatalf("%s trial %d cut=%d %s mismatch:\ngot:  %s\nwant: %s",
						corp.name, trial, cut, ep.name, reproHead(got), reproHead(want))
				}
			}
		}
	}

	// Verify real CSV and TSV inputs (including JSON-valued first columns) are still detected as CSV/TSV:
	csvInput := []byte("id,name,score\n1,alice,95\n2,bob,88\n")
	if got, err := reproExec(t, `select(.score >= 90) | .name`, csvInput); err != nil || got != "\"alice\"\n" {
		t.Fatalf("real CSV auto-detect failed: got %q, err %v", got, err)
	}
	tsvWithJSONCol := []byte("payload\tstatus\n{\"a\":1}\t500\n{\"a\":2}\t200\n")
	if got, err := reproExec(t, `select(.status == 500) | .payload`, tsvWithJSONCol); err != nil || got != "\"{\\\"a\\\":1}\"\n" {
		t.Fatalf("real TSV with JSON first column auto-detect failed: got %q, err %v", got, err)
	}
}

// reproHead shortens a multi-line output for a failure message.
func reproHead(s string) string {
	const limit = 90
	if s == "" {
		return "(no output)"
	}
	if len(s) > limit {
		return fmt.Sprintf("%q... (%d bytes)", s[:limit], len(s))
	}
	return fmt.Sprintf("%q", s)
}

// zj-2. A CSV cell read straight from its row is a string that also compares as a number.
// When the query contains sort_by, reverse, limit or a bare ".", zj first rewrites each row
// as a JSON object in which every cell that looks like a number is a number, and runs the
// whole query on that object. The same expression then gives a different answer depending on
// whether one of those stages is anywhere in the query.
//
// Each pair below is the same computation written two ways: limit(5) on a five-row file and
// reverse twice change nothing, and a filter gives the same rows before or after a sort. The
// test does not say which typing is right, only that there should be one. The two control
// pairs pass today.
func TestReproCSVCellTypeDoesNotDependOnLaterStages(t *testing.T) {
	reviewRepro(t, "zj-2")

	csv := []byte("id,name,status,ms\n1,alice,200,12\n2,bob,500,7\n3,carol,404,30\n4,dave,1000,5\n5,erin,301,19\n")
	pairs := []struct{ direct, rebuilt string }{
		{`.id`, `limit(5) | .id`},
		{`.status | type`, `limit(5) | .status | type`},
		{`.status | type`, `reverse | reverse | .status | type`},
		{`.status | length`, `limit(5) | .status | length`},
		{`.id + "-" + .name`, `limit(5) | .id + "-" + .name`},
		{`{id, ms}`, `limit(5) | {id, ms}`},
		{`select(.id == "3") | .name`, `limit(5) | select(.id == "3") | .name`},
		{`select(.status == "500") | sort_by(.ms) | .name`, `sort_by(.ms) | select(.status == "500") | .name`},
		// Controls: a text cell, and a comparison against a number.
		{`.name`, `limit(5) | .name`},
		{`select(.id == 3) | .name`, `limit(5) | select(.id == 3) | .name`},
	}
	for _, p := range pairs {
		direct, err := reproExec(t, p.direct, csv, zj.WithFormat(zj.FormatCSV))
		if err != nil {
			t.Fatalf("%s: %v", p.direct, err)
		}
		rebuilt, err := reproExec(t, p.rebuilt, csv, zj.WithFormat(zj.FormatCSV))
		if err != nil {
			t.Fatalf("%s: %v", p.rebuilt, err)
		}
		if direct != rebuilt {
			t.Errorf("the same computation gives two answers:\n  %-52s -> %s\n  %-52s -> %s",
				p.direct, reproHead(direct), p.rebuilt, reproHead(rebuilt))
		}
	}
}

// zj-4. A record that fails to parse is skipped unless WithStrict is set, and nothing counts
// the skips: Stats has BytesRead, RecordsRead and RecordsEmitted, and RecordsRead counts only
// the records that parsed. A caller cannot tell a clean run from one that dropped half its
// input. zj holds records to strict RFC 8259, so the skipped set includes NaN and Infinity,
// which Python's json.dumps writes by default and jq accepts.
//
// Stats should carry the number of skipped records. The test does not fix the field's name:
// it passes once any field other than the three above reads 2 after this run. The command
// line half of this finding is in cmd/zj/review_repro_test.go.
func TestReproStatsCountSkippedRecords(t *testing.T) {
	reviewRepro(t, "zj-4")

	data := []byte(`{"step":1,"loss":0.5}` + "\n" +
		`{"step":2,"loss":NaN}` + "\n" +
		`{"step":3,"loss":0.25}` + "\n" +
		`{"step":4,"loss":Infinity}` + "\n")
	var st zj.Stats
	out, err := reproExec(t, `count`, data, zj.WithFormat(zj.FormatJSONL), zj.WithStats(&st))
	if err != nil {
		t.Fatal(err)
	}
	if out != "2\n" {
		t.Fatalf("count = %q, want 2: the test expects two of the four records to be skipped", out)
	}

	rv := reflect.ValueOf(st)
	for i := range rv.NumField() {
		switch rv.Type().Field(i).Name {
		case "BytesRead", "RecordsRead", "RecordsEmitted":
			continue
		}
		f := rv.Field(i)
		if (f.CanInt() && f.Int() == 2) || (f.CanUint() && f.Uint() == 2) {
			return
		}
	}
	t.Errorf("two of four records were skipped as malformed and Stats does not say so: %+v", st)
}

// zj-5. With more than one worker the chunks of the input reach the workers in a different
// order on each run. Floating-point sums are then added up in a different order, and above
// 65,536 values per group the quantile reservoirs keep a different sample. The same command
// on the same file prints a different number from one run to the next, which breaks any
// comparison of two runs and any test that pins an expected output.
//
// The sums differ only in the last digits; the quantiles differ by a fraction of a percent,
// which is the sampling error and is expected of an estimate. What the test asks for is that
// a run can be repeated: accumulate per chunk and merge in chunk order, and seed each
// reservoir from the chunk index. With one worker the output is stable today (the control).
//
// This one depends on scheduling. On a two-core machine every query below gave at least two
// different answers within the first few runs; on a single core it may pass without a fix.
func TestReproParallelRunsGiveTheSameAnswer(t *testing.T) {
	reviewRepro(t, "zj-5")

	// 200,000 records in one group: about 6 MiB, so several 1 MiB chunks, and three times the
	// number of values zj keeps for an exact quantile.
	var input bytes.Buffer
	x := uint64(12345)
	for i := range 200_000 {
		x = x*6364136223846793005 + 1442695040888963407
		fmt.Fprintf(&input, `{"route":"/r%d","ms":%.3f}`+"\n", i%4, float64(x>>40)/1000)
	}
	data := input.Bytes()

	const runs = 12
	for _, workers := range []int{4, 1} {
		for _, query := range []string{`sum(.ms)`, `p50(.ms)`, `p99(.ms)`} {
			name := fmt.Sprintf("%d workers/%s", workers, query)
			if workers == 1 {
				name = "1 worker (control)/" + query
			}
			t.Run(name, func(t *testing.T) {
				first, err := reproExec(t, query, data, zj.WithWorkers(workers))
				if err != nil {
					t.Fatal(err)
				}
				for run := 2; run <= runs; run++ {
					got, err := reproExec(t, query, data, zj.WithWorkers(workers))
					if err != nil {
						t.Fatal(err)
					}
					if got != first {
						t.Errorf("run 1 printed %q and run %d printed %q for the same input", first, run, got)
						return
					}
				}
			})
		}
	}
}
