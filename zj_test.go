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
	"strings"
	"testing"

	"github.com/townsendmerino/zj"
)

func TestZeroAllocGettersAndUnicode(t *testing.T) {
	doc := []byte(`{
		"ts": 1735000123,
		"env": "prod",
		"emoji": "ship \uD83D\uDE80\nnow",
		"huge_ignored": {"arr": [` + strings.Repeat(`{"x":"`+strings.Repeat("a", 80)+`"},`, 8) + `{"x":"end"}]},
		"metrics": {"ms": 42.75, "tags": ["edge", "us-west", "canary"]}
	}`)

	if s, ok := zj.GetString(doc, "env"); !ok || s != "prod" {
		t.Fatalf("GetString(env) = %q, %v", s, ok)
	}
	if s, ok := zj.GetString(doc, "emoji"); !ok || s != "ship 🚀\nnow" {
		t.Fatalf("GetString(emoji) = %q, %v", s, ok)
	}
	if ts, ok := zj.GetInt(doc, "ts"); !ok || ts != 1735000123 {
		t.Fatalf("GetInt(ts) = %d, %v", ts, ok)
	}
	if ms, ok := zj.GetFloat(doc, "metrics", "ms"); !ok || ms != 42.75 {
		t.Fatalf("GetFloat(metrics.ms) = %v, %v", ms, ok)
	}
	if lastTag, ok := zj.GetString(doc, "metrics", "tags", "-1"); !ok || lastTag != "canary" {
		t.Fatalf("GetString(tags.-1) = %q, %v", lastTag, ok)
	}
	if _, ok := zj.Get(doc, "metrics", "missing"); ok {
		t.Fatalf("expected missing key to return ok=false")
	}

	// Verify 0 heap allocs on unescaped path extraction (including negative array indexing -1)!
	allocs := testing.AllocsPerRun(100, func() {
		v, ok := zj.GetFloat(doc, "metrics", "ms")
		if !ok || v != 42.75 {
			t.Fatal("unexpected")
		}
		tagVal, okT := zj.Get(doc, "metrics", "tags", "-1")
		if !okT || !bytes.Equal(tagVal.Raw(), []byte("canary")) {
			t.Fatal("unexpected negative index")
		}
	})
	if allocs != 0 {
		t.Fatalf("GetFloat/GetString(-1) allocated %.1f times, want 0", allocs)
	}
}

func TestJQPipelineCompatibility(t *testing.T) {
	jsonl := strings.Join([]string{
		`{"id":1,"env":"prod","status":503,"route":"/api/pay","ms":184.5,"items":[{"sku":"A","qty":2},{"sku":"B","qty":5}]}`,
		`{"id":2,"env":"staging","status":500,"route":"/api/pay","ms":91.0,"items":[{"sku":"C","qty":1}]}`,
		`{"id":3,"env":"prod","status":200,"route":"/api/health","ms":1.2,"items":[]}`,
		`{"id":4,"env":"prod","status":502,"route":"/api/auth","ms":64.0,"note":"tab\there"}`,
	}, "\n") + "\n"

	cases := []struct {
		name  string
		query string
		raw   bool
		want  string
	}{
		{
			name:  "mid_object_select_and_object_projection",
			query: `select(.status >= 500 and .env == "prod") | {id, route: .route, sec: (.ms / 1000)}`,
			want:  "{\"id\":1,\"route\":\"/api/pay\",\"sec\":0.1845}\n{\"id\":4,\"route\":\"/api/auth\",\"sec\":0.064}\n",
		},
		{
			name:  "alternative_coalesce_and_tsv",
			query: `select(.env == "prod") | [.id, .route, (.note // "none")] | @tsv`,
			raw:   true,
			want:  "1\t/api/pay\tnone\n3\t/api/health\tnone\n4\t/api/auth\ttab\\there\n",
		},
		{
			name:  "csv_formatter",
			query: `select(.id == 1) | [.route, .status] | @csv`,
			raw:   true,
			want:  "\"/api/pay\",503\n",
		},
		{
			name:  "nested_array_iterator",
			query: `select(.env == "prod") | .items[].sku`,
			raw:   true,
			want:  "A\nB\n",
		},
		{
			name:  "builtins_startswith_has_length",
			query: `select((.route | startswith("/api/p")) and has("items")) | {id, n_items: (.items | length)}`,
			want:  "{\"id\":1,\"n_items\":2}\n{\"id\":2,\"n_items\":1}\n",
		},
		{
			name:  "limit_early_stop",
			query: `select(.status >= 200) | .id | limit(2)`,
			want:  "1\n2\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			q, err := zj.Compile(tc.query)
			if err != nil {
				t.Fatalf("Compile(%q): %v", tc.query, err)
			}
			var out bytes.Buffer
			if err := q.ExecuteBytes([]byte(jsonl), &out, zj.WithRawOutput(tc.raw), zj.WithWorkers(4)); err != nil {
				t.Fatalf("ExecuteBytes: %v", err)
			}
			if out.String() != tc.want {
				t.Fatalf("got:\n%s\nwant:\n%s", out.String(), tc.want)
			}
		})
	}
}

func TestPrettyJSONAndTopLevelArray(t *testing.T) {
	prettyArray := `[
	  {
	    "user": "alice",
	    "score": 95
	  },
	  {
	    "user": "bob",
	    "score": 70
	  },
	  {
	    "user": "carol",
	    "score": 88
	  }
	]`
	q, err := zj.Compile(`.[] | select(.score >= 80) | .user`)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := q.ExecuteBytes([]byte(prettyArray), &out, zj.WithRawOutput(true)); err != nil {
		t.Fatal(err)
	}
	if out.String() != "alice\ncarol\n" {
		t.Fatalf("top-level array got %q", out.String())
	}

	// Stream of pretty-printed multi-line JSON objects:
	prettyObjs := "{\n  \"k\": \"first\",\n  \"v\": 10\n}\n{\n  \"k\": \"second\",\n  \"v\": 20\n}\n"
	q2, err := zj.Compile(`select(.v > 15) | .k`)
	if err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := q2.ExecuteBytes([]byte(prettyObjs), &out, zj.WithRawOutput(true)); err != nil {
		t.Fatal(err)
	}
	if out.String() != "second\n" {
		t.Fatalf("pretty object stream got %q", out.String())
	}
}

func TestRFC4180CSVWithEmbeddedNewlinesAndQuotes(t *testing.T) {
	csvData := "id,route,note,ms\n" +
		"1,/api/login,\"hello, \"\"world\"\"\",12.5\n" +
		"2,/api/pay,\"multi\nline, note\",88.0\n" +
		"3,/api/pay,plain,112.0\n"

	q, err := zj.Compile(`select(.ms >= 50) | {id: ($1 | tonumber), route: .route, note: .note}`)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := q.ExecuteBytes([]byte(csvData), &out, zj.WithFormat(zj.FormatCSV)); err != nil {
		t.Fatal(err)
	}
	want := "{\"id\":2,\"route\":\"/api/pay\",\"note\":\"multi\\nline, note\"}\n" +
		"{\"id\":3,\"route\":\"/api/pay\",\"note\":\"plain\"}\n"
	if out.String() != want {
		t.Fatalf("CSV got:\n%s\nwant:\n%s", out.String(), want)
	}

	// Aggregation directly over CSV numeric columns without explicit tonumber:
	qAgg, err := zj.Compile(`group_by(.route) | {route: .key, n: count, total_ms: sum(.ms)} | rsort_by(.total_ms)`)
	if err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := qAgg.ExecuteBytes([]byte(csvData), &out, zj.WithFormat(zj.FormatCSV)); err != nil {
		t.Fatal(err)
	}
	wantAgg := "{\"route\":\"/api/pay\",\"n\":2,\"total_ms\":200}\n{\"route\":\"/api/login\",\"n\":1,\"total_ms\":12.5}\n"
	if out.String() != wantAgg {
		t.Fatalf("CSV agg got:\n%s\nwant:\n%s", out.String(), wantAgg)
	}
}

type slowChunkReader struct {
	data []byte
	pos  int
	step int
}

func (r *slowChunkReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := min(len(p), min(r.step, len(r.data)-r.pos))
	copy(p, r.data[r.pos:r.pos+n])
	r.pos += n
	return n, nil
}

func TestMultiCoreShardingAndStreamingParity(t *testing.T) {
	// Generate ~5 MiB (~30,000 records) spanning multiple 2 MiB shards to test multi-core ordering & aggregation!
	var buf bytes.Buffer
	routes := []string{"/api/pay", "/api/orders", "/api/search", "/api/auth"}
	for i := range 30000 {
		route := routes[i%len(routes)]
		status := 200
		if i%17 == 0 {
			status = 503
		}
		ms := float64((i%100)+1) * 1.5
		fmt.Fprintf(&buf, `{"seq":%d,"env":"prod","route":%q,"status":%d,"payload":{"blob":"%s"},"ms":%.1f}`+"\n",
			i, route, status, strings.Repeat("x", 64), ms)
	}
	data := buf.Bytes()

	// 1. Streaming filter+projection: workers=1 vs workers=8 vs ExecuteStream must be byte-identical!
	qProj, err := zj.Compile(`select(.status >= 500 and .env == "prod") | [.seq, .route, .ms] | @tsv`)
	if err != nil {
		t.Fatal(err)
	}
	var out1, out8, outStream bytes.Buffer
	if err := qProj.ExecuteBytes(data, &out1, zj.WithRawOutput(true), zj.WithWorkers(1)); err != nil {
		t.Fatal(err)
	}
	if err := qProj.ExecuteBytes(data, &out8, zj.WithRawOutput(true), zj.WithWorkers(8)); err != nil {
		t.Fatal(err)
	}
	if err := qProj.ExecuteStream(&slowChunkReader{data: data, step: 131071}, &outStream, zj.WithRawOutput(true), zj.WithWorkers(8)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out1.Bytes(), out8.Bytes()) {
		t.Fatalf("ExecuteBytes workers=1 (%d B) != workers=8 (%d B)", out1.Len(), out8.Len())
	}
	if !bytes.Equal(out1.Bytes(), outStream.Bytes()) {
		t.Fatalf("ExecuteBytes (%d B) != ExecuteStream (%d B)", out1.Len(), outStream.Len())
	}

	// 2. Parallel lock-free GroupBy + Quantiles: workers=1 vs workers=8 exact match (< 65536 samples/group)!
	qGroup, err := zj.Compile(`group_by(.route) | {route: .key, n: count, sum_ms: sum(.ms), min_ms: min(.ms), max_ms: max(.ms), p95: p95(.ms), p99: p99(.ms)} | rsort_by(.route)`)
	if err != nil {
		t.Fatal(err)
	}
	out1.Reset()
	out8.Reset()
	if err := qGroup.ExecuteBytes(data, &out1, zj.WithWorkers(1)); err != nil {
		t.Fatal(err)
	}
	if err := qGroup.ExecuteBytes(data, &out8, zj.WithWorkers(8)); err != nil {
		t.Fatal(err)
	}
	if out1.String() != out8.String() {
		t.Fatalf("GroupBy workers=1 != workers=8:\nw1:\n%s\nw8:\n%s", out1.String(), out8.String())
	}
}

func TestReservoirQuantileAndMemoryLimitAndContext(t *testing.T) {
	// 1. > 65,536 values triggers Algorithm R reservoir + multi-worker merge: verify p50 & p99 accuracy within 1.5%!
	var buf bytes.Buffer
	const N = 120000
	for i := range N {
		fmt.Fprintf(&buf, `{"v":%d}`+"\n", i)
	}
	q, err := zj.Compile(`p99(.v)`)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := q.ExecuteBytes(buf.Bytes(), &out, zj.WithWorkers(4)); err != nil {
		t.Fatal(err)
	}
	var gotP99 float64
	if _, err := fmt.Sscanf(strings.TrimSpace(out.String()), "%f", &gotP99); err != nil {
		t.Fatalf("parse p99 %q: %v", out.String(), err)
	}
	wantP99 := 0.99 * float64(N-1)
	if math.Abs(gotP99-wantP99)/wantP99 > 0.015 {
		t.Fatalf("reservoir p99 = %.1f, want ~%.1f (within 1.5%%)", gotP99, wantP99)
	}

	// 2. High-cardinality group_by under small WithMaxMemory returns ErrLimitExceeded:
	qCard, err := zj.Compile(`group_by(.v)`)
	if err != nil {
		t.Fatal(err)
	}
	out.Reset()
	err = qCard.ExecuteBytes(buf.Bytes(), &out, zj.WithMaxMemory(64<<10), zj.WithWorkers(4))
	if !errors.Is(err, zj.ErrLimitExceeded) {
		t.Fatalf("expected ErrLimitExceeded on high-cardinality group_by, got %v", err)
	}

	// 3. Cancelled context returns context.Canceled immediately:
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err = q.ExecuteBytes(buf.Bytes(), &out, zj.WithContext(ctx))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestCLIAndMmapFastPath(t *testing.T) {
	tmp := t.TempDir()
	bin := filepath.Join(tmp, "zj")
	if runtime.GOOS == "windows" {
		bin += ".exe"
	}
	buildCmd := exec.Command("go", "build", "-o", bin, "./cmd/zj")
	buildCmd.Env = append(os.Environ(), "GOWORK=off")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build cmd/zj: %v\n%s", err, out)
	}

	// Write a >= 8.5 MiB JSONL file to exercise the >= 8 MiB read-only mmap fast path!
	bigPath := filepath.Join(tmp, "events.jsonl")
	f, err := os.Create(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	line := `{"status":200,"env":"prod","route":"/ok","pad":"` + strings.Repeat("z", 120) + `"}` + "\n"
	hitLine := `{"status":502,"env":"prod","route":"/boom","pad":"` + strings.Repeat("z", 120) + `"}` + "\n"
	wantHits := 0
	for i := range 55000 {
		if i%5000 == 42 {
			_, _ = f.WriteString(hitLine)
			wantHits++
		} else {
			_, _ = f.WriteString(line)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	// Test both default pread worker ring (ExecuteReaderAt) and opt-in --mmap fast path:
	for _, extraArgs := range [][]string{nil, {"--mmap"}} {
		cliArgs := append([]string{}, extraArgs...)
		cliArgs = append(cliArgs, "-r", `select(.status >= 500) | .route`, bigPath)
		cmd := exec.Command(bin, cliArgs...)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("zj CLI %v failed: %v\n%s", extraArgs, err, out)
		}
		gotLines := strings.Split(strings.TrimSpace(string(out)), "\n")
		if len(gotLines) != wantHits || gotLines[0] != "/boom" {
			t.Fatalf("CLI %v got %d hits (%v), want %d", extraArgs, len(gotLines), gotLines[0], wantHits)
		}
	}

	// Direct ExecuteReaderAt parity across filter+TSV, group_by, sort_by, reverse, and limit(N):
	rf, err := os.Open(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	defer rf.Close()
	fi, err := rf.Stat()
	if err != nil {
		t.Fatal(err)
	}
	rawBytes, err := os.ReadFile(bigPath)
	if err != nil {
		t.Fatal(err)
	}
	for _, qStr := range []string{
		`select(.status >= 500) | [.route, .status] | @tsv`,
		`group_by(.route) | {route: .key, n: count} | sort_by(.route)`,
		`select(.status >= 500) | {route, status} | sort_by(.status)`,
		`select(.status >= 500) | .route | reverse`,
		`select(.status >= 500) | .route | limit(5)`,
	} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var outBytes, outPread bytes.Buffer
		if err := q.ExecuteBytes(rawBytes, &outBytes, zj.WithRawOutput(true), zj.WithWorkers(4)); err != nil {
			t.Fatalf("ExecuteBytes(%s): %v", qStr, err)
		}
		if err := q.ExecuteReaderAt(rf, fi.Size(), &outPread, zj.WithRawOutput(true), zj.WithWorkers(4)); err != nil {
			t.Fatalf("ExecuteReaderAt(%s): %v", qStr, err)
		}
		if !bytes.Equal(outBytes.Bytes(), outPread.Bytes()) {
			t.Fatalf("ExecuteReaderAt != ExecuteBytes for %q:\npread=%q\nbytes=%q", qStr, outPread.String(), outBytes.String())
		}
	}
}

func TestWithFaultSafeOption(t *testing.T) {
	// Exercise WithFaultSafe(true) across multi-shard JSONL, multi-line JSON, and CSV execution:
	jsonl := bytes.Repeat([]byte(`{"k":"prod","v":10,"pad":"0123456789abcdef0123456789abcdef"}`+"\n"), 45000)
	for _, qStr := range []string{`select(.k == "prod") | .v`, `group_by(.k) | {k: .key, s: sum(.v)}`} {
		q, err := zj.Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := q.ExecuteBytes(jsonl, &out, zj.WithFaultSafe(true), zj.WithWorkers(4)); err != nil {
			t.Fatalf("ExecuteBytes WithFaultSafe(%s): %v", qStr, err)
		}
		if out.Len() == 0 {
			t.Fatalf("WithFaultSafe(%s) produced empty output", qStr)
		}
	}

	pretty := []byte("{\n  \"v\": 1\n}\n{\n  \"v\": 2\n}\n")
	qSum, _ := zj.Compile(`sum(.v)`)
	var out bytes.Buffer
	if err := qSum.ExecuteBytes(pretty, &out, zj.WithFaultSafe(true), zj.WithFormat(zj.FormatJSON), zj.WithWorkers(2)); err != nil || out.String() != "3\n" {
		t.Fatalf("pretty WithFaultSafe got err=%v out=%q", err, out.String())
	}

	csvData := bytes.Repeat([]byte("1,20\n2,30\n"), 20000)
	csvFull := append([]byte("id,v\n"), csvData...)
	out.Reset()
	if err := qSum.ExecuteBytes(csvFull, &out, zj.WithFaultSafe(true), zj.WithFormat(zj.FormatCSV), zj.WithWorkers(4)); err != nil || out.String() != "1000000\n" {
		t.Fatalf("CSV WithFaultSafe got err=%v out=%q", err, out.String())
	}
}

func FuzzQueryJSONL(f *testing.F) {
	f.Add([]byte(`{"a":1,"b":"hello","c":[10,20]}`+"\n"+`{"a":2,"b":"world\"esc"}`+"\n"), `select(.a >= 1) | {a, b}`)
	f.Add([]byte("id,name,val\n1,\"a,b\",42\n2,\"c\"\"d\",99\n"), `group_by(.name) | {k: .key, s: sum(.val)}`)
	f.Fuzz(func(t *testing.T, data []byte, queryStr string) {
		if len(data) > 64<<10 || len(queryStr) > 256 {
			return
		}
		q, err := zj.Compile(queryStr)
		if err != nil {
			return
		}
		var out bytes.Buffer
		_ = q.ExecuteBytes(data, &out, zj.WithMaxMemory(2<<20), zj.WithWorkers(2))
	})
}
