package main

// Regression tests for the command-line findings from the December 2026 correctness review
// (zj at v0.2.1).

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// reproCLI runs the command in-process and returns what it wrote and its exit status.
func reproCLI(stdin string, args ...string) (stdout, stderr string, code int) {
	var out, errBuf bytes.Buffer
	code = run(args, strings.NewReader(stdin), &out, &errBuf)
	return out.String(), errBuf.String(), code
}

func reproWrite(t *testing.T, dir, name, content string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestJSONLAndNDJSONFileExtensionsSelectJSONL(t *testing.T) {
	dir := t.TempDir()
	// Single truncated line with commas and no second line: only the .jsonl/.ndjson extension identifies JSONL.
	const cutOnly = `,"/r0","status":200,"ms":10}` + "\n"
	for _, ext := range []string{".jsonl", ".ndjson", ".JSONL", ".NDJSON"} {
		p := reproWrite(t, dir, "part"+ext, cutOnly)
		out, stderr, code := reproCLI("", "count", p)
		if code != 0 || out != "0\n" {
			t.Fatalf("zj count %s = %q (code=%d, stderr=%q), want \"0\\n\"", filepath.Base(p), out, code, stderr)
		}
		_, _, strictCode := reproCLI("", "--strict", "count", p)
		if strictCode == 0 {
			t.Fatalf("zj --strict count %s succeeded on truncated JSONL, want non-zero", filepath.Base(p))
		}
	}
}

// zj-3. `zj QUERY a.jsonl b.jsonl` runs the whole query once per file and prints the results
// one after the other. For a plain filter that changes nothing. For count, sum, group_by,
// sort_by and limit it prints one answer per file with no file name, where jq treats all the
// files as one stream. A glob over daily logs prints one table per day, and the output reads
// like a single table with some keys repeated.
//
// Several files should give what the same bytes give on standard input. The `.ms` filter is
// the control and passes today.
func TestReproReducersTreatSeveralFilesAsOneStream(t *testing.T) {
	dir := t.TempDir()
	monday := `{"r":"/a","ms":1}` + "\n" + `{"r":"/b","ms":5}` + "\n"
	tuesday := `{"r":"/a","ms":2}` + "\n" + `{"r":"/a","ms":10}` + "\n"
	mon := reproWrite(t, dir, "mon.jsonl", monday)
	tue := reproWrite(t, dir, "tue.jsonl", tuesday)

	queries := []string{
		`count`,
		`sum(.ms)`,
		`group_by(.r) | {r: .key, n: count, s: sum(.ms)}`,
		`sort_by(.ms) | .ms`,
		`rsort_by(.ms) | limit(1) | .ms`,
		`reverse | .ms`,
		`limit(3) | .ms`,
		`.ms`, // control
	}
	for _, query := range queries {
		fromFiles, stderr, code := reproCLI("", query, mon, tue)
		if code != 0 {
			t.Fatalf("zj %q mon.jsonl tue.jsonl: exit %d, %s", query, code, stderr)
		}
		fromStdin, stderr, code := reproCLI(monday+tuesday, query)
		if code != 0 {
			t.Fatalf("zj %q on standard input: exit %d, %s", query, code, stderr)
		}
		if fromFiles != fromStdin {
			t.Errorf("zj %q:\n  two files:             %q\n  the same bytes on stdin: %q", query, fromFiles, fromStdin)
		}
	}

	// Verify multi-file CSVs keep their own header rows (even with reordered columns) and honor --mmap:
	csv1 := reproWrite(t, dir, "day1.csv", "route,ms\n/a,10\n/b,5\n")
	csv2 := reproWrite(t, dir, "day2.csv", "ms,route\n20,/a\n15,/b\n")
	for _, extra := range [][]string{nil, {"--mmap"}} {
		args := append(append([]string{}, extra...), `group_by(.route) | {r: .key, n: count, s: sum(.ms)}`, csv1, csv2)
		out, stderr, code := reproCLI("", args...)
		if code != 0 {
			t.Fatalf("multi-file CSV %v: exit %d, %s", extra, code, stderr)
		}
		const wantCSV = `{"r":"/a","n":2,"s":30}` + "\n" + `{"r":"/b","n":2,"s":20}` + "\n"
		if out != wantCSV {
			t.Fatalf("multi-file CSV %v:\ngot:  %q\nwant: %q", extra, out, wantCSV)
		}
	}
}

// zj-4. A record that fails to parse is skipped by default. The run says nothing about it:
// standard error is empty, the exit status is 0, and --stats counts only the records that
// parsed. Here two of four records hold NaN or Infinity, which Python's json.dumps writes by
// default and jq accepts; `zj count` prints 2 and `jq -s length` prints 4.
//
// A run that skipped records should say how many, on standard error or in its exit status,
// and --stats should account for them. The second check accepts any wording that uses one of
// the words skipped, malformed, invalid or dropped.
func TestReproSkippedRecordsAreReported(t *testing.T) {
	path := reproWrite(t, t.TempDir(), "train.jsonl",
		`{"step":1,"loss":0.5}`+"\n"+
			`{"step":2,"loss":NaN}`+"\n"+
			`{"step":3,"loss":0.25}`+"\n"+
			`{"step":4,"loss":Infinity}`+"\n")

	out, stderr, code := reproCLI("", "count", path)
	if out != "2\n" {
		t.Fatalf("zj count = %q (exit %d, %s), want 2: the test expects two of the four records to be skipped", out, code, stderr)
	}
	if code == 0 && stderr == "" {
		t.Errorf("zj count printed 2 for a four-record file, with exit status 0 and nothing on standard error about the two it skipped")
	}

	_, stderr, _ = reproCLI("", "--stats", "count", path)
	lower := strings.ToLower(stderr)
	mentioned := false
	for _, word := range []string{"skip", "malformed", "invalid", "dropped"} {
		mentioned = mentioned || strings.Contains(lower, word)
	}
	if !mentioned {
		t.Errorf("--stats does not account for the two skipped records: %q", strings.TrimSpace(stderr))
	}
}

// zj-6. A query that starts with a minus sign is taken for a flag: `zj '-.a'` stops with
// "unknown flag", where jq prints -1. The same query after `--` works today (the control).
// An argument that is not a known flag and is where the query belongs should be the query.
func TestReproQueryStartingWithMinusIsNotTakenForAFlag(t *testing.T) {
	const input = `{"a":1}` + "\n"
	if out, stderr, code := reproCLI(input, "--", "-.a"); out != "-1\n" || code != 0 {
		t.Fatalf("control: zj -- '-.a' = %q, exit %d, %s; want -1", out, code, stderr)
	}
	for _, q := range []string{"-.a", "-1", "-(.a)", "--1", "-(length)"} {
		want := "-1\n"
		if q == "--1" {
			want = "1\n"
		}
		if out, stderr, code := reproCLI(input, q); out != want || code != 0 {
			t.Errorf("zj %q = %q, exit %d, %s; want %q", q, out, code, strings.TrimSpace(stderr), want)
		}
	}
	if out, stderr, code := reproCLI(input, "--.a"); out != "1\n" || code != 0 {
		t.Errorf("zj '--.a' = %q, exit %d, %s; want \"1\\n\"", out, code, strings.TrimSpace(stderr))
	}
	// Leading-minus queries containing 'n', 'r', or 'c' must not mutate -n/-r/-c while probing combined short flags:
	const multiInput = `{"step_index":0,"count":4}` + "\n" + `{"step_index":2,"count":9}` + "\n"
	if out, stderr, code := reproCLI(multiInput, "-.step_index"); out != "0\n-2\n" || code != 0 {
		t.Errorf("zj '-.step_index' = %q, exit %d, %s; want \"0\\n-2\\n\" (must not set -n)", out, code, strings.TrimSpace(stderr))
	}
	if out, stderr, code := reproCLI(multiInput, "-(.count + 1)"); out != "-5\n-10\n" || code != 0 {
		t.Errorf("zj '-(.count + 1)' = %q, exit %d, %s; want \"-5\\n-10\\n\"", out, code, strings.TrimSpace(stderr))
	}
	if out, stderr, code := reproCLI(multiInput, `-.missing // "raw_str"`); out != "\"raw_str\"\n\"raw_str\"\n" || code != 0 {
		t.Errorf("zj '-.missing // \"raw_str\"' = %q, exit %d, %s; want quoted JSON strings (must not set -r)", out, code, strings.TrimSpace(stderr))
	}
	// Real combined short flags (-rn, -rc) must continue to take effect:
	if out, stderr, code := reproCLI("", "-rn", `"hello"`); out != "hello\n" || code != 0 {
		t.Errorf("zj -rn '\"hello\"' = %q, exit %d, %s; want \"hello\\n\"", out, code, strings.TrimSpace(stderr))
	}
	// Mistyped flags (including single-dash words that happen to parse as unary minus on jq builtins/literals!)
	// must all be rejected with exit 2 and "unknown flag":
	for _, badFlag := range []string{
		"--jsnol", "--null", "-rx", "-x",
		"-null", "-true", "-false", "-type", "-keys", "-not", "-length", "-strict", "-json", "-csv", "-tsv",
	} {
		_, stderr, code := reproCLI(input, badFlag)
		if code != 2 || !strings.Contains(stderr, "unknown flag") {
			t.Errorf("zj %q: exit %d, stderr %q; want exit 2 with unknown flag", badFlag, code, stderr)
		}
	}
}

// zj-6. Errors that come from the package already start with "zj: ", and the command adds
// its own prefix in front, so the user sees "zj: zj: syntax error: ...".
func TestReproErrorMessagesCarryThePrefixOnce(t *testing.T) {
	path := reproWrite(t, t.TempDir(), "in.jsonl", `{"a":1}`+"\n"+`{"a":NaN}`+"\n")
	for _, args := range [][]string{
		{".a |"},                          // a query that does not parse
		{"--strict", ".a", path},          // a malformed record under --strict
		{"--max-memory", "1", ".a", path}, // the memory limit
	} {
		_, stderr, code := reproCLI("", args...)
		if code == 0 {
			t.Fatalf("zj %q: exit 0, want an error", args)
		}
		if strings.Contains(stderr, "zj: zj:") {
			t.Errorf("zj %q: %s", args, strings.TrimSpace(stderr))
		}
	}
}

func TestAuditCLISingleVsMultiFileQuantileAndSkipParity(t *testing.T) {
	dir := t.TempDir()
	var buf strings.Builder
	for i := range 70000 {
		buf.WriteString(`{"ms":`)
		buf.WriteString(strings.TrimSpace(strings.Join([]string{string(rune('0' + (i % 9)))}, "")))
		buf.WriteString("}\n")
	}
	dataPath := reproWrite(t, dir, "data.jsonl", buf.String())
	emptyPath := reproWrite(t, dir, "empty.jsonl", "")

	singleOut, sErr, sCode := reproCLI("", "-j", "4", "p99(.ms)", dataPath)
	if sCode != 0 {
		t.Fatalf("single-file p99 failed: code=%d stderr=%q", sCode, sErr)
	}
	multiOut, mErr, mCode := reproCLI("", "-j", "4", "p99(.ms)", dataPath, emptyPath)
	if mCode != 0 {
		t.Fatalf("multi-file p99 failed: code=%d stderr=%q", mCode, mErr)
	}
	if singleOut != multiOut {
		t.Fatalf("p99 single-file (%q) != multi-file with empty.jsonl (%q)", singleOut, multiOut)
	}

	// Verify CLI skipped-record reporting is identical across `count`, `.step`, and `select(.step > 0) | count`
	// when a malformed token is nested inside an unreferenced object:
	nestedBad := reproWrite(t, dir, "nested_bad.jsonl",
		`{"step":1,"nested":{"loss":0.5}}`+"\n"+
			`{"step":2,"nested":{"loss":NaN}}`+"\n"+
			`{"step":0,"nested":{"loss":Infinity}}`+"\n")
	for _, q := range []string{"count", ".step", "select(.step > 0) | count"} {
		out, stderr, code := reproCLI("", q, nestedBad)
		if code != 0 || out != "1\n" {
			t.Fatalf("zj %q on nested_bad.jsonl = %q (code=%d, stderr=%q), want \"1\\n\"", q, out, code, stderr)
		}
		if !strings.Contains(stderr, "skipped 2 malformed records") {
			t.Fatalf("zj %q stderr = %q, want 'skipped 2 malformed records'", q, stderr)
		}
	}
}
