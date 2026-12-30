package main

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
)

func TestParseByteSizeBoundaries(t *testing.T) {
	valid := []struct {
		in   string
		want int64
	}{
		{"1", 1},
		{"512B", 512},
		{"512b", 512},
		{"4K", 4 << 10},
		{"4kb", 4 << 10},
		{"4KiB", 4 << 10},
		{"  64M ", 64 << 20},
		{"64MB", 64 << 20},
		{"64mib", 64 << 20},
		{"2G", 2 << 30},
		{"2GB", 2 << 30},
		{"2GiB", 2 << 30},
		{fmt.Sprintf("%d", int64(math.MaxInt64)), math.MaxInt64},
	}
	for _, tc := range valid {
		got, err := parseByteSize(tc.in)
		if err != nil || got != tc.want {
			t.Fatalf("parseByteSize(%q) = (%d, %v), want (%d, nil)", tc.in, got, err, tc.want)
		}
	}

	invalid := []string{
		"", "   ", "0", "0M", "-1", "-16M", "abc", "12TB", "99999999999G", "1.5G",
	}
	for _, in := range invalid {
		if got, err := parseByteSize(in); err == nil {
			t.Fatalf("parseByteSize(%q) = %d, expected error", in, got)
		}
	}
}

func TestCLIFlagsModesAndErrorCodes(t *testing.T) {
	// 1. -h / --help documents --json, --jsonl, --mmap, --csv, --tsv, --no-header, --strict, --max-memory, --stats:
	for _, flag := range []string{"-h", "--help"} {
		var out, errBuf bytes.Buffer
		if code := run([]string{flag}, strings.NewReader(""), &out, &errBuf); code != 0 {
			t.Fatalf("%s exit=%d stderr=%q", flag, code, errBuf.String())
		}
		help := out.String()
		for _, mustContain := range []string{
			"--raw-output", "--compact-output", "--null-input",
			"--json", "--jsonl", "--csv", "--tsv", "--no-header",
			"--strict", "--mmap", "--jobs", "--max-memory", "--stats", "--version", "--help",
		} {
			if !strings.Contains(help, mustContain) {
				t.Fatalf("help output missing %q:\n%s", mustContain, help)
			}
		}
	}

	// 2. -V / --version & resolvedVersion():
	for _, flag := range []string{"-V", "--version"} {
		var out, errBuf bytes.Buffer
		if code := run([]string{flag}, strings.NewReader(""), &out, &errBuf); code != 0 {
			t.Fatalf("%s exit=%d", flag, code)
		}
		if !strings.HasPrefix(out.String(), "zj ") || !strings.Contains(out.String(), "simd=") {
			t.Fatalf("unexpected version output: %q", out.String())
		}
	}
	origVer := version
	version = "v0.2.99-test"
	if got := resolvedVersion(); got != "v0.2.99-test" {
		version = origVer
		t.Fatalf("resolvedVersion() = %q, want v0.2.99-test", got)
	}
	version = origVer

	// 3. 0-arg default '.' from stdin, -r, -c, -n, combined -rcn, --stats, -j / -jN / --jobs, --max-memory:
	{
		var out, errBuf bytes.Buffer
		code := run(nil, strings.NewReader(`{"hello":"world"}`+"\n"), &out, &errBuf)
		if code != 0 || out.String() != `{"hello":"world"}`+"\n" {
			t.Fatalf("0-arg default '.' got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
	}
	{
		var out, errBuf bytes.Buffer
		code := run([]string{"-rcn", "-j2", "--max-memory", "32M", "--stats", `"ok_" + (42 | tostring)`}, strings.NewReader(""), &out, &errBuf)
		if code != 0 || out.String() != "ok_42\n" {
			t.Fatalf("-rcn got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
		if !strings.Contains(errBuf.String(), "records -> 1 out") {
			t.Fatalf("--stats missing throughput summary on stderr: %q", errBuf.String())
		}
	}
	{
		var out, errBuf bytes.Buffer
		code := run([]string{"--jobs", "2", "-r", `.msg`}, strings.NewReader(`{"msg":"hi"}`+"\n"), &out, &errBuf)
		if code != 0 || out.String() != "hi\n" {
			t.Fatalf("--jobs 2 -r got code=%d out=%q", code, out.String())
		}
	}

	// 4. --json, --jsonl, --csv, --tsv, --no-header, --strict:
	{
		var out, errBuf bytes.Buffer
		pretty := "{\n  \"k\": 99\n}\n"
		if code := run([]string{"--json", `.k`}, strings.NewReader(pretty), &out, &errBuf); code != 0 || out.String() != "99\n" {
			t.Fatalf("--json got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
		out.Reset()
		errBuf.Reset()
		if code := run([]string{"--jsonl", "--strict", `.`}, strings.NewReader(pretty), &out, &errBuf); code != 1 || errBuf.Len() == 0 {
			t.Fatalf("--jsonl --strict on multiline JSON expected exit 1, got code=%d err=%q", code, errBuf.String())
		}
	}
	{
		var out, errBuf bytes.Buffer
		code := run([]string{"--csv", "--no-header", `[$1, ($2 | tonumber)]`}, strings.NewReader("alpha,7\nbeta,8\n"), &out, &errBuf)
		if code != 0 || out.String() != "[\"alpha\",7]\n[\"beta\",8]\n" {
			t.Fatalf("--csv --no-header got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
		out.Reset()
		errBuf.Reset()
		code = run([]string{"--tsv", `-r`, `.name`}, strings.NewReader("id\tname\n1\tada\n"), &out, &errBuf)
		if code != 0 || out.String() != "ada\n" {
			t.Fatalf("--tsv got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
		out.Reset()
		errBuf.Reset()
		if code := run([]string{"--csv", "--strict", `.`}, strings.NewReader("a,b\n1,\"unclosed"), &out, &errBuf); code != 1 {
			t.Fatalf("--csv --strict unclosed quote expected exit 1, got %d", code)
		}
	}

	// 5. Multi-file + '-' stdin + auto .csv/.tsv extension detection + '--' dash-prefixed filename + 0-byte file + --mmap (>= 8.2 MiB):
	tmp := t.TempDir()
	f1 := filepath.Join(tmp, "part1.jsonl")
	fCSV := filepath.Join(tmp, "part2.csv")
	fTSV := filepath.Join(tmp, "part3.tsv")
	fDash := filepath.Join(tmp, "-weird.jsonl")
	fEmpty := filepath.Join(tmp, "empty.jsonl")
	fBig := filepath.Join(tmp, "big.jsonl")

	mustWrite := func(p, s string) {
		t.Helper()
		if err := os.WriteFile(p, []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite(f1, `{"v":1}`+"\n")
	mustWrite(fCSV, "v\n3\n")
	mustWrite(fTSV, "v\n4\n")
	mustWrite(fDash, `{"v":5}`+"\n")
	mustWrite(fEmpty, "")

	{
		var out, errBuf bytes.Buffer
		code := run([]string{`.v`, f1, "-", fCSV, fTSV, fEmpty}, strings.NewReader(`{"v":2}`+"\n"), &out, &errBuf)
		if code != 0 || out.String() != "1\n2\n\"3\"\n\"4\"\n" {
			t.Fatalf("multi-file + stdin got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
	}
	func() {
		// '--' separator allows querying or passing filenames starting with '-':
		origWD, err := os.Getwd()
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Chdir(tmp); err == nil {
			defer func() { _ = os.Chdir(origWD) }()
			var out, errBuf bytes.Buffer
			code := run([]string{"--", `.v`, "-weird.jsonl"}, strings.NewReader(""), &out, &errBuf)
			if code != 0 || out.String() != "5\n" {
				t.Fatalf("'--' dash filename got code=%d out=%q err=%q", code, out.String(), errBuf.String())
			}
		}
		_ = fDash
	}()
	{
		// CSV --no-header .[0] & .and-1 regression check:
		var out, errBuf bytes.Buffer
		if code := run([]string{"--csv", "--no-header", `.[0]`, fCSV}, strings.NewReader(""), &out, &errBuf); code != 0 || out.String() != "\"v\"\n3\n" {
			t.Fatalf("--csv --no-header .[0] got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
		out.Reset()
		if code := run([]string{`.and-1`}, strings.NewReader(`{"and":10}`+"\n"), &out, &errBuf); code != 0 || out.String() != "9\n" {
			t.Fatalf(".and-1 got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
	}
	{
		// 0-byte file with count reducer:
		var out, errBuf bytes.Buffer
		if code := run([]string{`count`, fEmpty}, strings.NewReader(""), &out, &errBuf); code != 0 || out.String() != "0\n" {
			t.Fatalf("0-byte file count got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
	}
	{
		// >= 8.2 MiB file exercising --mmap in-process:
		line := []byte(`{"v":1,"pad":"` + strings.Repeat("m", 128) + `"}` + "\n")
		bf, err := os.Create(fBig)
		if err != nil {
			t.Fatal(err)
		}
		const nBig = 60000
		for range nBig {
			if _, err := bf.Write(line); err != nil {
				t.Fatal(err)
			}
		}
		if err := bf.Close(); err != nil {
			t.Fatal(err)
		}
		var out, errBuf bytes.Buffer
		if code := run([]string{"--mmap", `count`, fBig}, strings.NewReader(""), &out, &errBuf); code != 0 || out.String() != "60000\n" {
			t.Fatalf("--mmap count got code=%d out=%q err=%q", code, out.String(), errBuf.String())
		}
	}

	// 6. CLI Argument, Compile, Missing File, Directory, and Cancel Errors:
	err2Cases := [][]string{
		{"--unknown-flag"},
		{"-rx"},
		{"-j"},
		{"-j", "0"},
		{"-j", "abc"},
		{"-j0"},
		{"--max-memory"},
		{"--max-memory", "0"},
		{"--max-memory", "not_a_size"},
		{`select(`}, // malformed query
	}
	for _, args := range err2Cases {
		var out, errBuf bytes.Buffer
		if code := run(args, strings.NewReader(""), &out, &errBuf); code != 2 || errBuf.Len() == 0 {
			t.Fatalf("args %v got code=%d err=%q, want exit 2", args, code, errBuf.String())
		}
	}

	// Missing file -> exit 1:
	{
		var out, errBuf bytes.Buffer
		if code := run([]string{`.`, filepath.Join(tmp, "does_not_exist.jsonl")}, strings.NewReader(""), &out, &errBuf); code != 1 || errBuf.Len() == 0 {
			t.Fatalf("missing file got code=%d err=%q, want exit 1", code, errBuf.String())
		}
	}
	// Directory path -> exit 1:
	{
		var out, errBuf bytes.Buffer
		if code := run([]string{`.`, tmp}, strings.NewReader(""), &out, &errBuf); code != 1 || errBuf.Len() == 0 {
			t.Fatalf("directory path got code=%d err=%q, want exit 1", code, errBuf.String())
		}
	}
	// context.Canceled -> exit 130:
	{
		var errBuf bytes.Buffer
		if code := reportErr(&errBuf, context.Canceled); code != 130 || errBuf.Len() != 0 {
			t.Fatalf("reportErr(context.Canceled) = %d (%q), want 130", code, errBuf.String())
		}
	}
}

type epipeWriter struct {
	err error
}

func (w epipeWriter) Write(_ []byte) (int, error) {
	return 0, w.err
}

func TestCLIBrokenPipeExitsZeroSilently(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX EPIPE broken-pipe semantics apply to Unix")
	}

	// 1. Direct wrapped syscall.EPIPE error on stdout flush:
	var errBuf bytes.Buffer
	bigInput := strings.Repeat(`{"id":1,"msg":"fill_256k_bufio_writer_buffer_0123456789abcdef"}`+"\n", 8000)
	code := run([]string{`.`}, strings.NewReader(bigInput), epipeWriter{err: fmt.Errorf("write: %w", syscall.EPIPE)}, &errBuf)
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("wrapped EPIPE got code=%d stderr=%q, want code=0 empty stderr", code, errBuf.String())
	}

	// 2. Real OS pipe with closed read end:
	pr, pw, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	_ = pr.Close() // close reader immediately so writes trigger kernel EPIPE!
	defer pw.Close()

	errBuf.Reset()
	code = run([]string{`.`}, strings.NewReader(bigInput), pw, &errBuf)
	if code != 0 || errBuf.Len() != 0 {
		t.Fatalf("real closed os.Pipe got code=%d stderr=%q, want code=0 empty stderr", code, errBuf.String())
	}
}
