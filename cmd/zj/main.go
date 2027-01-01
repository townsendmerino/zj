package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/signal"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/townsendmerino/zj"
)

var version = ""

func resolvedVersion() string {
	if version != "" {
		return version
	}
	if bi, ok := debug.ReadBuildInfo(); ok && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
		return bi.Main.Version
	}
	return "dev"
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	var (
		rawOut     bool
		compact    = true
		nullInput  bool
		strict     bool
		useMmap    bool
		csvHeader  = true
		showStats  bool
		workers    = runtime.GOMAXPROCS(0)
		format     = zj.FormatAuto
		maxMem     int64
		positional []string
	)

	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			positional = append(positional, args[i+1:]...)
			break
		}
		if !strings.HasPrefix(a, "-") || a == "-" {
			positional = append(positional, a)
			continue
		}
		switch a {
		case "-h", "--help":
			printUsage(stdout)
			return 0
		case "-V", "--version":
			fmt.Fprintf(stdout, "zj %s (%s, simd=%v)\n", resolvedVersion(), runtime.Version(), zj.SIMDEnabled())
			return 0
		case "-r", "--raw-output":
			rawOut = true
		case "-c", "--compact-output":
			compact = true
		case "-n", "--null-input":
			nullInput = true
		case "--strict":
			strict = true
		case "--mmap":
			useMmap = true
		case "--csv":
			format = zj.FormatCSV
		case "--tsv":
			format = zj.FormatTSV
		case "--json":
			format = zj.FormatJSON
		case "--jsonl":
			format = zj.FormatJSONL
		case "--no-header":
			csvHeader = false
		case "--stats":
			showStats = true
		case "-j", "--jobs":
			if i+1 >= len(args) {
				fmt.Fprintln(stderr, "zj: -j requires a worker count")
				return 2
			}
			i++
			v, err := strconv.Atoi(args[i])
			if err != nil || v < 1 {
				fmt.Fprintf(stderr, "zj: invalid worker count %q\n", args[i])
				return 2
			}
			workers = v
		case "--max-memory":
			if i+1 >= len(args) {
				fmt.Fprintln(stderr, "zj: --max-memory requires a byte size (e.g. 256M)")
				return 2
			}
			i++
			v, err := parseByteSize(args[i])
			if err != nil || v <= 0 {
				fmt.Fprintf(stderr, "zj: invalid --max-memory %q\n", args[i])
				return 2
			}
			maxMem = v
		default:
			if strings.HasPrefix(a, "-j") && len(a) > 2 && ((a[2] >= '0' && a[2] <= '9') || a[2] == '-' || a[2] == '+') {
				v, err := strconv.Atoi(a[2:])
				if err != nil || v < 1 {
					fmt.Fprintf(stderr, "zj: invalid worker count %q\n", a[2:])
					return 2
				}
				workers = v
				continue
			}
			if len(a) > 2 && a[0] == '-' && a[1] != '-' {
				var wantRaw, wantCompact, wantNull bool
				okCombined := true
				for _, ch := range a[1:] {
					switch ch {
					case 'r':
						wantRaw = true
					case 'c':
						wantCompact = true
					case 'n':
						wantNull = true
					default:
						okCombined = false
					}
					if !okCombined {
						break
					}
				}
				if okCombined {
					if wantRaw {
						rawOut = true
					}
					if wantCompact {
						compact = true
					}
					if wantNull {
						nullInput = true
					}
					continue
				}
			}
			if len(positional) == 0 && isLeadingMinusQuery(a) {
				positional = append(positional, a)
				continue
			}
			fmt.Fprintf(stderr, "zj: unknown flag %q\n", a)
			return 2
		}
	}

	queryStr := "."
	var files []string
	if len(positional) > 0 {
		queryStr = positional[0]
		files = positional[1:]
	}

	q, err := zj.Compile(queryStr)
	if err != nil {
		fmt.Fprintf(stderr, "zj: %s\n", cleanErrMsg(err))
		return 2
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	bw := bufio.NewWriterSize(stdout, 256<<10)
	var totalStats zj.Stats
	t0 := time.Now()

	baseOpts := []zj.Option{
		zj.WithContext(ctx),
		zj.WithWorkers(workers),
		zj.WithRawOutput(rawOut),
		zj.WithCompact(compact),
		zj.WithNullInput(nullInput),
		zj.WithCSVHeader(csvHeader),
		zj.WithStrict(strict),
		zj.WithMaxMemory(maxMem),
	}

	if nullInput || len(files) == 0 {
		var st zj.Stats
		opts := append(slicesClone(baseOpts), zj.WithFormat(format), zj.WithStats(&st))
		if err := execInterruptibleReader(ctx, stdin, q, bw, opts); err != nil {
			return reportErr(stderr, err)
		}
		addStats(&totalStats, &st)
	} else if len(files) == 1 {
		path := files[0]
		var st zj.Stats
		fFmt := format
		if fFmt == zj.FormatAuto {
			fFmt = inferFileFormat(path)
		}
		opts := append(slicesClone(baseOpts), zj.WithFormat(fFmt), zj.WithStats(&st))
		if path == "-" {
			if err := execInterruptibleReader(ctx, stdin, q, bw, opts); err != nil {
				return reportErr(stderr, err)
			}
		} else if err := execOneFile(q, path, bw, opts, maxMem, useMmap); err != nil {
			_ = bw.Flush()
			return reportErr(stderr, err)
		}
		addStats(&totalStats, &st)
	} else {
		lw := &lockedCancelWriter{w: bw}
		sessOpts := append(slicesClone(baseOpts), zj.WithFormat(format), zj.WithStats(&totalStats))
		sess := q.NewSession(lw, sessOpts...)
		for _, path := range files {
			if sess.ReachedLimit() {
				break
			}
			fFmt := format
			if fFmt == zj.FormatAuto {
				fFmt = inferFileFormat(path)
			}
			fileOpts := []zj.Option{zj.WithFormat(fFmt)}
			if path == "-" {
				if err := execInterruptibleSessionStream(ctx, stdin, sess, lw, fileOpts); err != nil {
					_ = lw.closeAndFlush()
					return reportErr(stderr, err)
				}
				continue
			}
			if err := execOneFileSession(sess, path, fileOpts, maxMem, useMmap); err != nil {
				_ = lw.closeAndFlush()
				return reportErr(stderr, err)
			}
		}
		if err := sess.Finish(); err != nil {
			_ = lw.closeAndFlush()
			return reportErr(stderr, err)
		}
	}

	if err := bw.Flush(); err != nil {
		return reportErr(stderr, err)
	}

	if showStats {
		dt := time.Since(t0)
		mbps := 0.0
		if dt > 0 {
			mbps = (float64(totalStats.BytesRead) / (1024 * 1024)) / dt.Seconds()
		}
		fmt.Fprintf(stderr, "zj: %d records -> %d out (%d skipped) | %.2f MiB in %s (%.1f MiB/s, workers=%d, simd=%v)\n",
			totalStats.RecordsRead, totalStats.RecordsEmitted, totalStats.RecordsSkipped,
			float64(totalStats.BytesRead)/(1024*1024), dt.Round(100*time.Microsecond), mbps, workers, zj.SIMDEnabled())
	} else if totalStats.RecordsSkipped > 0 {
		if totalStats.RecordsSkipped == 1 {
			fmt.Fprintln(stderr, "zj: skipped 1 malformed record (use --strict to fail)")
		} else {
			fmt.Fprintf(stderr, "zj: skipped %d malformed records (use --strict to fail)\n", totalStats.RecordsSkipped)
		}
	}
	return 0
}

type lockedCancelWriter struct {
	mu     sync.Mutex
	w      *bufio.Writer
	closed bool
}

func (lw *lockedCancelWriter) Write(p []byte) (int, error) {
	lw.mu.Lock()
	defer lw.mu.Unlock()
	if lw.closed {
		return 0, context.Canceled
	}
	return lw.w.Write(p)
}

func (lw *lockedCancelWriter) closeAndFlush() error {
	lw.mu.Lock()
	defer lw.mu.Unlock()
	lw.closed = true
	return lw.w.Flush()
}

func execInterruptibleReader(ctx context.Context, r io.Reader, q *zj.Query, bw *bufio.Writer, opts []zj.Option) error {
	if r != os.Stdin {
		return q.ExecuteStream(r, bw, opts...)
	}
	lw := &lockedCancelWriter{w: bw}
	errCh := make(chan error, 1)
	go func() {
		errCh <- q.ExecuteStream(r, lw, opts...)
	}()
	select {
	case err := <-errCh:
		if ferr := lw.closeAndFlush(); err == nil {
			err = ferr
		}
		return err
	case <-ctx.Done():
		_ = lw.closeAndFlush()
		return ctx.Err()
	}
}

func execInterruptibleSessionStream(ctx context.Context, r io.Reader, sess *zj.Session, lw *lockedCancelWriter, opts []zj.Option) error {
	if r != os.Stdin {
		return sess.ExecuteStream(r, opts...)
	}
	errCh := make(chan error, 1)
	go func() {
		errCh <- sess.ExecuteStream(r, opts...)
	}()
	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		_ = lw.closeAndFlush()
		return ctx.Err()
	}
}

func execOneFileSession(sess *zj.Session, path string, opts []zj.Option, maxMem int64, useMmap bool) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	fi, err := f.Stat()
	if err == nil && fi.Mode().IsRegular() {
		sz := fi.Size()
		if sz == 0 {
			return sess.ExecuteBytes(nil, opts...)
		}
		if useMmap && (maxMem == 0 || sz <= maxMem) {
			if mapped, unmap, ok := tryMmapFile(f, sz); ok {
				defer unmap()
				mOpts := append(slicesClone(opts), zj.WithFaultSafe(true))
				return sess.ExecuteBytes(mapped, mOpts...)
			}
		}
		return sess.ExecuteReaderAt(f, sz, opts...)
	}
	return sess.ExecuteStream(f, opts...)
}

func execOneFile(q *zj.Query, path string, w io.Writer, opts []zj.Option, maxMem int64, useMmap bool) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	fi, err := f.Stat()
	if err == nil && fi.Mode().IsRegular() {
		sz := fi.Size()
		if sz == 0 {
			return q.ExecuteBytes(nil, w, opts...)
		}
		if useMmap && (maxMem == 0 || sz <= maxMem) {
			if mapped, unmap, ok := tryMmapFile(f, sz); ok {
				defer unmap()
				mOpts := append(slicesClone(opts), zj.WithFaultSafe(true))
				return q.ExecuteBytes(mapped, w, mOpts...)
			}
		}
		return q.ExecuteReaderAt(f, sz, w, opts...)
	}
	return q.ExecuteStream(f, w, opts...)
}

func inferFileFormat(path string) zj.Format {
	lower := strings.ToLower(path)
	switch {
	case strings.HasSuffix(lower, ".csv"):
		return zj.FormatCSV
	case strings.HasSuffix(lower, ".tsv"):
		return zj.FormatTSV
	case strings.HasSuffix(lower, ".jsonl"), strings.HasSuffix(lower, ".ndjson"):
		return zj.FormatJSONL
	default:
		return zj.FormatAuto
	}
}

func addStats(dst, src *zj.Stats) {
	dst.BytesRead += src.BytesRead
	dst.RecordsRead += src.RecordsRead
	dst.RecordsSkipped += src.RecordsSkipped
	dst.RecordsEmitted += src.RecordsEmitted
}

func slicesClone(s []zj.Option) []zj.Option {
	out := make([]zj.Option, len(s), len(s)+2)
	copy(out, s)
	return out
}

func isASCIIAlpha(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isLeadingMinusQuery(a string) bool {
	if len(a) < 2 || a[0] != '-' {
		return false
	}
	switch a[1] {
	case '.', '(', '[', '$', ' ', '\t', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		return true
	case '-':
		if len(a) > 2 && !isASCIIAlpha(a[2]) {
			_, err := zj.Compile(a)
			return err == nil
		}
		return false
	default:
		return false
	}
}

func cleanErrMsg(err error) string {
	return strings.TrimPrefix(err.Error(), "zj: ")
}

func reportErr(stderr io.Writer, err error) int {
	if isBrokenPipe(err) {
		return 0
	}
	if errors.Is(err, context.Canceled) {
		return 130
	}
	fmt.Fprintf(stderr, "zj: %s\n", cleanErrMsg(err))
	return 1
}

func parseByteSize(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("empty size")
	}
	mult := int64(1)
	upper := strings.ToUpper(s)
	switch {
	case strings.HasSuffix(upper, "GIB"), strings.HasSuffix(upper, "GB"), strings.HasSuffix(upper, "G"):
		mult = 1 << 30
		s = strings.TrimRight(s, "gGiIbB")
	case strings.HasSuffix(upper, "MIB"), strings.HasSuffix(upper, "MB"), strings.HasSuffix(upper, "M"):
		mult = 1 << 20
		s = strings.TrimRight(s, "mMiIbB")
	case strings.HasSuffix(upper, "KIB"), strings.HasSuffix(upper, "KB"), strings.HasSuffix(upper, "K"):
		mult = 1 << 10
		s = strings.TrimRight(s, "kKiIbB")
	case strings.HasSuffix(upper, "B"):
		s = strings.TrimRight(s, "bB")
	}
	v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil || v <= 0 || v > math.MaxInt64/mult {
		return 0, fmt.Errorf("invalid byte size")
	}
	return v * mult, nil
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `Usage: zj [flags] [query] [files...]

Multi-core SIMD JSON, JSONL, CSV, and TSV query & analytics engine.

Flags:
  -r, --raw-output       Output raw unquoted strings (jq -r)
  -c, --compact-output   Compact single-line JSON output (default true)
  -n, --null-input       Evaluate query once with null input (jq -n)
      --json             Parse input as multi-line / concatenated JSON
      --jsonl            Parse input as newline-delimited JSONL (NDJSON)
      --csv              Parse input as RFC-4180 CSV (header row enabled by default)
      --tsv              Parse input as TSV (header row enabled by default)
      --no-header        Treat row 1 of CSV/TSV as data ($1, $2, ...)
      --strict           Fail on malformed JSON records or invalid CSV quotes
      --mmap             Use read-only memory mapping for large files (>= 8 MiB)
  -j, --jobs N           Worker goroutines (default GOMAXPROCS)
      --max-memory SIZE  Memory ceiling (e.g. 128M, 1G)
      --stats            Print throughput summary to stderr
  -V, --version          Print version and hardware SIMD status
  -h, --help             Show this help
`)
}
