package zj

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/bits"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/zj/internal/simd"
)

// Format specifies the input wire format for ExecuteBytes and ExecuteStream.
type Format uint8

const (
	FormatAuto Format = iota
	FormatJSONL
	FormatJSON
	FormatCSV
	FormatTSV
)

// Stats reports execution metrics when WithStats is configured.
type Stats struct {
	BytesRead      int64
	RecordsRead    int64
	RecordsEmitted int64
}

type execConfig struct {
	ctx       context.Context
	workers   int
	format    Format
	rawOut    bool
	compact   bool
	nullInput bool
	csvHeader bool
	strict    bool
	faultSafe bool
	maxMemory int64
	stats     *Stats
}

// Option configures query execution behavior.
type Option func(*execConfig)

// WithWorkers sets the maximum number of parallel execution goroutines (defaults to GOMAXPROCS).
func WithWorkers(n int) Option {
	return func(c *execConfig) {
		if n > 0 {
			c.workers = n
		}
	}
}

// WithFormat explicitly selects JSONL, JSON, CSV, TSV, or FormatAuto detection.
func WithFormat(f Format) Option {
	return func(c *execConfig) { c.format = f }
}

// WithRawOutput enables jq "-r" (--raw-output) mode: top-level strings are written unquoted.
func WithRawOutput(raw bool) Option {
	return func(c *execConfig) { c.rawOut = raw }
}

// WithCompact controls compact single-line JSON output (true by default, matching jq -c).
func WithCompact(compact bool) Option {
	return func(c *execConfig) { c.compact = compact }
}

// WithNullInput evaluates the query once against a single null input without reading records (jq -n).
func WithNullInput(nullIn bool) Option {
	return func(c *execConfig) { c.nullInput = nullIn }
}

// WithCSVHeader controls whether row 1 of CSV/TSV inputs defines named field headers (true by default).
func WithCSVHeader(hasHeader bool) Option {
	return func(c *execConfig) { c.csvHeader = hasHeader }
}

// WithStrict enables strict syntax errors on malformed input lines instead of skipping invalid records.
func WithStrict(strict bool) Option {
	return func(c *execConfig) { c.strict = strict }
}

// WithMaxMemory enforces an upper bound in bytes on buffered records, chunks, and aggregation state.
func WithMaxMemory(bytes int64) Option {
	return func(c *execConfig) { c.maxMemory = bytes }
}

// WithContext binds cancellation and deadline propagation to query execution.
func WithContext(ctx context.Context) Option {
	return func(c *execConfig) {
		if ctx != nil {
			c.ctx = ctx
		}
	}
}

// WithStats populates s with byte and record counters upon completion.
func WithStats(s *Stats) Option {
	return func(c *execConfig) { c.stats = s }
}

// WithFaultSafe enables per-goroutine runtime/debug.SetPanicOnFault recovery for memory-mapped slices.
func WithFaultSafe(enable bool) Option {
	return func(c *execConfig) { c.faultSafe = enable }
}

func runFaultSafe(enable bool, fn func() error) (err error) {
	if !enable {
		return fn()
	}
	prev := debug.SetPanicOnFault(true)
	defer func() {
		debug.SetPanicOnFault(prev)
		if r := recover(); r != nil {
			err = fmt.Errorf("zj: memory fault while reading input: %v", r)
		}
	}()
	return fn()
}

func defaultConfig(opts []Option) execConfig {
	cfg := execConfig{
		ctx:       context.Background(),
		workers:   runtime.GOMAXPROCS(0),
		format:    FormatAuto,
		compact:   true,
		csvHeader: true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.workers < 1 {
		cfg.workers = 1
	}
	return cfg
}

const (
	defaultChunkSize = 2 << 20 // 2 MiB L2-friendly worker shard size
	maxExactQuantile = 65536   // exact sample cap per group bucket (512 KiB) before reservoir sampling
)

type errBox struct {
	err error
}

var outBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 0, 256<<10)
		return &b
	},
}

func stripUTF8BOM(b []byte) []byte {
	if len(b) >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF {
		return b[3:]
	}
	return b
}

// readUntilFullOrEOF fills buf up to len(buf) or genuine io.EOF, never swallowing io.ErrUnexpectedEOF
// or transient upstream reader errors.
func readUntilFullOrEOF(r io.Reader, buf []byte) (n int, eof bool, err error) {
	for n < len(buf) {
		nr, rerr := r.Read(buf[n:])
		n += nr
		if rerr == io.EOF {
			return n, true, nil
		}
		if rerr != nil {
			return n, false, rerr
		}
	}
	return n, false, nil
}

// ExecuteBytes evaluates q over an in-memory or memory-mapped byte slice and streams formatted output to w.
func (q *Query) ExecuteBytes(data []byte, w io.Writer, opts ...Option) error {
	cfg := defaultConfig(opts)
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.nullInput {
		return q.execSingleNull(w, &cfg)
	}
	origLen := int64(len(data))
	data = stripUTF8BOM(data)
	if len(data) == 0 {
		if q.hasAgg {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}
	if cfg.stats != nil {
		cfg.stats.BytesRead = origLen
	}

	fmtMode := detectFormat(data, cfg.format)
	return runFaultSafe(cfg.faultSafe, func() error {
		switch fmtMode {
		case FormatCSV:
			return q.execTabularBytes(data, ',', true, w, &cfg)
		case FormatTSV:
			return q.execTabularBytes(data, '\t', false, w, &cfg)
		default:
			return q.execJSONBytes(data, w, &cfg)
		}
	})
}

// ExecuteStream evaluates q over an arbitrary io.Reader in bounded streaming chunks and writes output to w.
func (q *Query) ExecuteStream(r io.Reader, w io.Writer, opts ...Option) error {
	cfg := defaultConfig(opts)
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.nullInput {
		return q.execSingleNull(w, &cfg)
	}

	initCap64 := int64(defaultChunkSize)
	if cfg.maxMemory > 0 {
		// Keep initial peek buffer <= maxMemory/4 so carry + readScratch fits within maxMemory without 32-bit int overflow!
		initCap64 = min(initCap64, max(int64(4096), cfg.maxMemory/4))
	}
	initBuf := make([]byte, int(initCap64))
	n0, eof0, err0 := readUntilFullOrEOF(r, initBuf)
	if err0 != nil {
		return err0
	}
	if n0 == 0 {
		if q.hasAgg {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}
	if eof0 {
		return q.ExecuteBytes(initBuf[:n0], w, opts...)
	}

	firstChunk := stripUTF8BOM(initBuf[:n0])
	fmtMode := detectFormat(firstChunk, cfg.format)

	if fmtMode != FormatCSV && fmtMode != FormatTSV {
		// Distinguish single-line NDJSON/JSONL (including JSONL of arrays `[1,2]\n[3,4]\n`)
		// from multi-line pretty-printed JSON objects or a single top-level JSON array `[\n  {...}`!
		pos := skipWS(firstChunk, 0)
		if pos < len(firstChunk) {
			nl := bytes.IndexByte(firstChunk[pos:], '\n')
			isSingleLineNDJSON := false
			if nl >= 0 {
				firstLine := bytes.TrimRight(firstChunk[pos:pos+nl], "\r")
				if endV, ok := skipValueFast(firstLine, 0); ok && endV > 0 {
					// Line 1 starts with at least one complete self-contained JSON value!
					// Check if there are further lines after `\n` (NDJSON) vs trailing whitespace only.
					restPos := skipWS(firstChunk, pos+nl+1)
					if restPos < len(firstChunk) {
						isSingleLineNDJSON = true
					}
				}
			}
			if !isSingleLineNDJSON {
				return q.execMultiLineJSONStream(firstChunk, int64(n0), r, w, &cfg)
			}
		}
	}

	return q.execStreamingChunks(firstChunk, int64(n0), r, fmtMode, w, &cfg)
}

func detectFormat(data []byte, requested Format) Format {
	if requested != FormatAuto {
		return requested
	}
	pos := skipWS(data, 0)
	if pos >= len(data) {
		return FormatJSONL
	}
	c := data[pos]
	if c == '{' || c == '[' {
		return FormatJSONL
	}
	lineEnd := bytes.IndexByte(data[pos:min(len(data), pos+4096)], '\n')
	var line []byte
	if lineEnd >= 0 {
		line = data[pos : pos+lineEnd]
	} else {
		line = data[pos:min(len(data), pos+4096)]
	}
	line = bytes.TrimRight(line, "\r")
	if c == '"' {
		_, _, nxt, ok := scanString(line, 0)
		if ok {
			nxt = skipWS(line, nxt)
			if nxt < len(line) {
				if line[nxt] == ',' {
					return FormatCSV
				}
				if line[nxt] == '\t' {
					return FormatTSV
				}
			}
		}
		return FormatJSONL
	}
	if _, nxt, ok := parseAt(line, 0); ok && skipWS(line, nxt) == len(line) {
		return FormatJSONL
	}
	if bytes.IndexByte(line, '\t') >= 0 {
		return FormatTSV
	}
	if bytes.IndexByte(line, ',') >= 0 {
		return FormatCSV
	}
	return FormatJSONL
}

func (q *Query) execSingleNull(w io.Writer, cfg *execConfig) error {
	redIdx := q.firstReducerIdx()
	if redIdx >= 0 {
		wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
		var memUsed atomic.Int64
		wa.sharedMem = &memUsed
		var ec evalCtx
		if err := q.evalStagesBounded(0, redIdx, NullValue(), &ec, cfg, nil, nil, wa); err != nil {
			return err
		}
		return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
	}
	var ec evalCtx
	var out []byte
	var emitted int64
	if err := q.evalStagesBounded(0, len(q.stages), NullValue(), &ec, cfg, &out, &emitted, nil); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsEmitted += emitted
	}
	if len(out) > 0 {
		_, err := w.Write(out)
		return err
	}
	return nil
}

func (q *Query) execEmptyAgg(w io.Writer, cfg *execConfig) error {
	redIdx := q.firstReducerIdx()
	if redIdx < 0 {
		return nil
	}
	wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
	return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
}

func (q *Query) firstReducerIdx() int {
	for i := range q.stages {
		k := q.stages[i].kind
		if k == stageAgg || k == stageGroupBy || k == stageSortBy || k == stageReverse || k == stageLimit {
			return i
		}
	}
	return -1
}

// --- JSON / JSONL Execution ---

func (q *Query) execJSONBytes(data []byte, w io.Writer, cfg *execConfig) error {
	pos := skipWS(data, 0)
	if pos >= len(data) {
		if q.hasAgg {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}

	// Single top-level JSON array `[ ... ]` with leading `.[]`: use immutable pre-compiled elemSubQuery!
	if data[pos] == '[' && q.elemSubQuery != nil {
		end, ok := skipComposite(data, pos)
		if ok && skipWS(data, end) == len(data) {
			elemSlices, err := sliceTopLevelArrayElements(data[pos:end], cfg.strict)
			if err != nil {
				return err
			}
			return q.elemSubQuery.execRecordSlices(elemSlices, w, cfg)
		}
	}

	// Check upfront (before writing any output!) whether data is NDJSON/JSONL vs multi-line pretty JSON!
	nl := bytes.IndexByte(data[pos:], '\n')
	singleLineJSONL := false
	if nl < 0 {
		singleLineJSONL = true
	} else {
		firstLine := bytes.TrimRight(data[pos:pos+nl], "\r")
		if endV, ok := skipValueFast(firstLine, 0); ok && endV > 0 {
			singleLineJSONL = true
		} else if endMulti, okMulti := skipValueFast(data, pos); !okMulti || endMulti <= pos+nl {
			// Line 1 is malformed (not a valid multi-line JSON value): run line-by-line so non-strict mode skips bad lines!
			singleLineJSONL = true
		}
	}

	if singleLineJSONL {
		shards := cutNewlineShards(data, defaultChunkSize)
		return q.execJSONShards(shards, w, cfg)
	}

	recSlices, err := sliceMultiLineJSONValues(data, cfg.strict)
	if err != nil {
		return err
	}
	return q.execRecordSlices(recSlices, w, cfg)
}

func skipHorizontalWS(b []byte, pos int) int {
	for pos < len(b) && (b[pos] == ' ' || b[pos] == '\t') {
		pos++
	}
	return pos
}

func cutNewlineShards(data []byte, targetChunk int) [][]byte {
	if len(data) <= targetChunk {
		return [][]byte{data}
	}
	var shards [][]byte
	off := 0
	for off < len(data) {
		if len(data)-off <= targetChunk {
			shards = append(shards, data[off:])
			break
		}
		nl := bytes.IndexByte(data[off+targetChunk:], '\n')
		if nl < 0 {
			shards = append(shards, data[off:])
			break
		}
		end := off + targetChunk + nl + 1
		shards = append(shards, data[off:end])
		off = end
	}
	return shards
}

func sliceTopLevelArrayElements(arr []byte, strict bool) ([][]byte, error) {
	pos := skipWS(arr, 0)
	if pos >= len(arr) || arr[pos] != '[' {
		if strict {
			return nil, fmt.Errorf("%w: expected '['", ErrSyntax)
		}
		return nil, nil
	}
	pos = skipWS(arr, pos+1)
	if pos < len(arr) && arr[pos] == ']' {
		return nil, nil
	}
	var elems [][]byte
	for pos < len(arr) {
		start := pos
		endV, ok := skipValueFast(arr, pos)
		if !ok {
			if strict {
				return nil, fmt.Errorf("%w: malformed element in top-level JSON array", ErrSyntax)
			}
			return elems, nil
		}
		elems = append(elems, arr[start:endV])
		pos = skipWS(arr, endV)
		if pos >= len(arr) {
			if strict {
				return nil, fmt.Errorf("%w: unclosed top-level JSON array", ErrSyntax)
			}
			break
		}
		if arr[pos] == ']' {
			return elems, nil
		}
		if arr[pos] != ',' {
			if strict {
				return nil, fmt.Errorf("%w: expected ',' in JSON array", ErrSyntax)
			}
			break
		}
		pos = skipWS(arr, pos+1)
	}
	return elems, nil
}

func sliceMultiLineJSONValues(data []byte, strict bool) ([][]byte, error) {
	var recs [][]byte
	pos := skipWS(data, 0)
	for pos < len(data) {
		start := pos
		end, ok := skipValueFast(data, pos)
		if !ok {
			if strict {
				return nil, fmt.Errorf("%w: invalid JSON value at byte %d", ErrSyntax, pos)
			}
			// O(N) guard: if an unclosed '{', '[', or '"' scanned all the way to EOF, do NOT rescan from next line!
			if end >= len(data) && (data[pos] == '{' || data[pos] == '[' || data[pos] == '"') {
				break
			}
			advance := max(pos+1, end)
			nl := bytes.IndexByte(data[advance:], '\n')
			if nl < 0 {
				break
			}
			pos = skipWS(data, advance+nl+1)
			continue
		}
		recs = append(recs, data[start:end])
		pos = skipWS(data, end)
	}
	return recs, nil
}

// execMultiLineJSONStream streams multi-line pretty-printed JSON objects or top-level `[...]` elements
// from r in bounded chunks without reading the whole stream into memory!
func (q *Query) execMultiLineJSONStream(first []byte, initBytes int64, r io.Reader, w io.Writer, cfg *execConfig) error {
	carry := make([]byte, len(first))
	copy(carry, first)
	totalBytes := initBytes
	eof := false

	pos0 := skipWS(carry, 0)
	topLevelIterMode := q.elemSubQuery != nil
	inTopArray := false
	targetQ := q
	if topLevelIterMode && pos0 < len(carry) && carry[pos0] == '[' {
		targetQ = q.elemSubQuery
		inTopArray = true
		carry = carry[pos0+1:]
	}

	redIdx := targetQ.firstReducerIdx()
	var wa *workerAgg
	var memUsed atomic.Int64
	if redIdx >= 0 {
		wa = newWorkerAgg(&targetQ.stages[redIdx], 0, cfg.maxMemory)
		wa.sharedMem = &memUsed
	}

	bufPtr := outBufPool.Get().(*[]byte)
	out := (*bufPtr)[:0]
	defer func() {
		*bufPtr = out[:0]
		outBufPool.Put(bufPtr)
	}()

	var ec evalCtx
	var totalRead, totalEmitted int64
	stopStage := len(targetQ.stages)
	if redIdx >= 0 {
		stopStage = redIdx
	}
	scratchCap64 := int64(defaultChunkSize)
	if cfg.maxMemory > 0 {
		scratchCap64 = min(scratchCap64, max(int64(4096), cfg.maxMemory/4))
	}
	readScratch := make([]byte, int(scratchCap64))

	for {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if wa != nil && targetQ.stages[redIdx].kind == stageLimit && len(wa.collected) >= targetQ.stages[redIdx].limitN {
			break
		}

		p := 0
		madeProgress := false
		for {
			p = skipWS(carry, p)
			if p >= len(carry) {
				break
			}
			if topLevelIterMode && !inTopArray && carry[p] == '[' {
				inTopArray = true
				targetQ = q.elemSubQuery
				p++
				madeProgress = true
				continue
			}
			if inTopArray && carry[p] == ',' {
				p = skipWS(carry, p+1)
				if p >= len(carry) {
					break
				}
			}
			if inTopArray && carry[p] == ']' {
				inTopArray = false
				p++
				madeProgress = true
				continue
			}
			// Wait for more bytes when a scalar literal (`true`, `false`, `null`, number) hits the end of carry before EOF!
			if !eof && carry[p] != '{' && carry[p] != '[' && carry[p] != '"' {
				if bytes.IndexAny(carry[p:], " \t\r\n,]}[{") < 0 {
					break
				}
			}
			endV, ok := skipValueFast(carry, p)
			if !ok {
				if !eof && endV >= len(carry) {
					break
				}
				if cfg.strict {
					return fmt.Errorf("%w: malformed JSON in stream", ErrSyntax)
				}
				if eof && endV >= len(carry) {
					p = len(carry)
					break
				}
				nl := bytes.IndexByte(carry[p:], '\n')
				if nl < 0 {
					if eof {
						p = len(carry)
					}
					break
				}
				p += nl + 1
				madeProgress = true
				continue
			}
			if !eof && endV == len(carry) && carry[p] != '{' && carry[p] != '[' && carry[p] != '"' {
				break
			}
			rec := carry[p:endV]
			if cfg.maxMemory > 0 && int64(len(rec)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			totalRead++
			execQ := q
			if inTopArray {
				execQ = q.elemSubQuery
			}
			if err := execQ.processOneJSONRecord(rec, stopStage, &ec, cfg, &out, &totalEmitted, wa); err != nil {
				if cfg.strict || err == ErrLimitExceeded {
					return err
				}
			}
			p = endV
			madeProgress = true
			if wa != nil && targetQ.stages[redIdx].kind == stageLimit && len(wa.collected) >= targetQ.stages[redIdx].limitN {
				break
			}
			if len(out) >= 256<<10 {
				if _, werr := w.Write(out); werr != nil {
					return werr
				}
				out = out[:0]
			}
		}

		if p > 0 {
			carry = append(carry[:0], carry[p:]...)
		}
		if eof && (!madeProgress || len(carry) == 0) {
			if cfg.strict && (inTopArray || len(skipWSBytes(carry)) > 0) {
				return fmt.Errorf("%w: unclosed or trailing bytes at EOF", ErrSyntax)
			}
			break
		}
		if eof {
			continue
		}

		nr, hitEOF, rerr := readUntilFullOrEOF(r, readScratch)
		if rerr != nil {
			return rerr
		}
		totalBytes += int64(nr)
		if nr > 0 {
			// Only enforce maxMemory on carry when carry is holding an unsplit multi-chunk record (>0 bytes before read):
			if cfg.maxMemory > 0 && len(carry) > 0 && int64(len(carry)+nr) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			carry = append(carry, readScratch[:nr]...)
		}
		if hitEOF {
			eof = true
		}
	}

	if cfg.stats != nil {
		cfg.stats.BytesRead = totalBytes
		cfg.stats.RecordsRead += totalRead
	}
	if wa != nil {
		return targetQ.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
	}
	if len(out) > 0 {
		if _, err := w.Write(out); err != nil {
			return err
		}
	}
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

func skipWSBytes(b []byte) []byte {
	return b[skipWS(b, 0):]
}

func (q *Query) execRecordSlices(recs [][]byte, w io.Writer, cfg *execConfig) error {
	if len(recs) == 0 {
		if q.hasAgg {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}
	const batchSize = 4096
	numBatches := (len(recs) + batchSize - 1) / batchSize
	workers := min(cfg.workers, numBatches)
	redIdx := q.firstReducerIdx()

	if redIdx >= 0 {
		// For stageLimit, sequential prefix scan up to limitN avoids processing unneeded batches!
		if q.stages[redIdx].kind == stageLimit {
			wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
			var memUsed atomic.Int64
			wa.sharedMem = &memUsed
			var ec evalCtx
			var totalRead int64
			for _, raw := range recs {
				if err := cfg.ctx.Err(); err != nil {
					return err
				}
				if len(wa.collected) >= q.stages[redIdx].limitN {
					break
				}
				if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
					return ErrLimitExceeded
				}
				totalRead++
				if err := q.processOneJSONRecord(raw, redIdx, &ec, cfg, nil, nil, wa); err != nil {
					if cfg.strict || err == ErrLimitExceeded {
						return err
					}
				}
			}
			if cfg.stats != nil {
				cfg.stats.RecordsRead += totalRead
			}
			return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
		}

		aggs := make([]*workerAgg, numBatches)
		var memUsed atomic.Int64
		for b := range numBatches {
			aggs[b] = newWorkerAgg(&q.stages[redIdx], b, cfg.maxMemory)
			aggs[b].sharedMem = &memUsed
		}
		var nextBatch atomic.Int64
		var firstErr atomic.Pointer[errBox]
		var totalRead atomic.Int64
		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_ = runFaultSafe(cfg.faultSafe, func() error {
					var ec evalCtx
					for {
						if firstErr.Load() != nil {
							return nil
						}
						if err := cfg.ctx.Err(); err != nil {
							firstErr.CompareAndSwap(nil, &errBox{err: err})
							return nil
						}
						bIdx := int(nextBatch.Add(1) - 1)
						if bIdx >= numBatches {
							return nil
						}
						wa := aggs[bIdx]
						start := bIdx * batchSize
						end := min(len(recs), start+batchSize)
						var readCnt int64
						for _, raw := range recs[start:end] {
							if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
								firstErr.CompareAndSwap(nil, &errBox{err: ErrLimitExceeded})
								return nil
							}
							readCnt++
							if err := q.processOneJSONRecord(raw, redIdx, &ec, cfg, nil, nil, wa); err != nil {
								if cfg.strict || err == ErrLimitExceeded {
									firstErr.CompareAndSwap(nil, &errBox{err: err})
									return nil
								}
							}
						}
						totalRead.Add(readCnt)
					}
				})
			}()
		}
		wg.Wait()
		if eb := firstErr.Load(); eb != nil {
			return eb.err
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
		}
		return q.finishReducer(redIdx, aggs, w, cfg)
	}

	var ec evalCtx
	bufPtr := outBufPool.Get().(*[]byte)
	out := (*bufPtr)[:0]
	defer func() {
		*bufPtr = out[:0]
		outBufPool.Put(bufPtr)
	}()

	var totalRead, totalEmitted int64
	for _, raw := range recs {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		totalRead++
		if err := q.processOneJSONRecord(raw, len(q.stages), &ec, cfg, &out, &totalEmitted, nil); err != nil {
			if cfg.strict || err == ErrLimitExceeded {
				return err
			}
		}
		if len(out) >= 256<<10 {
			if _, err := w.Write(out); err != nil {
				return err
			}
			out = out[:0]
		}
	}
	if len(out) > 0 {
		if _, err := w.Write(out); err != nil {
			return err
		}
	}
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += totalRead
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

type chunkResult struct {
	idx     int
	bufPtr  *[]byte
	read    int64
	emitted int64
	err     error
}

func (q *Query) execJSONShards(shards [][]byte, w io.Writer, cfg *execConfig) error {
	redIdx := q.firstReducerIdx()

	// stageLimit fast sequential prefix evaluation (never wastes CPU scanning tail shards or truncates multi-line strings!):
	if redIdx >= 0 && q.stages[redIdx].kind == stageLimit {
		wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
		var memUsed atomic.Int64
		wa.sharedMem = &memUsed
		var ec evalCtx
		var totalRead int64
		for _, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			if len(wa.collected) >= q.stages[redIdx].limitN {
				break
			}
			rd, _, err := q.processJSONLShard(sh, redIdx, &ec, cfg, nil, wa)
			totalRead += rd
			if err != nil {
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
		}
		return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
	}

	if cfg.workers == 1 || len(shards) == 1 {
		if redIdx >= 0 {
			wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
			var memUsed atomic.Int64
			wa.sharedMem = &memUsed
			var ec evalCtx
			var totalRead int64
			for _, sh := range shards {
				if err := cfg.ctx.Err(); err != nil {
					return err
				}
				rd, _, err := q.processJSONLShard(sh, redIdx, &ec, cfg, nil, wa)
				if err != nil {
					return err
				}
				totalRead += rd
			}
			if cfg.stats != nil {
				cfg.stats.RecordsRead += totalRead
			}
			return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
		}

		bufPtr := outBufPool.Get().(*[]byte)
		out := (*bufPtr)[:0]
		defer func() {
			*bufPtr = out[:0]
			outBufPool.Put(bufPtr)
		}()
		var ec evalCtx
		var totalRead, totalEmitted int64
		for _, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			rd, em, err := q.processJSONLShard(sh, len(q.stages), &ec, cfg, &out, nil)
			if err != nil {
				return err
			}
			totalRead += rd
			totalEmitted += em
			if len(out) > 0 {
				if _, err := w.Write(out); err != nil {
					return err
				}
				out = out[:0]
			}
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsEmitted += totalEmitted
		}
		return nil
	}

	workers := min(cfg.workers, len(shards))

	// Parallel lock-free Reducer / GroupBy / SortBy / Reverse path (1 workerAgg per shard for deterministic ordering!):
	if redIdx >= 0 {
		aggs := make([]*workerAgg, len(shards))
		var memUsed atomic.Int64
		for i := range shards {
			aggs[i] = newWorkerAgg(&q.stages[redIdx], i, cfg.maxMemory)
			aggs[i].sharedMem = &memUsed
		}
		var nextShard atomic.Int64
		var firstErr atomic.Pointer[errBox]
		var totalRead atomic.Int64
		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				if ferr := runFaultSafe(cfg.faultSafe, func() error {
					var ec evalCtx
					for {
						if firstErr.Load() != nil {
							return nil
						}
						if err := cfg.ctx.Err(); err != nil {
							firstErr.CompareAndSwap(nil, &errBox{err: err})
							return nil
						}
						sIdx := int(nextShard.Add(1) - 1)
						if sIdx >= len(shards) {
							return nil
						}
						rd, _, err := q.processJSONLShard(shards[sIdx], redIdx, &ec, cfg, nil, aggs[sIdx])
						if err != nil {
							firstErr.CompareAndSwap(nil, &errBox{err: err})
							return nil
						}
						totalRead.Add(rd)
					}
				}); ferr != nil {
					firstErr.CompareAndSwap(nil, &errBox{err: ferr})
				}
			}()
		}
		wg.Wait()
		if eb := firstErr.Load(); eb != nil {
			return eb.err
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
		}
		return q.finishReducer(redIdx, aggs, w, cfg)
	}

	// Parallel ordered streaming path:
	window := workers * 2
	if cfg.maxMemory > 0 {
		maxWin := int(max(int64(1), min(int64(window), cfg.maxMemory/(256<<10))))
		window = maxWin
		workers = min(workers, window)
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextShard atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var ec evalCtx
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				sIdx := int(nextShard.Add(1) - 1)
				if sIdx >= len(shards) {
					<-sem
					return
				}
				bp := outBufPool.Get().(*[]byte)
				buf := (*bp)[:0]
				var rd, em int64
				err := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rd, em, e = q.processJSONLShard(shards[sIdx], len(q.stages), &ec, cfg, &buf, nil)
					return e
				})
				*bp = buf
				select {
				case resCh <- chunkResult{idx: sIdx, bufPtr: bp, read: rd, emitted: em, err: err}:
				case <-ctx.Done():
					*bp = buf[:0]
					outBufPool.Put(bp)
					<-sem
					return
				}
			}
		}()
	}

	go func() {
		wg.Wait()
		close(resCh)
	}()

	pending := make(map[int]chunkResult, window)
	expect := 0
	var totalRead, totalEmitted int64
	var retErr error

	for r := range resCh {
		if r.err != nil && retErr == nil {
			retErr = r.err
			cancel()
		}
		pending[r.idx] = r
		for {
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			out := *cur.bufPtr
			if retErr == nil {
				totalRead += cur.read
				totalEmitted += cur.emitted
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						retErr = werr
						cancel()
					}
				}
			}
			*cur.bufPtr = out[:0]
			outBufPool.Put(cur.bufPtr)
			<-sem
		}
	}
	for _, rem := range pending {
		*rem.bufPtr = (*rem.bufPtr)[:0]
		outBufPool.Put(rem.bufPtr)
	}
	if retErr == nil {
		retErr = cfg.ctx.Err()
	}
	if retErr != nil {
		return retErr
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += totalRead
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

func (q *Query) processJSONLShard(shard []byte, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, wa *workerAgg) (readCnt, emitCnt int64, err error) {
	isLimit := wa != nil && wa.st.kind == stageLimit
	off := 0
	n := len(shard)
	for off < n {
		if isLimit && len(wa.collected) >= wa.st.limitN {
			return readCnt, emitCnt, nil
		}
		nl := bytes.IndexByte(shard[off:], '\n')
		var line []byte
		if nl < 0 {
			line = shard[off:]
			off = n
		} else {
			line = shard[off : off+nl]
			off += nl + 1
		}
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		pos := skipHorizontalWS(line, 0)
		if pos >= len(line) {
			continue
		}
		if cfg.maxMemory > 0 && int64(len(line)) > cfg.maxMemory {
			return readCnt, emitCnt, ErrLimitExceeded
		}

		// Process one or more concatenated JSON values on the same line (e.g. `{"a":1}{"a":2}`)!
		for pos < len(line) {
			if isLimit && len(wa.collected) >= wa.st.limitN {
				return readCnt, emitCnt, nil
			}
			endRec, errRec := q.processLineJSONValueAt(line[pos:], stopStage, ec, cfg, out, &emitCnt, wa)
			if errRec != nil {
				if errRec == ErrLimitExceeded || cfg.strict {
					return readCnt, emitCnt, errRec
				}
				break // Non-strict mode skips malformed remainder of line
			}
			readCnt++
			pos += endRec
			pos = skipHorizontalWS(line, pos)
		}
	}
	return readCnt, emitCnt, nil
}

// extractRootSlots scans all top-level key/value pairs of a JSON object starting at rec[0] == '{',
// validating top-level syntax through closing '}', applying jq's last-duplicate-key-wins semantics,
// skipping non-matching subtrees via 64-byte SIMD skipComposite, and returning the byte offset after '}'.
func (q *Query) extractRootSlots(rec []byte, ec *evalCtx) (endPos int, aborted, ok bool) {
	for i := range len(q.rootKeys) {
		ec.rootSlots[i] = MissingValue()
	}
	if len(rec) == 0 || rec[0] != '{' {
		return 0, false, false
	}
	pos := skipWS(rec, 1)
	if pos < len(rec) && rec[pos] == '}' {
		ec.hasRootSlots = true
		if q.hasLeadSel {
			if !evalNode(q.stages[0].expr, Value{kind: KindObject, raw: rec[:pos+1]}, ec).Truthy() {
				return pos + 1, true, true
			}
		}
		return pos + 1, false, true
	}

	for pos < len(rec) {
		kInner, kEsc, nxt, okK := scanString(rec, pos)
		if !okK {
			return pos, false, false
		}
		pos = skipWS(rec, nxt)
		if pos >= len(rec) || rec[pos] != ':' {
			return pos, false, false
		}
		pos = skipWS(rec, pos+1)

		slot := q.lookupRootSlot(kInner, kEsc)
		var endV int
		var okV bool
		if slot >= 0 {
			var v Value
			v, endV, okV = parseAt(rec, pos)
			if !okV {
				return pos, false, false
			}
			ec.rootSlots[slot] = v // duplicate key overwrites (last wins, matching jq!)
		} else {
			endV, okV = skipValueFast(rec, pos)
			if !okV {
				return pos, false, false
			}
		}

		pos = skipWS(rec, endV)
		if pos >= len(rec) {
			return pos, false, false
		}
		if rec[pos] == '}' {
			endObj := pos + 1
			ec.hasRootSlots = true
			if q.hasLeadSel {
				if !evalNode(q.stages[0].expr, Value{kind: KindObject, raw: rec[:endObj]}, ec).Truthy() {
					return endObj, true, true
				}
			}
			return endObj, false, true
		}
		if rec[pos] != ',' {
			return pos, false, false
		}
		pos = skipWS(rec, pos+1)
	}
	return len(rec), false, false
}

func (q *Query) processLineJSONValueAt(buf []byte, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) (int, error) {
	ec.scratch = ec.scratch[:0]
	ec.csvCols = nil
	ec.csvHeaderIdx = nil
	ec.hasRootSlots = false

	if len(buf) > 0 && buf[0] == '{' && len(q.rootKeys) > 0 && !cfg.strict && !q.csvNeedsRoot {
		endObj, aborted, ok := q.extractRootSlots(buf, ec)
		if !ok {
			return 0, fmt.Errorf("%w: malformed JSON object", ErrSyntax)
		}
		if aborted {
			return endObj, nil
		}
		startStage := 0
		if q.hasLeadSel {
			startStage = 1
		}
		rootVal := Value{kind: KindObject, raw: buf[:endObj]}
		if err := q.evalStagesBounded(startStage, stopStage, rootVal, ec, cfg, out, emitCnt, wa); err != nil {
			return endObj, err
		}
		return endObj, nil
	}

	val, endV, ok := parseAt(buf, 0)
	if !ok {
		return 0, fmt.Errorf("%w: invalid JSON value", ErrSyntax)
	}
	if cfg.strict && val.kind == KindString {
		if _, okS := validateStringSpan(buf, 0); !okS {
			return 0, fmt.Errorf("%w: invalid JSON string escape or control character", ErrSyntax)
		}
	}
	if val.kind == KindObject && len(q.rootKeys) > 0 {
		_, aborted, okSlots := q.extractRootSlots(val.raw, ec)
		if !okSlots {
			return 0, fmt.Errorf("%w: malformed JSON object", ErrSyntax)
		}
		if aborted {
			return endV, nil
		}
		startStage := 0
		if q.hasLeadSel {
			startStage = 1
		}
		return endV, q.evalStagesBounded(startStage, stopStage, val, ec, cfg, out, emitCnt, wa)
	}
	return endV, q.evalStagesBounded(0, stopStage, val, ec, cfg, out, emitCnt, wa)
}

func (q *Query) processOneJSONRecord(rec []byte, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	endV, err := q.processLineJSONValueAt(rec, stopStage, ec, cfg, out, emitCnt, wa)
	if err != nil {
		return err
	}
	if skipWS(rec, endV) != len(rec) {
		return fmt.Errorf("%w: trailing characters after JSON value", ErrSyntax)
	}
	return nil
}

// --- SIMD CSV / TSV Tabular Engine ---

func (q *Query) execTabularBytes(data []byte, delim byte, rfcQuotes bool, w io.Writer, cfg *execConfig) error {
	if len(data) == 0 {
		if q.hasAgg {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}
	var headerMap map[string]int
	var headerNames []string
	body := data

	if cfg.csvHeader {
		firstRow, rest := splitFirstTabularRow(data, delim, rfcQuotes)
		if cfg.maxMemory > 0 && int64(len(firstRow)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if len(firstRow) > 0 {
			var cols []Value
			cols = parseTabularCells(firstRow, delim, rfcQuotes, cols[:0])
			headerMap = make(map[string]int, len(cols))
			headerNames = make([]string, len(cols))
			for i, c := range cols {
				name, _ := c.String()
				headerNames[i] = name
				headerMap[name] = i
			}
			body = rest
		}
	}

	if len(body) == 0 {
		if q.hasAgg {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}

	shards := cutTabularShardsSIMD(body, delim, rfcQuotes, defaultChunkSize)
	redIdx := q.firstReducerIdx()

	if redIdx >= 0 && q.stages[redIdx].kind == stageLimit {
		wa := newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
		var memUsed atomic.Int64
		wa.sharedMem = &memUsed
		var ec evalCtx
		var colBuf []Value
		var totalRead int64
		for _, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			if len(wa.collected) >= q.stages[redIdx].limitN {
				break
			}
			rd, _, err := q.processTabularShard(sh, delim, rfcQuotes, headerMap, headerNames, redIdx, &ec, &colBuf, cfg, nil, wa)
			totalRead += rd
			if err != nil {
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
		}
		return q.finishReducer(redIdx, []*workerAgg{wa}, w, cfg)
	}

	workers := min(cfg.workers, len(shards))

	if redIdx >= 0 {
		aggs := make([]*workerAgg, len(shards))
		var memUsed atomic.Int64
		for i := range shards {
			aggs[i] = newWorkerAgg(&q.stages[redIdx], i, cfg.maxMemory)
			aggs[i].sharedMem = &memUsed
		}
		var nextShard atomic.Int64
		var firstErr atomic.Pointer[errBox]
		var totalRead atomic.Int64
		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var ec evalCtx
				var colBuf []Value
				for {
					if firstErr.Load() != nil {
						return
					}
					if err := cfg.ctx.Err(); err != nil {
						firstErr.CompareAndSwap(nil, &errBox{err: err})
						return
					}
					sIdx := int(nextShard.Add(1) - 1)
					if sIdx >= len(shards) {
						return
					}
					rd, _, err := q.processTabularShard(shards[sIdx], delim, rfcQuotes, headerMap, headerNames, redIdx, &ec, &colBuf, cfg, nil, aggs[sIdx])
					if err != nil {
						firstErr.CompareAndSwap(nil, &errBox{err: err})
						return
					}
					totalRead.Add(rd)
				}
			}()
		}
		wg.Wait()
		if eb := firstErr.Load(); eb != nil {
			return eb.err
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
		}
		return q.finishReducer(redIdx, aggs, w, cfg)
	}

	if workers == 1 {
		bufPtr := outBufPool.Get().(*[]byte)
		out := (*bufPtr)[:0]
		defer func() {
			*bufPtr = out[:0]
			outBufPool.Put(bufPtr)
		}()
		var ec evalCtx
		var colBuf []Value
		var totalRead, totalEmitted int64
		for _, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			rd, em, err := q.processTabularShard(sh, delim, rfcQuotes, headerMap, headerNames, len(q.stages), &ec, &colBuf, cfg, &out, nil)
			if err != nil {
				return err
			}
			totalRead += rd
			totalEmitted += em
			if len(out) > 0 {
				if _, err := w.Write(out); err != nil {
					return err
				}
				out = out[:0]
			}
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsEmitted += totalEmitted
		}
		return nil
	}

	window := workers * 2
	if cfg.maxMemory > 0 {
		maxWin := int(max(int64(1), min(int64(window), cfg.maxMemory/(256<<10))))
		window = maxWin
		workers = min(workers, window)
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextShard atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var ec evalCtx
			var colBuf []Value
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				sIdx := int(nextShard.Add(1) - 1)
				if sIdx >= len(shards) {
					<-sem
					return
				}
				bp := outBufPool.Get().(*[]byte)
				buf := (*bp)[:0]
				var rd, em int64
				err := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rd, em, e = q.processTabularShard(shards[sIdx], delim, rfcQuotes, headerMap, headerNames, len(q.stages), &ec, &colBuf, cfg, &buf, nil)
					return e
				})
				*bp = buf
				select {
				case resCh <- chunkResult{idx: sIdx, bufPtr: bp, read: rd, emitted: em, err: err}:
				case <-ctx.Done():
					*bp = buf[:0]
					outBufPool.Put(bp)
					<-sem
					return
				}
			}
		}()
	}
	go func() {
		wg.Wait()
		close(resCh)
	}()

	pending := make(map[int]chunkResult, window)
	expect := 0
	var totalRead, totalEmitted int64
	var retErr error
	for r := range resCh {
		if r.err != nil && retErr == nil {
			retErr = r.err
			cancel()
		}
		pending[r.idx] = r
		for {
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			out := *cur.bufPtr
			if retErr == nil {
				totalRead += cur.read
				totalEmitted += cur.emitted
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						retErr = werr
						cancel()
					}
				}
			}
			*cur.bufPtr = out[:0]
			outBufPool.Put(cur.bufPtr)
			<-sem
		}
	}
	for _, rem := range pending {
		*rem.bufPtr = (*rem.bufPtr)[:0]
		outBufPool.Put(rem.bufPtr)
	}
	if retErr == nil {
		retErr = cfg.ctx.Err()
	}
	if retErr != nil {
		return retErr
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += totalRead
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

func splitFirstTabularRow(data []byte, delim byte, rfcQuotes bool) (row, rest []byte) {
	if !rfcQuotes {
		nl := bytes.IndexByte(data, '\n')
		if nl < 0 {
			return bytes.TrimRight(data, "\r"), nil
		}
		return bytes.TrimRight(data[:nl], "\r"), data[nl+1:]
	}
	var st simd.ScanState
	i := 0
	n := len(data)
	for i+64 <= n {
		blk := data[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVBlockBytes(blk, m, delim, &st)
		if nls != 0 {
			pos := i + bits.TrailingZeros64(nls)
			return bytes.TrimRight(data[:pos], "\r"), data[pos+1:]
		}
		i += 64
	}
	if i < n {
		tail := data[i:]
		m := simd.ClassifyTail(tail, delim)
		_, _, nls := simd.ResolveCSVBlockBytes(tail, m, delim, &st)
		if nls != 0 {
			pos := i + bits.TrailingZeros64(nls)
			return bytes.TrimRight(data[:pos], "\r"), data[pos+1:]
		}
	}
	return bytes.TrimRight(data, "\r"), nil
}

func cutTabularShardsSIMD(data []byte, delim byte, rfcQuotes bool, targetChunk int) [][]byte {
	if len(data) <= targetChunk {
		return [][]byte{data}
	}
	if !rfcQuotes {
		return cutNewlineShards(data, targetChunk)
	}
	var shards [][]byte
	var st simd.ScanState
	start := 0
	i := 0
	n := len(data)
	for i+64 <= n {
		blk := data[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVBlockBytes(blk, m, delim, &st)
		if nls != 0 && (i+64-start) >= targetChunk {
			pos := i + bits.TrailingZeros64(nls)
			shards = append(shards, data[start:pos+1])
			start = pos + 1
			st = simd.ScanState{} // fresh record boundary starts at cell 0 outside quotes
			i = pos + 1
			continue
		}
		i += 64
	}
	if start < n {
		shards = append(shards, data[start:])
	}
	return shards
}

func parseTabularCells(row []byte, delim byte, rfcQuotes bool, dst []Value) []Value {
	dst = dst[:0]
	if !rfcQuotes || bytes.IndexByte(row, '"') < 0 {
		start := 0
		for i := 0; i < len(row); i++ {
			if row[i] == delim {
				dst = append(dst, Value{kind: KindString, raw: row[start:i], isCSV: true})
				start = i + 1
			}
		}
		dst = append(dst, Value{kind: KindString, raw: row[start:], isCSV: true})
		return dst
	}

	var st simd.ScanState
	n := len(row)
	cellStart := 0
	i := 0
	for i+64 <= n {
		blk := row[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, delims, _ := simd.ResolveCSVBlockBytes(blk, m, delim, &st)
		for delims != 0 {
			bit := bits.TrailingZeros64(delims)
			dPos := i + bit
			dst = append(dst, makeCSVCellValue(row[cellStart:dPos]))
			cellStart = dPos + 1
			delims &^= uint64(1) << uint(bit)
		}
		i += 64
	}
	if i < n {
		tail := row[i:]
		m := simd.ClassifyTail(tail, delim)
		_, delims, _ := simd.ResolveCSVBlockBytes(tail, m, delim, &st)
		for delims != 0 {
			bit := bits.TrailingZeros64(delims)
			dPos := i + bit
			dst = append(dst, makeCSVCellValue(row[cellStart:dPos]))
			cellStart = dPos + 1
			delims &^= uint64(1) << uint(bit)
		}
	}
	dst = append(dst, makeCSVCellValue(row[cellStart:]))
	return dst
}

func makeCSVCellValue(raw []byte) Value {
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' {
		inner := raw[1 : len(raw)-1]
		hasEsc := bytes.IndexByte(inner, '"') >= 0
		return Value{kind: KindString, raw: inner, hasEsc: hasEsc, isCSV: true}
	}
	return Value{kind: KindString, raw: raw, isCSV: true}
}

func (q *Query) processTabularShard(shard []byte, delim byte, rfcQuotes bool, headerMap map[string]int, headerNames []string, stopStage int, ec *evalCtx, colBuf *[]Value, cfg *execConfig, out *[]byte, wa *workerAgg) (readCnt, emitCnt int64, err error) {
	isLimit := wa != nil && wa.st.kind == stageLimit
	if !rfcQuotes || bytes.IndexByte(shard, '"') < 0 {
		cols := (*colBuf)[:0]
		off := 0
		for off < len(shard) {
			if isLimit && len(wa.collected) >= wa.st.limitN {
				*colBuf = cols
				return readCnt, emitCnt, nil
			}
			nl := bytes.IndexByte(shard[off:], '\n')
			var row []byte
			if nl < 0 {
				row = shard[off:]
				off = len(shard)
			} else {
				row = shard[off : off+nl]
				off += nl + 1
			}
			if len(row) > 0 && row[len(row)-1] == '\r' {
				row = row[:len(row)-1]
			}
			if len(row) == 0 {
				continue
			}
			if cfg.maxMemory > 0 && int64(len(row)) > cfg.maxMemory {
				*colBuf = cols
				return readCnt, emitCnt, ErrLimitExceeded
			}
			readCnt++
			cols = cols[:0]
			start := 0
			for i := 0; i < len(row); i++ {
				if row[i] == delim {
					cols = append(cols, Value{kind: KindString, raw: row[start:i], isCSV: true})
					start = i + 1
				}
			}
			cols = append(cols, Value{kind: KindString, raw: row[start:], isCSV: true})
			if err := q.evalOneTabularRow(cols, headerMap, headerNames, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
				*colBuf = cols
				return readCnt, emitCnt, err
			}
		}
		*colBuf = cols
		return readCnt, emitCnt, nil
	}

	var st simd.ScanState
	rowStart := 0
	i := 0
	n := len(shard)
	emitRow := func(row []byte) error {
		if len(row) > 0 && row[len(row)-1] == '\r' {
			row = row[:len(row)-1]
		}
		if len(row) == 0 {
			return nil
		}
		if cfg.maxMemory > 0 && int64(len(row)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		readCnt++
		*colBuf = parseTabularCells(row, delim, true, (*colBuf)[:0])
		return q.evalOneTabularRow(*colBuf, headerMap, headerNames, stopStage, ec, cfg, out, &emitCnt, wa)
	}

	for i+64 <= n {
		if isLimit && len(wa.collected) >= wa.st.limitN {
			return readCnt, emitCnt, nil
		}
		blk := shard[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVBlockBytes(blk, m, delim, &st)
		for nls != 0 {
			bit := bits.TrailingZeros64(nls)
			nlPos := i + bit
			row := shard[rowStart:nlPos]
			rowStart = nlPos + 1
			nls &^= uint64(1) << uint(bit)
			if err := emitRow(row); err != nil {
				return readCnt, emitCnt, err
			}
			if isLimit && len(wa.collected) >= wa.st.limitN {
				return readCnt, emitCnt, nil
			}
		}
		i += 64
	}
	if i < n {
		tail := shard[i:]
		m := simd.ClassifyTail(tail, delim)
		_, _, nls := simd.ResolveCSVBlockBytes(tail, m, delim, &st)
		for nls != 0 {
			bit := bits.TrailingZeros64(nls)
			nlPos := i + bit
			row := shard[rowStart:nlPos]
			rowStart = nlPos + 1
			nls &^= uint64(1) << uint(bit)
			if err := emitRow(row); err != nil {
				return readCnt, emitCnt, err
			}
			if isLimit && len(wa.collected) >= wa.st.limitN {
				return readCnt, emitCnt, nil
			}
		}
	}
	if rowStart < n && !(isLimit && len(wa.collected) >= wa.st.limitN) {
		if err := emitRow(shard[rowStart:]); err != nil {
			return readCnt, emitCnt, err
		}
	}
	return readCnt, emitCnt, nil
}

func (q *Query) evalOneTabularRow(cols []Value, headerMap map[string]int, headerNames []string, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	ec.scratch = ec.scratch[:0]
	ec.hasRootSlots = false
	ec.csvCols = cols
	ec.csvHeaderIdx = headerMap

	rootVal := Value{kind: KindObject}
	if q.csvNeedsRoot {
		var buf [512]byte
		b := buf[:0]
		if len(headerNames) > 0 {
			b = append(b, '{')
			for i, name := range headerNames {
				if i > 0 {
					b = append(b, ',')
				}
				b = appendQuotedJSONString(b, []byte(name))
				b = append(b, ':')
				if i < len(cols) {
					b = appendCSVAutoTypedJSON(b, cols[i])
				} else {
					b = append(b, "null"...)
				}
			}
			b = append(b, '}')
			rootVal = Value{kind: KindObject, raw: ec.allocScratch(b)}
		} else {
			b = append(b, '[')
			for i, c := range cols {
				if i > 0 {
					b = append(b, ',')
				}
				b = appendCSVAutoTypedJSON(b, c)
			}
			b = append(b, ']')
			rootVal = Value{kind: KindArray, raw: ec.allocScratch(b)}
		}
	}
	return q.evalStagesBounded(0, stopStage, rootVal, ec, cfg, out, emitCnt, wa)
}

func appendCSVAutoTypedJSON(dst []byte, c Value) []byte {
	if !c.hasEsc && len(c.raw) > 0 {
		if end, ok := scanJSONNumberEnd(c.raw, 0); ok && end == len(c.raw) {
			if f, okF := parseFastFloat(c.raw); okF && !math.IsInf(f, 0) && !math.IsNaN(f) {
				return append(dst, c.raw...)
			}
		}
	}
	var tmp [128]byte
	plain, _ := c.StringBytes(tmp[:0])
	return appendQuotedJSONString(dst, plain)
}

// computeCSVNeedsRoot reports whether a CSV/TSV row must be materialized as a JSON object/array
// because an active stage or the final unprojected output reads `.` directly.
func (q *Query) computeCSVNeedsRoot() bool {
	curIsRoot := true
	for i := range q.stages {
		st := &q.stages[i]
		switch st.kind {
		case stageSelect:
			if curIsRoot && exprUsesIdentity(st.expr) {
				return true
			}
		case stageSortBy:
			if curIsRoot {
				return true
			}
		case stageReverse, stageLimit:
			// cur remains unchanged
		case stageIter, stageFormatTSV, stageFormatCSV:
			if curIsRoot {
				return true
			}
			curIsRoot = false
		case stageExpr:
			if curIsRoot && exprUsesIdentity(st.expr) {
				return true
			}
			curIsRoot = false
		case stageAgg, stageGroupBy:
			if curIsRoot {
				if exprUsesIdentity(st.expr) || exprUsesIdentity(st.aggExpr) {
					return true
				}
				for j := range st.aggSpecs {
					if exprUsesIdentity(st.aggSpecs[j].arg) {
						return true
					}
				}
			}
			curIsRoot = false
		}
	}
	return curIsRoot
}

func exprUsesIdentity(n *exprNode) bool {
	if n == nil {
		return false
	}
	if n.kind == exprIdentity {
		return true
	}
	if n.kind == exprCall1 && (n.fnName == "keys" || n.fnName == "has" || (n.arg == nil && (n.fnName == "length" || n.fnName == "type" || n.fnName == "tostring" || n.fnName == "tonumber"))) {
		return true
	}
	if n.kind == exprPipe {
		return exprUsesIdentity(n.left)
	}
	if exprUsesIdentity(n.left) || exprUsesIdentity(n.right) || exprUsesIdentity(n.arg) {
		return true
	}
	for i := range n.obj {
		if exprUsesIdentity(n.obj[i].expr) {
			return true
		}
	}
	for i := range n.arr {
		if exprUsesIdentity(n.arr[i]) {
			return true
		}
	}
	return false
}

// --- Streaming Chunk Reader for NDJSON / CSV / TSV io.Reader ---

func (q *Query) execStreamingChunks(first []byte, initBytes int64, r io.Reader, fmtMode Format, w io.Writer, cfg *execConfig) error {
	delim := byte(',')
	rfcQuotes := false
	if fmtMode == FormatCSV {
		rfcQuotes = true
	} else if fmtMode == FormatTSV {
		delim = '\t'
	}

	var headerMap map[string]int
	var headerNames []string
	carry := make([]byte, len(first))
	copy(carry, first)
	totalBytes := initBytes
	eof := false

	if (fmtMode == FormatCSV || fmtMode == FormatTSV) && cfg.csvHeader {
		for !hasCompleteFirstRow(carry, delim, rfcQuotes) && !eof {
			var tmp [64 << 10]byte
			nr, hitEOF, err := readUntilFullOrEOF(r, tmp[:])
			if err != nil {
				return err
			}
			if nr > 0 {
				totalBytes += int64(nr)
				if cfg.maxMemory > 0 && int64(len(carry)+nr) > cfg.maxMemory {
					return ErrLimitExceeded
				}
				carry = append(carry, tmp[:nr]...)
			}
			if hitEOF {
				eof = true
			}
		}
		row, rest := splitFirstTabularRow(carry, delim, rfcQuotes)
		if cfg.maxMemory > 0 && int64(len(row)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if len(row) > 0 {
			cols := parseTabularCells(row, delim, rfcQuotes, nil)
			headerMap = make(map[string]int, len(cols))
			headerNames = make([]string, len(cols))
			for i, c := range cols {
				name, _ := c.String()
				headerNames[i] = name
				headerMap[name] = i
			}
			carry = append(carry[:0], rest...)
		}
	}

	redIdx := q.firstReducerIdx()
	isLimit := redIdx >= 0 && q.stages[redIdx].kind == stageLimit
	var quoteState simd.ScanState

	batchCap := max(1, cfg.workers)
	if isLimit {
		batchCap = 1
	}
	if cfg.maxMemory > 0 {
		maxB := int(max(int64(1), min(int64(batchCap), cfg.maxMemory/defaultChunkSize)))
		batchCap = maxB
	}

	var allAggs []*workerAgg
	var memUsed atomic.Int64
	var limitAgg *workerAgg
	if isLimit {
		limitAgg = newWorkerAgg(&q.stages[redIdx], 0, cfg.maxMemory)
		limitAgg.sharedMem = &memUsed
	}

	var totalRead atomic.Int64
	var totalEmitted int64
	globalShardSeq := 0

	chunkAlloc64 := int64(defaultChunkSize)
	if cfg.maxMemory > 0 {
		chunkAlloc64 = min(chunkAlloc64, max(int64(4096), cfg.maxMemory/4))
	}
	chunkAlloc := int(chunkAlloc64)

	for !eof || len(carry) > 0 {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if isLimit && len(limitAgg.collected) >= q.stages[redIdx].limitN {
			break
		}

		var chunks [][]byte
		for len(chunks) < batchCap && !eof {
			if cfg.maxMemory > 0 && int64(len(carry)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			buf := make([]byte, len(carry)+chunkAlloc)
			copy(buf, carry)
			nr, hitEOF, err := readUntilFullOrEOF(r, buf[len(carry):])
			if err != nil {
				return err
			}
			totalBytes += int64(nr)
			buf = buf[:len(carry)+nr]
			carry = carry[:0]
			if hitEOF {
				eof = true
			}
			if len(buf) == 0 {
				break
			}
			if eof {
				chunks = append(chunks, buf)
				break
			}
			cut := findSafeRecordCut(buf, delim, rfcQuotes, &quoteState)
			if cut <= 0 {
				if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory {
					return ErrLimitExceeded
				}
				carry = append(carry[:0], buf...)
				continue
			}
			chunks = append(chunks, buf[:cut])
			carry = append(carry[:0], buf[cut:]...)
		}
		if len(chunks) == 0 && len(carry) > 0 && eof {
			chunks = append(chunks, bytes.Clone(carry))
			carry = carry[:0]
		}
		if len(chunks) == 0 {
			break
		}

		if isLimit {
			var ec evalCtx
			var colBuf []Value
			for _, ch := range chunks {
				if len(limitAgg.collected) >= q.stages[redIdx].limitN {
					break
				}
				var rd int64
				var err error
				if fmtMode == FormatCSV || fmtMode == FormatTSV {
					rd, _, err = q.processTabularShard(ch, delim, rfcQuotes, headerMap, headerNames, redIdx, &ec, &colBuf, cfg, nil, limitAgg)
				} else {
					rd, _, err = q.processJSONLShard(ch, redIdx, &ec, cfg, nil, limitAgg)
				}
				totalRead.Add(rd)
				if err != nil {
					return err
				}
			}
			continue
		}

		if redIdx >= 0 {
			batchAggs := make([]*workerAgg, len(chunks))
			for i := range chunks {
				batchAggs[i] = newWorkerAgg(&q.stages[redIdx], globalShardSeq, cfg.maxMemory)
				batchAggs[i].sharedMem = &memUsed
				globalShardSeq++
			}
			var wg sync.WaitGroup
			var firstErr atomic.Pointer[errBox]
			for idx, ch := range chunks {
				wg.Add(1)
				go func(cIdx int, chunk []byte) {
					defer wg.Done()
					var ec evalCtx
					var colBuf []Value
					var rd int64
					var err error
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, _, err = q.processTabularShard(chunk, delim, rfcQuotes, headerMap, headerNames, redIdx, &ec, &colBuf, cfg, nil, batchAggs[cIdx])
					} else {
						rd, _, err = q.processJSONLShard(chunk, redIdx, &ec, cfg, nil, batchAggs[cIdx])
					}
					if err != nil {
						firstErr.CompareAndSwap(nil, &errBox{err: err})
						return
					}
					totalRead.Add(rd)
				}(idx, ch)
			}
			wg.Wait()
			if eb := firstErr.Load(); eb != nil {
				return eb.err
			}
			allAggs = append(allAggs, batchAggs...)
		} else {
			results := make([]chunkResult, len(chunks))
			var wg sync.WaitGroup
			for idx, ch := range chunks {
				wg.Add(1)
				go func(cIdx int, chunk []byte) {
					defer wg.Done()
					var ec evalCtx
					var colBuf []Value
					bp := outBufPool.Get().(*[]byte)
					buf := (*bp)[:0]
					var rd, em int64
					var err error
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, em, err = q.processTabularShard(chunk, delim, rfcQuotes, headerMap, headerNames, len(q.stages), &ec, &colBuf, cfg, &buf, nil)
					} else {
						rd, em, err = q.processJSONLShard(chunk, len(q.stages), &ec, cfg, &buf, nil)
					}
					if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory && err == nil {
						err = ErrLimitExceeded
					}
					*bp = buf
					results[cIdx] = chunkResult{idx: cIdx, bufPtr: bp, read: rd, emitted: em, err: err}
				}(idx, ch)
			}
			wg.Wait()
			var batchErr error
			for _, res := range results {
				out := *res.bufPtr
				if batchErr == nil && res.err != nil {
					batchErr = res.err
				}
				if batchErr == nil {
					totalRead.Add(res.read)
					totalEmitted += res.emitted
					if len(out) > 0 {
						if _, werr := w.Write(out); werr != nil {
							batchErr = werr
						}
					}
				}
				*res.bufPtr = out[:0]
				outBufPool.Put(res.bufPtr)
			}
			if batchErr != nil {
				return batchErr
			}
		}
	}

	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.BytesRead = totalBytes
		cfg.stats.RecordsRead += totalRead.Load()
		cfg.stats.RecordsEmitted += totalEmitted
	}
	if isLimit {
		return q.finishReducer(redIdx, []*workerAgg{limitAgg}, w, cfg)
	}
	if redIdx >= 0 {
		if len(allAggs) == 0 {
			return q.execEmptyAgg(w, cfg)
		}
		return q.finishReducer(redIdx, allAggs, w, cfg)
	}
	return nil
}

func hasCompleteFirstRow(data []byte, delim byte, rfcQuotes bool) bool {
	if !rfcQuotes {
		return bytes.IndexByte(data, '\n') >= 0
	}
	var st simd.ScanState
	i := 0
	n := len(data)
	for i+64 <= n {
		blk := data[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVBlockBytes(blk, m, delim, &st)
		if nls != 0 {
			return true
		}
		i += 64
	}
	if i < n {
		tail := data[i:]
		m := simd.ClassifyTail(tail, delim)
		_, _, nls := simd.ResolveCSVBlockBytes(tail, m, delim, &st)
		if nls != 0 {
			return true
		}
	}
	return false
}

func findSafeRecordCut(buf []byte, delim byte, rfcQuotes bool, st *simd.ScanState) int {
	if !rfcQuotes {
		idx := bytes.LastIndexByte(buf, '\n')
		if idx < 0 {
			return 0
		}
		return idx + 1
	}
	lastCut := 0
	curSt := *st
	i := 0
	n := len(buf)
	for i+64 <= n {
		blk := buf[i : i+64]
		m := simd.ClassifyBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVBlockBytes(blk, m, delim, &curSt)
		if nls != 0 {
			highestBit := 63 - bits.LeadingZeros64(nls)
			lastCut = i + highestBit + 1
		}
		i += 64
	}
	if lastCut > 0 {
		// Immediately after an unquoted record '\n', quote state is clean cell-start outside quotes!
		*st = simd.ScanState{}
	}
	return lastCut
}

// --- Stage Pipeline Evaluation & Vectorized Aggregations ---

func (q *Query) evalStagesBounded(stageIdx, stopStage int, cur Value, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	for stageIdx < stopStage {
		st := &q.stages[stageIdx]
		switch st.kind {
		case stageSelect:
			if !evalNode(st.expr, cur, ec).Truthy() {
				return nil
			}
			stageIdx++

		case stageExpr:
			cur = evalNode(st.expr, cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvHeaderIdx = nil
			stageIdx++

		case stageIter:
			savedSlots := ec.hasRootSlots
			savedCols := ec.csvCols
			savedHdr := ec.csvHeaderIdx
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvHeaderIdx = nil
			var iterErr error
			isLimit := wa != nil && wa.st.kind == stageLimit
			if cur.kind == KindArray {
				ForEachArrayElem(cur.raw, func(elem Value) bool {
					if isLimit && len(wa.collected) >= wa.st.limitN {
						return false
					}
					if err := q.evalStagesBounded(stageIdx+1, stopStage, elem, ec, cfg, out, emitCnt, wa); err != nil {
						iterErr = err
						return false
					}
					return true
				})
			} else if cur.kind == KindObject {
				ForEachObjectMember(cur.raw, func(_ []byte, _ bool, val Value) bool {
					if isLimit && len(wa.collected) >= wa.st.limitN {
						return false
					}
					if err := q.evalStagesBounded(stageIdx+1, stopStage, val, ec, cfg, out, emitCnt, wa); err != nil {
						iterErr = err
						return false
					}
					return true
				})
			}
			ec.hasRootSlots = savedSlots
			ec.csvCols = savedCols
			ec.csvHeaderIdx = savedHdr
			return iterErr

		case stageFormatTSV:
			cur = formatRowTSV(cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			stageIdx++

		case stageFormatCSV:
			cur = formatRowCSV(cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			stageIdx++

		default:
			stageIdx++
		}
	}

	if wa != nil {
		return wa.add(cur, ec)
	}
	if out != nil {
		if cfg.rawOut {
			*out = cur.AppendRaw(*out)
		} else {
			*out = cur.AppendJSON(*out)
		}
		*out = append(*out, '\n')
		if emitCnt != nil {
			*emitCnt++
		}
	}
	return nil
}

func formatRowTSV(cur Value, ec *evalCtx) Value {
	var tmp [256]byte
	buf := tmp[:0]
	first := true
	appendCell := func(v Value) {
		if !first {
			buf = append(buf, '\t')
		}
		first = false
		switch v.kind {
		case KindMissing, KindNull:
		case KindString:
			var sTmp [128]byte
			b, ok := v.StringBytes(sTmp[:0])
			if !ok {
				b = v.raw
			}
			for _, c := range b {
				switch c {
				case '\t':
					buf = append(buf, '\\', 't')
				case '\n':
					buf = append(buf, '\\', 'n')
				case '\r':
					buf = append(buf, '\\', 'r')
				case '\\':
					buf = append(buf, '\\', '\\')
				default:
					buf = append(buf, c)
				}
			}
		default:
			buf = v.AppendJSON(buf)
		}
	}
	if cur.kind == KindArray {
		ForEachArrayElem(cur.raw, func(v Value) bool {
			appendCell(v)
			return true
		})
	} else {
		appendCell(cur)
	}
	return SyntheticStringValue(ec.allocScratch(buf))
}

func formatRowCSV(cur Value, ec *evalCtx) Value {
	var tmp [256]byte
	buf := tmp[:0]
	first := true
	appendCell := func(v Value) {
		if !first {
			buf = append(buf, ',')
		}
		first = false
		switch v.kind {
		case KindMissing, KindNull:
		case KindString:
			var sTmp [128]byte
			b, ok := v.StringBytes(sTmp[:0])
			if !ok {
				b = v.raw
			}
			buf = append(buf, '"')
			for _, c := range b {
				if c == '"' {
					buf = append(buf, '"', '"')
				} else {
					buf = append(buf, c)
				}
			}
			buf = append(buf, '"')
		default:
			buf = v.AppendJSON(buf)
		}
	}
	if cur.kind == KindArray {
		ForEachArrayElem(cur.raw, func(v Value) bool {
			appendCell(v)
			return true
		})
	} else {
		appendCell(cur)
	}
	return SyntheticStringValue(ec.allocScratch(buf))
}

// --- Lock-Free Per-Shard Aggregation & Unbiased Multi-Shard Reservoir Quantile Reducer ---

type aggAcc struct {
	count    int64
	numCount int64
	sum      float64
	minVal   float64
	maxVal   float64
	hasVal   bool
	minRaw   Value
	maxRaw   Value
	hasRaw   bool
	samples  []float64
	rngState uint64
}

func nextSplitMix64(state *uint64, limit uint64) uint64 {
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z = z ^ (z >> 31)
	return z % limit
}

func (a *aggAcc) addSample(v float64, memLimit int64, sharedMem *atomic.Int64) error {
	a.numCount++
	if len(a.samples) < maxExactQuantile {
		oldCap := cap(a.samples)
		a.samples = append(a.samples, v)
		if newCap := cap(a.samples); newCap > oldCap && memLimit > 0 && sharedMem != nil {
			if sharedMem.Add(int64((newCap-oldCap)*8)) > memLimit {
				return ErrLimitExceeded
			}
		}
		return nil
	}
	j := nextSplitMix64(&a.rngState, uint64(a.numCount))
	if j < maxExactQuantile {
		a.samples[j] = v
	}
	return nil
}

func (a *aggAcc) mergeScalarFrom(other *aggAcc, op aggOp) {
	a.count += other.count
	switch op {
	case aggSum, aggAvg:
		a.sum += other.sum
		a.numCount += other.numCount
	case aggMin:
		if other.hasVal {
			if !a.hasVal || other.minVal < a.minVal {
				a.minVal = other.minVal
				a.hasVal = true
			}
		} else if other.hasRaw {
			if !a.hasRaw || compareValues(other.minRaw, a.minRaw) < 0 {
				a.minRaw = cloneValue(other.minRaw)
				a.hasRaw = true
			}
		}
	case aggMax:
		if other.hasVal {
			if !a.hasVal || other.maxVal > a.maxVal {
				a.maxVal = other.maxVal
				a.hasVal = true
			}
		} else if other.hasRaw {
			if !a.hasRaw || compareValues(other.maxRaw, a.maxRaw) > 0 {
				a.maxRaw = cloneValue(other.maxRaw)
				a.hasRaw = true
			}
		}
	}
}

// mergeQuantileMulti performs an unbiased multi-shard weighted Fisher-Yates reservoir merge
// across all shards so arrival order within individual shards never biases multi-core quantiles!
func mergeQuantileMulti(shards []*aggAcc) aggAcc {
	var total int64
	var totalLen int
	for _, s := range shards {
		if s != nil {
			total += s.numCount
			totalLen += len(s.samples)
		}
	}
	var out aggAcc
	out.numCount = total
	if total == 0 {
		return out
	}
	if total <= maxExactQuantile {
		out.samples = make([]float64, 0, totalLen)
		for _, s := range shards {
			if s != nil {
				out.samples = append(out.samples, s.samples...)
			}
		}
		return out
	}

	// Uniformly shuffle each shard's samples via Fisher-Yates and draw proportionally to shard.numCount!
	rng := uint64(0x2545f4914f6cdd1d)
	type weightedShard struct {
		samples []float64
		take    int
		rem     float64
	}
	ws := make([]weightedShard, 0, len(shards))
	takenSum := 0
	for _, s := range shards {
		if s == nil || len(s.samples) == 0 {
			continue
		}
		// Partial Fisher-Yates shuffle on s.samples:
		exact := float64(maxExactQuantile) * float64(s.numCount) / float64(total)
		take := min(len(s.samples), int(math.Floor(exact)))
		ws = append(ws, weightedShard{
			samples: s.samples,
			take:    take,
			rem:     exact - float64(take),
		})
		takenSum += take
	}
	// Distribute remaining slots by largest fractional remainder:
	for takenSum < maxExactQuantile {
		best := -1
		bestRem := -1.0
		for i := range ws {
			if ws[i].take < len(ws[i].samples) && ws[i].rem > bestRem {
				bestRem = ws[i].rem
				best = i
			}
		}
		if best < 0 {
			break
		}
		ws[best].take++
		ws[best].rem = -1
		takenSum++
	}

	out.samples = make([]float64, 0, takenSum)
	for i := range ws {
		smp := ws[i].samples
		k := ws[i].take
		// Partial Fisher-Yates shuffle of first k elements from smp:
		for j := 0; j < k; j++ {
			pick := j + int(nextSplitMix64(&rng, uint64(len(smp)-j)))
			smp[j], smp[pick] = smp[pick], smp[j]
		}
		out.samples = append(out.samples, smp[:k]...)
	}
	return out
}

func (a *aggAcc) result(spec aggFieldSpec, groupKey Value) Value {
	switch spec.op {
	case aggGroupKey:
		return groupKey
	case aggCount:
		return FloatValue(float64(a.count))
	case aggSum:
		return FloatValue(a.sum)
	case aggAvg:
		if a.numCount == 0 {
			return NullValue()
		}
		return FloatValue(a.sum / float64(a.numCount))
	case aggMin:
		if a.hasVal {
			return FloatValue(a.minVal)
		}
		if a.hasRaw {
			return a.minRaw
		}
		return NullValue()
	case aggMax:
		if a.hasVal {
			return FloatValue(a.maxVal)
		}
		if a.hasRaw {
			return a.maxRaw
		}
		return NullValue()
	case aggQuantile:
		if len(a.samples) == 0 {
			return NullValue()
		}
		slices.Sort(a.samples)
		if len(a.samples) == 1 {
			return FloatValue(a.samples[0])
		}
		pos := spec.quantile * float64(len(a.samples)-1)
		lo := int(math.Floor(pos))
		hi := int(math.Ceil(pos))
		if lo == hi || hi >= len(a.samples) {
			return FloatValue(a.samples[lo])
		}
		frac := pos - float64(lo)
		return FloatValue(a.samples[lo]*(1-frac) + a.samples[hi]*frac)
	default:
		return NullValue()
	}
}

type groupBucket struct {
	keyVal Value
	accs   []aggAcc
}

type sortedItem struct {
	val      Value
	key      Value
	shardIdx int
	seqIdx   int
}

type workerAgg struct {
	st        *stage
	shardIdx  int
	seqNext   int
	maxMemory int64
	sharedMem *atomic.Int64
	single    []aggAcc
	groups    map[string]*groupBucket
	collected []sortedItem
}

func newWorkerAgg(st *stage, shardIdx int, maxMem int64) *workerAgg {
	wa := &workerAgg{
		st:        st,
		shardIdx:  shardIdx,
		maxMemory: maxMem,
	}
	switch st.kind {
	case stageAgg:
		wa.single = make([]aggAcc, len(st.aggSpecs))
		for i := range wa.single {
			wa.single[i].rngState = uint64(shardIdx*131+i+1) * 0x517cc1b727220a95
		}
	case stageGroupBy:
		wa.groups = make(map[string]*groupBucket, 64)
	}
	return wa
}

func cloneValue(v Value) Value {
	if len(v.raw) > 0 {
		v.raw = bytes.Clone(v.raw)
	}
	return v
}

func normalizeCSVValueForClone(v Value) Value {
	if v.kind == KindString && v.isCSV {
		if !v.hasEsc && len(v.raw) > 0 {
			if end, ok := scanJSONNumberEnd(v.raw, 0); ok && end == len(v.raw) {
				if f, okF := parseFastFloat(v.raw); okF && !math.IsInf(f, 0) && !math.IsNaN(f) {
					// Preserve exact decimal text in raw (`hasNum: false`) so >2^53 integers and `1.50` never lose precision!
					return Value{kind: KindNumber, raw: bytes.Clone(v.raw)}
				}
			}
		}
		var sTmp [128]byte
		plain, _ := v.StringBytes(sTmp[:0])
		return SyntheticStringValue(bytes.Clone(plain))
	}
	return cloneValue(v)
}

func (wa *workerAgg) chargeMem(delta int64) error {
	if wa.maxMemory <= 0 || wa.sharedMem == nil {
		return nil
	}
	if wa.sharedMem.Add(delta) > wa.maxMemory {
		return ErrLimitExceeded
	}
	return nil
}

func canonicalGroupKeyBytes(kv Value, scratch []byte) []byte {
	if kv.IsNull() {
		return append(scratch, 'N')
	}
	if kv.kind == KindNumber {
		if !kv.hasNum && bytes.IndexAny(kv.raw, ".eE") < 0 {
			if iv, okI := parseFastInt(kv.raw); okI {
				scratch = append(scratch, '#')
				return strconv.AppendInt(scratch, iv, 10)
			}
		}
		if f, okF := kv.Float64(); okF {
			if f == 0 {
				f = 0
			}
			if iv := int64(f); float64(iv) == f && f >= -9007199254740992 && f <= 9007199254740992 {
				scratch = append(scratch, '#')
				return strconv.AppendInt(scratch, iv, 10)
			}
			scratch = append(scratch, '#')
			return strconv.AppendFloat(scratch, f, 'g', -1, 64)
		}
		scratch = append(scratch, 'N')
		return append(scratch, kv.raw...)
	}
	if kv.kind == KindString {
		var sBuf [128]byte
		b, ok := kv.StringBytes(sBuf[:0])
		if !ok {
			b = kv.raw
		}
		scratch = append(scratch, 'S')
		return append(scratch, b...)
	}
	scratch = append(scratch, byte('0'+kv.kind))
	return kv.AppendJSON(scratch)
}

func (wa *workerAgg) add(cur Value, ec *evalCtx) error {
	switch wa.st.kind {
	case stageAgg:
		return wa.updateAccs(wa.single, cur, ec)

	case stageGroupBy:
		kv := evalNode(wa.st.expr, cur, ec)
		var keyScratch [128]byte
		keyBytes := canonicalGroupKeyBytes(kv, keyScratch[:0])
		bkt, exists := wa.groups[string(keyBytes)]
		if !exists {
			clonedKV := normalizeCSVValueForClone(kv)
			if err := wa.chargeMem(int64(128 + len(keyBytes) + len(wa.st.aggSpecs)*64)); err != nil {
				return err
			}
			bkt = &groupBucket{
				keyVal: clonedKV,
				accs:   make([]aggAcc, len(wa.st.aggSpecs)),
			}
			for i := range bkt.accs {
				bkt.accs[i].rngState = uint64(wa.shardIdx*977+len(wa.groups)+i+1) * 0x517cc1b727220a95
			}
			wa.groups[string(keyBytes)] = bkt
		}
		return wa.updateAccs(bkt.accs, cur, ec)

	case stageSortBy:
		kv := evalNode(wa.st.expr, cur, ec)
		if err := wa.chargeMem(int64(64 + len(cur.raw) + len(kv.raw))); err != nil {
			return err
		}
		seq := wa.seqNext
		wa.seqNext++
		wa.collected = append(wa.collected, sortedItem{
			val:      normalizeCSVValueForClone(cur),
			key:      normalizeCSVValueForClone(kv),
			shardIdx: wa.shardIdx,
			seqIdx:   seq,
		})

	case stageReverse:
		if err := wa.chargeMem(int64(48 + len(cur.raw))); err != nil {
			return err
		}
		seq := wa.seqNext
		wa.seqNext++
		wa.collected = append(wa.collected, sortedItem{
			val:      normalizeCSVValueForClone(cur),
			shardIdx: wa.shardIdx,
			seqIdx:   seq,
		})

	case stageLimit:
		if len(wa.collected) >= wa.st.limitN {
			return nil
		}
		if err := wa.chargeMem(int64(48 + len(cur.raw))); err != nil {
			return err
		}
		seq := wa.seqNext
		wa.seqNext++
		wa.collected = append(wa.collected, sortedItem{
			val:      normalizeCSVValueForClone(cur),
			shardIdx: wa.shardIdx,
			seqIdx:   seq,
		})
	}
	return nil
}

func (wa *workerAgg) updateAccs(accs []aggAcc, cur Value, ec *evalCtx) error {
	for i, spec := range wa.st.aggSpecs {
		acc := &accs[i]
		switch spec.op {
		case aggGroupKey:
			continue
		case aggCount:
			if spec.arg == nil {
				acc.count++
			} else {
				av := evalNode(spec.arg, cur, ec)
				if !av.IsNull() {
					acc.count++
				}
			}
		case aggSum, aggAvg:
			av := evalNode(spec.arg, cur, ec)
			if f, ok := av.Float64(); ok {
				acc.sum += f
				acc.numCount++
			}
		case aggMin:
			av := evalNode(spec.arg, cur, ec)
			if av.IsNull() {
				continue
			}
			if f, ok := av.Float64(); ok && (av.kind == KindNumber || (av.kind == KindString && av.isCSV)) {
				if !acc.hasVal || f < acc.minVal {
					acc.minVal = f
					acc.hasVal = true
				}
			} else if !acc.hasRaw || compareValues(av, acc.minRaw) < 0 {
				delta := int64(len(av.raw) - len(acc.minRaw.raw))
				if delta > 0 {
					if err := wa.chargeMem(delta); err != nil {
						return err
					}
				}
				acc.minRaw = normalizeCSVValueForClone(av)
				acc.hasRaw = true
			}
		case aggMax:
			av := evalNode(spec.arg, cur, ec)
			if av.IsNull() {
				continue
			}
			if f, ok := av.Float64(); ok && (av.kind == KindNumber || (av.kind == KindString && av.isCSV)) {
				if !acc.hasVal || f > acc.maxVal {
					acc.maxVal = f
					acc.hasVal = true
				}
			} else if !acc.hasRaw || compareValues(av, acc.maxRaw) > 0 {
				delta := int64(len(av.raw) - len(acc.maxRaw.raw))
				if delta > 0 {
					if err := wa.chargeMem(delta); err != nil {
						return err
					}
				}
				acc.maxRaw = normalizeCSVValueForClone(av)
				acc.hasRaw = true
			}
		case aggQuantile:
			av := evalNode(spec.arg, cur, ec)
			if f, ok := av.Float64(); ok {
				if err := acc.addSample(f, wa.maxMemory, wa.sharedMem); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (q *Query) finishReducer(redIdx int, aggs []*workerAgg, w io.Writer, cfg *execConfig) error {
	st := &q.stages[redIdx]
	var summaryVals []Value

	switch st.kind {
	case stageAgg:
		merged := make([]aggAcc, len(st.aggSpecs))
		for i, spec := range st.aggSpecs {
			if spec.op == aggQuantile {
				qShards := make([]*aggAcc, len(aggs))
				for wIdx := range aggs {
					qShards[wIdx] = &aggs[wIdx].single[i]
				}
				merged[i] = mergeQuantileMulti(qShards)
			} else {
				for wIdx := range aggs {
					merged[i].mergeScalarFrom(&aggs[wIdx].single[i], spec.op)
				}
			}
		}
		if st.aggSingle != aggNone {
			summaryVals = []Value{merged[0].result(st.aggSpecs[0], NullValue())}
		} else {
			summaryVals = []Value{materializeAggObject(st.aggSpecs, merged, NullValue())}
		}

	case stageGroupBy:
		allKeys := make(map[string]Value)
		for _, wa := range aggs {
			for k, bkt := range wa.groups {
				if _, ok := allKeys[k]; !ok {
					allKeys[k] = bkt.keyVal
				}
			}
		}
		keys := make([]string, 0, len(allKeys))
		for k := range allKeys {
			keys = append(keys, k)
		}
		slices.SortFunc(keys, func(a, b string) int {
			if c := compareValues(allKeys[a], allKeys[b]); c != 0 {
				return c
			}
			return cmp.Compare(a, b)
		})
		summaryVals = make([]Value, 0, len(keys))
		qShards := make([]*aggAcc, 0, len(aggs))
		for _, k := range keys {
			mergedAccs := make([]aggAcc, len(st.aggSpecs))
			for i, spec := range st.aggSpecs {
				if spec.op == aggQuantile {
					qShards = qShards[:0]
					for _, wa := range aggs {
						if bkt, ok := wa.groups[k]; ok {
							qShards = append(qShards, &bkt.accs[i])
						}
					}
					mergedAccs[i] = mergeQuantileMulti(qShards)
				} else {
					for _, wa := range aggs {
						if bkt, ok := wa.groups[k]; ok {
							mergedAccs[i].mergeScalarFrom(&bkt.accs[i], spec.op)
						}
					}
				}
			}
			summaryVals = append(summaryVals, materializeAggObject(st.aggSpecs, mergedAccs, allKeys[k]))
		}

	case stageSortBy:
		var all []sortedItem
		for _, wa := range aggs {
			all = append(all, wa.collected...)
		}
		desc := st.sortDesc
		slices.SortFunc(all, func(a, b sortedItem) int {
			c := compareValues(a.key, b.key)
			if desc {
				c = -c
			}
			if c != 0 {
				return c
			}
			// Deterministic input-order tie-breaker across multi-core shards!
			if sc := cmp.Compare(a.shardIdx, b.shardIdx); sc != 0 {
				return sc
			}
			return cmp.Compare(a.seqIdx, b.seqIdx)
		})
		summaryVals = make([]Value, len(all))
		for i := range all {
			summaryVals[i] = all[i].val
		}

	case stageReverse:
		var all []sortedItem
		for _, wa := range aggs {
			all = append(all, wa.collected...)
		}
		slices.SortFunc(all, func(a, b sortedItem) int {
			if sc := cmp.Compare(a.shardIdx, b.shardIdx); sc != 0 {
				return sc
			}
			return cmp.Compare(a.seqIdx, b.seqIdx)
		})
		slices.Reverse(all)
		summaryVals = make([]Value, len(all))
		for i := range all {
			summaryVals[i] = all[i].val
		}

	case stageLimit:
		var all []sortedItem
		for _, wa := range aggs {
			all = append(all, wa.collected...)
		}
		slices.SortFunc(all, func(a, b sortedItem) int {
			if sc := cmp.Compare(a.shardIdx, b.shardIdx); sc != 0 {
				return sc
			}
			return cmp.Compare(a.seqIdx, b.seqIdx)
		})
		if st.limitN < len(all) {
			all = all[:st.limitN]
		}
		summaryVals = make([]Value, len(all))
		for i := range all {
			summaryVals[i] = all[i].val
		}
	}

	// Execute ALL remaining post-reducer stages uniformly (including .[], reverse, limit, group_by, agg)!
	curVals := summaryVals
	var ec evalCtx
	for idx := redIdx + 1; idx < len(q.stages); idx++ {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		pst := &q.stages[idx]
		switch pst.kind {
		case stageSortBy:
			items := make([]sortedItem, len(curVals))
			for i, v := range curVals {
				ec.scratch = ec.scratch[:0]
				items[i] = sortedItem{val: v, key: cloneValue(evalNode(pst.expr, v, &ec)), seqIdx: i}
			}
			desc := pst.sortDesc
			slices.SortFunc(items, func(a, b sortedItem) int {
				c := compareValues(a.key, b.key)
				if desc {
					c = -c
				}
				if c != 0 {
					return c
				}
				return cmp.Compare(a.seqIdx, b.seqIdx)
			})
			for i := range items {
				curVals[i] = items[i].val
			}

		case stageReverse:
			slices.Reverse(curVals)

		case stageLimit:
			if pst.limitN < len(curVals) {
				curVals = curVals[:pst.limitN]
			}

		case stageIter:
			var expanded []Value
			for _, v := range curVals {
				if v.kind == KindArray {
					ForEachArrayElem(v.raw, func(el Value) bool {
						expanded = append(expanded, cloneValue(el))
						return true
					})
				} else if v.kind == KindObject {
					ForEachObjectMember(v.raw, func(_ []byte, _ bool, val Value) bool {
						expanded = append(expanded, cloneValue(val))
						return true
					})
				}
			}
			curVals = expanded

		case stageSelect:
			nxt := curVals[:0]
			for _, v := range curVals {
				ec.scratch = ec.scratch[:0]
				if evalNode(pst.expr, v, &ec).Truthy() {
					nxt = append(nxt, v)
				}
			}
			curVals = nxt

		case stageExpr:
			for i, v := range curVals {
				ec.scratch = ec.scratch[:0]
				curVals[i] = cloneValue(evalNode(pst.expr, v, &ec))
			}

		case stageFormatTSV:
			for i, v := range curVals {
				ec.scratch = ec.scratch[:0]
				curVals[i] = cloneValue(formatRowTSV(v, &ec))
			}

		case stageFormatCSV:
			for i, v := range curVals {
				ec.scratch = ec.scratch[:0]
				curVals[i] = cloneValue(formatRowCSV(v, &ec))
			}

		case stageGroupBy, stageAgg:
			wa := newWorkerAgg(pst, 0, cfg.maxMemory)
			var postMem atomic.Int64
			wa.sharedMem = &postMem
			for _, v := range curVals {
				ec.scratch = ec.scratch[:0]
				if err := wa.add(v, &ec); err != nil {
					return err
				}
			}
			return q.finishReducer(idx, []*workerAgg{wa}, w, cfg)
		}
	}

	var out []byte
	for _, v := range curVals {
		if cfg.rawOut {
			out = v.AppendRaw(out)
		} else {
			out = v.AppendJSON(out)
		}
		out = append(out, '\n')
	}
	if cfg.stats != nil {
		cfg.stats.RecordsEmitted += int64(len(curVals))
	}
	if len(out) > 0 {
		_, err := w.Write(out)
		return err
	}
	return nil
}

func materializeAggObject(specs []aggFieldSpec, accs []aggAcc, groupKey Value) Value {
	var buf []byte
	buf = append(buf, '{')
	for i, sp := range specs {
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = appendQuotedJSONString(buf, []byte(sp.outKey))
		buf = append(buf, ':')
		rv := accs[i].result(sp, groupKey)
		buf = rv.AppendJSON(buf)
	}
	buf = append(buf, '}')
	return Value{kind: KindObject, raw: buf}
}

var _ = json.Valid
