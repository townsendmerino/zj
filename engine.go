package zj

import (
	"bytes"
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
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

// Format specifies the input wire format for ExecuteBytes, ExecuteReaderAt, ExecuteStream, and Session.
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
	RecordsSkipped int64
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
	sink      *reducerSink
}

type reducerSink struct {
	redIdx    int
	redStage  *stage
	memUsed   atomic.Int64
	shardBase int64
	limitAgg  *workerAgg
	masterAgg *workerAgg
}

func withReducerSink(sink *reducerSink) Option {
	return func(c *execConfig) { c.sink = sink }
}

func (c *execConfig) acquireLimitAgg(st *stage) (wa *workerAgg, shardBase int64, cp aggCheckpoint) {
	if c.sink != nil {
		if c.sink.limitAgg == nil {
			la := newWorkerAgg(c.sink.redStage, 0, c.maxMemory)
			la.sharedMem = &c.sink.memUsed
			c.sink.limitAgg = la
		}
		return c.sink.limitAgg, c.sink.shardBase, c.sink.limitAgg.checkpoint()
	}
	wa = newWorkerAgg(st, 0, c.maxMemory)
	var memUsed atomic.Int64
	wa.sharedMem = &memUsed
	return wa, 0, wa.checkpoint()
}

func (c *execConfig) rollbackLimitAgg(wa *workerAgg, cp aggCheckpoint) {
	if wa != nil {
		wa.rollbackTo(cp)
	}
}

func (c *execConfig) allocWorkerAggs(st *stage, workers int) (aggs []*workerAgg, shardBase int64, memPtr *atomic.Int64, rollback func()) {
	targetStage := st
	if c.sink != nil {
		targetStage = c.sink.redStage
		shardBase = c.sink.shardBase
		memPtr = &c.sink.memUsed
		if (targetStage.kind == stageSortBy || targetStage.kind == stageReverse) && workers == 1 {
			if c.sink.masterAgg == nil {
				ma := newWorkerAgg(targetStage, 0, c.maxMemory)
				ma.sharedMem = memPtr
				c.sink.masterAgg = ma
			}
			ma := c.sink.masterAgg
			cp := ma.checkpoint()
			return []*workerAgg{ma}, shardBase, memPtr, func() {
				ma.rollbackTo(cp)
			}
		}
	} else {
		var localMem atomic.Int64
		memPtr = &localMem
	}
	aggs = make([]*workerAgg, workers)
	for i := range workers {
		aggs[i] = newWorkerAgg(targetStage, i, c.maxMemory)
		aggs[i].sharedMem = memPtr
	}
	return aggs, shardBase, memPtr, func() {
		for _, wa := range aggs {
			if wa != nil {
				wa.releaseAllMem()
			}
		}
	}
}

func (q *Query) commitOrFinishReducer(redIdx int, aggs []*workerAgg, numShards int64, w io.Writer, cfg *execConfig) error {
	if cfg.sink != nil {
		prevBase := cfg.sink.shardBase
		cfg.sink.shardBase += max(int64(1), numShards)
		switch cfg.sink.redStage.kind {
		case stageLimit:
			return nil
		case stageAgg, stageGroupBy:
			if cfg.sink.masterAgg == nil {
				ma := newWorkerAgg(cfg.sink.redStage, 0, cfg.maxMemory)
				ma.sharedMem = &cfg.sink.memUsed
				cfg.sink.masterAgg = ma
			}
			for i, wa := range aggs {
				if err := cfg.sink.masterAgg.mergeChunkInOrder(wa, prevBase+int64(i)); err != nil {
					for _, rem := range aggs[i:] {
						if rem != nil {
							rem.releaseAllMem()
						}
					}
					return err
				}
				wa.releaseAllMem()
			}
			return nil
		default:
			if cfg.sink.masterAgg == nil {
				ma := newWorkerAgg(cfg.sink.redStage, 0, cfg.maxMemory)
				ma.sharedMem = &cfg.sink.memUsed
				cfg.sink.masterAgg = ma
			}
			for i, wa := range aggs {
				if wa == nil || wa == cfg.sink.masterAgg {
					continue
				}
				if err := cfg.sink.masterAgg.appendFromSortOrReverse(wa); err != nil {
					for _, rem := range aggs[i:] {
						if rem != nil && rem != cfg.sink.masterAgg {
							rem.releaseAllMem()
						}
					}
					return err
				}
				wa.releaseAllMem()
			}
			return nil
		}
	}
	return q.finishReducer(redIdx, aggs, w, cfg)
}

// Session evaluates a compiled Query once across multiple sequential inputs (files, memory-mapped
// buffers, or streams) as a single combined record stream while allowing each CSV or TSV input to
// parse its own header row. Call Finish after feeding all inputs to flush reducer stages.
type Session struct {
	q         *Query
	w         io.Writer
	baseOpts  []Option
	cfg       execConfig
	userStats *Stats
	sink      *reducerSink
	finished  bool
}

// NewSession starts a multi-input execution session writing results to w.
func (q *Query) NewSession(w io.Writer, opts ...Option) *Session {
	cfg := defaultConfig(opts)
	s := &Session{
		q:         q,
		w:         w,
		baseOpts:  slices.Clone(opts),
		cfg:       cfg,
		userStats: cfg.stats,
	}
	if !cfg.nullInput {
		if redIdx := q.firstReducerIdx(); redIdx >= 0 {
			s.sink = &reducerSink{
				redIdx:   redIdx,
				redStage: &q.stages[redIdx],
			}
		}
	}
	return s
}

// ReachedLimit reports whether a leading limit(N) reducer has already collected N records,
// allowing multi-file callers to stop opening subsequent files early.
func (s *Session) ReachedLimit() bool {
	if s.sink == nil || s.sink.redStage.kind != stageLimit || s.sink.limitAgg == nil {
		return false
	}
	return s.sink.limitAgg.collectedCount() >= s.sink.redStage.limitN
}

func (s *Session) buildInputOpts(perInput []Option, fileStats *Stats) []Option {
	n := len(s.baseOpts) + len(perInput) + 2
	out := make([]Option, 0, n)
	out = append(out, s.baseOpts...)
	out = append(out, perInput...)
	out = append(out, WithStats(fileStats))
	if s.sink != nil {
		out = append(out, withReducerSink(s.sink))
	}
	return out
}

func (s *Session) mergeFileStats(st *Stats) {
	if s.userStats == nil {
		return
	}
	s.userStats.BytesRead += st.BytesRead
	s.userStats.RecordsRead += st.RecordsRead
	s.userStats.RecordsSkipped += st.RecordsSkipped
	s.userStats.RecordsEmitted += st.RecordsEmitted
}

// ExecuteBytes feeds an in-memory or memory-mapped input into the combined session stream.
func (s *Session) ExecuteBytes(data []byte, opts ...Option) error {
	if s.finished {
		return errSessionFinished
	}
	if s.cfg.nullInput || s.ReachedLimit() {
		return nil
	}
	var st Stats
	if err := s.q.ExecuteBytes(data, s.w, s.buildInputOpts(opts, &st)...); err != nil {
		return err
	}
	s.mergeFileStats(&st)
	return nil
}

// ExecuteReaderAt feeds a random-access file of size bytes into the combined session stream.
func (s *Session) ExecuteReaderAt(ra io.ReaderAt, size int64, opts ...Option) error {
	if s.finished {
		return errSessionFinished
	}
	if s.cfg.nullInput || s.ReachedLimit() {
		return nil
	}
	var st Stats
	if err := s.q.ExecuteReaderAt(ra, size, s.w, s.buildInputOpts(opts, &st)...); err != nil {
		return err
	}
	s.mergeFileStats(&st)
	return nil
}

// ExecuteStream feeds an io.Reader into the combined session stream.
func (s *Session) ExecuteStream(r io.Reader, opts ...Option) error {
	if s.finished {
		return errSessionFinished
	}
	if s.cfg.nullInput || s.ReachedLimit() {
		return nil
	}
	var st Stats
	if err := s.q.ExecuteStream(r, s.w, s.buildInputOpts(opts, &st)...); err != nil {
		return err
	}
	s.mergeFileStats(&st)
	return nil
}

func (s *Session) releaseSink() {
	if s.sink == nil {
		return
	}
	if s.sink.limitAgg != nil {
		s.sink.limitAgg.releaseAllMem()
		s.sink.limitAgg = nil
	}
	if s.sink.masterAgg != nil {
		s.sink.masterAgg.releaseAllMem()
		s.sink.masterAgg = nil
	}
}

// Finish flushes any buffered reducer stages (`count`, `sum`, `group_by`, `sort_by`, `reverse`, `limit`)
// across all inputs fed into the session.
func (s *Session) Finish() error {
	if s.finished {
		return nil
	}
	s.finished = true
	defer s.releaseSink()
	if err := s.cfg.ctx.Err(); err != nil {
		return err
	}
	finishCfg := s.cfg
	finishCfg.sink = nil
	finishCfg.stats = s.userStats
	if finishCfg.nullInput {
		return s.q.execSingleNull(s.w, &finishCfg)
	}
	if s.sink == nil {
		return nil
	}
	if s.sink.redStage.kind == stageLimit {
		if s.sink.limitAgg == nil {
			return s.q.execEmptyAgg(s.w, &finishCfg)
		}
		return s.q.finishReducer(s.sink.redIdx, []*workerAgg{s.sink.limitAgg}, s.w, &finishCfg)
	}
	if s.sink.masterAgg == nil {
		return s.q.execEmptyAgg(s.w, &finishCfg)
	}
	return s.q.finishReducer(s.sink.redIdx, []*workerAgg{s.sink.masterAgg}, s.w, &finishCfg)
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
	defaultChunkSize   = 2 << 20   // 2 MiB L2-friendly worker shard size
	preadChunkSize     = 1 << 20   // 1 MiB virtual pread range size
	aggChunkSize       = 264 << 10 // 264 KiB fixed -j-independent shard target for deterministic aggregations
	preadLookahead     = 64 << 10
	outBufPoolCap      = 256 << 10
	maxPooledOutBufCap = 1 << 20
	preadPoolBufCap    = preadChunkSize + preadLookahead
	maxExactQuantile   = 65536 // exact sample cap per group bucket (512 KiB; power of 2)
)

var (
	errEmbeddedCSVNewline = errors.New("zj: embedded CSV newline in virtual chunk")
	errSessionFinished    = errors.New("zj: session already finished")
)

type multiLineJSONError struct {
	relOff int
}

func (e *multiLineJSONError) Error() string {
	return "zj: multi-line JSON record in JSONL shard"
}

type errBox struct {
	err error
}

func atomicMinInt64(dst *atomic.Int64, v int64) {
	for {
		cur := dst.Load()
		if v >= cur || dst.CompareAndSwap(cur, v) {
			return
		}
	}
}

type indexedErrTracker struct {
	minIdx atomic.Int64
	mu     sync.Mutex
	bestK  int64
	best   error
}

func (t *indexedErrTracker) init() {
	t.minIdx.Store(math.MaxInt64)
	t.bestK = math.MaxInt64
}

func (t *indexedErrTracker) record(k int64, err error) {
	if err == nil {
		return
	}
	t.mu.Lock()
	if k < t.bestK {
		t.bestK = k
		t.best = err
		atomicMinInt64(&t.minIdx, k)
	}
	t.mu.Unlock()
}

func (t *indexedErrTracker) err() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.best
}

var outBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, 0, outBufPoolCap)
		return &b
	},
}

var peekBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, preadLookahead)
		return &b
	},
}

var preadBufPool = sync.Pool{
	New: func() any {
		b := make([]byte, preadPoolBufCap)
		return &b
	},
}

var evalCtxPool = sync.Pool{
	New: func() any {
		return new(evalCtx)
	},
}

func getEvalCtx() *evalCtx {
	return evalCtxPool.Get().(*evalCtx)
}

func putEvalCtx(ec *evalCtx) {
	if ec == nil {
		return
	}
	clear(ec.rootSlots[:])
	clear(ec.rowCols[:])
	ec.rootSeenMask = 0
	ec.hasRootSlots = false
	ec.csvCols = nil
	ec.csvSlotCols = nil
	ec.csvHeaderIdx = nil
	if cap(ec.scratch) <= 64<<10 {
		ec.scratch = ec.scratch[:0]
	} else {
		ec.scratch = nil
	}
	evalCtxPool.Put(ec)
}

func getOutBuf(maxMem int64) (*[]byte, []byte) {
	if maxMem <= 0 || int64(outBufPoolCap) <= maxMem/2 {
		bp := outBufPool.Get().(*[]byte)
		return bp, (*bp)[:0]
	}
	initCap := int(max(int64(1024), min(int64(outBufPoolCap), maxMem/4)))
	b := make([]byte, 0, initCap)
	return &b, b
}

func putOutBuf(bp *[]byte, cur []byte) {
	if bp != nil && cap(cur) >= outBufPoolCap && cap(cur) <= maxPooledOutBufCap {
		*bp = cur[:0]
		outBufPool.Put(bp)
	}
}

func outFlushThreshold(maxMem int64) int {
	if maxMem > 0 && maxMem < int64(outBufPoolCap)*2 {
		return int(max(int64(1024), maxMem/2))
	}
	return outBufPoolCap
}

func getPeekBuf(wantCap int, maxMem int64) (*[]byte, []byte) {
	if wantCap <= preadLookahead && (maxMem <= 0 || int64(preadLookahead) <= maxMem/2) {
		bp := peekBufPool.Get().(*[]byte)
		if cap(*bp) >= wantCap {
			return bp, (*bp)[:wantCap]
		}
		peekBufPool.Put(bp)
	}
	b := make([]byte, wantCap)
	return nil, b
}

func putPeekBuf(bp *[]byte, cur []byte) {
	if bp != nil && cap(cur) >= preadLookahead && cap(cur) <= preadLookahead*2 {
		*bp = cur[:preadLookahead]
		peekBufPool.Put(bp)
	}
}

func getPreadBuf(wantCap int, maxMem int64) (*[]byte, []byte) {
	if wantCap <= preadPoolBufCap && (maxMem <= 0 || int64(preadPoolBufCap) <= maxMem/2) {
		bp := preadBufPool.Get().(*[]byte)
		if cap(*bp) >= wantCap {
			return bp, (*bp)[:wantCap]
		}
		preadBufPool.Put(bp)
	}
	b := make([]byte, wantCap)
	return nil, b
}

func putPreadBuf(bp *[]byte, cur []byte) {
	if bp != nil && cap(cur) >= preadPoolBufCap && cap(cur) <= preadPoolBufCap*2 {
		*bp = cur[:cap(cur)]
		preadBufPool.Put(bp)
	}
}

func adaptiveShardTarget(totalBytes, workers, maxChunk int) int {
	if workers <= 1 || totalBytes <= 256<<10 {
		return maxChunk
	}
	perWorker := (totalBytes + workers - 1) / workers
	return max(256<<10, min(maxChunk, perWorker))
}

func adaptiveShardTarget64(totalBytes int64, workers int, maxChunk int64) int64 {
	if workers <= 1 || totalBytes <= 256<<10 {
		return maxChunk
	}
	perWorker := (totalBytes + int64(workers) - 1) / int64(workers)
	return max(int64(256<<10), min(maxChunk, perWorker))
}

func stripUTF8BOM(b []byte) []byte {
	if len(b) >= 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF {
		return b[3:]
	}
	return b
}

// readUntilFullOrEOF fills buf up to len(buf) or genuine io.EOF, never swallowing io.ErrUnexpectedEOF.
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

func readAtFull(ra io.ReaderAt, buf []byte, off, fileSize int64) (int, error) {
	if off >= fileSize {
		return 0, nil
	}
	want := len(buf)
	if rem := fileSize - off; rem < int64(want) {
		want = int(rem)
	}
	buf = buf[:want]
	total := 0
	for total < want {
		n, err := ra.ReadAt(buf[total:], off+int64(total))
		total += n
		if err == io.EOF {
			break
		}
		if err != nil {
			return total, err
		}
		if n == 0 {
			break
		}
	}
	return total, nil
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
	return runFaultSafe(cfg.faultSafe, func() error {
		d := stripUTF8BOM(data)
		if len(d) == 0 {
			if q.hasAgg && cfg.sink == nil {
				return q.execEmptyAgg(w, &cfg)
			}
			return nil
		}
		if cfg.stats != nil {
			cfg.stats.BytesRead = origLen
		}
		fmtMode := detectFormat(d, cfg.format, false)
		switch fmtMode {
		case FormatCSV:
			return q.execTabularBytes(d, ',', true, w, &cfg)
		case FormatTSV:
			return q.execTabularBytes(d, '\t', false, w, &cfg)
		default:
			return q.execJSONBytes(d, w, &cfg)
		}
	})
}

// ExecuteReaderAt evaluates q over a seekable/random-access input of size bytes using a lock-free
// bounded ring of workers recycling 1 MiB virtual pread buffers (264 KiB fixed shards for deterministic
// aggregations, ~11-23 MiB constant Peak RSS across multi-gigabyte files).
func (q *Query) ExecuteReaderAt(ra io.ReaderAt, size int64, w io.Writer, opts ...Option) error {
	cfg := defaultConfig(opts)
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.nullInput {
		return q.execSingleNull(w, &cfg)
	}
	if size <= 0 {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}

	peekCap := int(min(size, int64(preadLookahead)))
	if cfg.maxMemory > 0 && int64(peekCap) > cfg.maxMemory {
		peekCap = int(max(int64(4096), cfg.maxMemory/2))
		peekCap = int(min(int64(peekCap), size))
	}
	peekPtr, peekRaw := getPeekBuf(peekCap, cfg.maxMemory)
	defer func() { putPeekBuf(peekPtr, peekRaw) }()
	nPeek, err := readAtFull(ra, peekRaw, 0, size)
	if err != nil {
		return err
	}
	if nPeek == 0 {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}
	if int64(nPeek) >= size {
		return q.ExecuteBytes(peekRaw[:nPeek], w, opts...)
	}

	baseOff := int64(0)
	peek := peekRaw[:nPeek]
	if len(peek) >= 3 && peek[0] == 0xEF && peek[1] == 0xBB && peek[2] == 0xBF {
		baseOff = 3
		peek = peek[3:]
	}
	fmtMode := cfg.format
	if fmtMode == FormatAuto {
		p0 := skipWS(peek, 0)
		if p0 < len(peek) && (peek[p0] == '{' || peek[p0] == '[') {
			fmtMode = FormatJSONL
		} else {
			detectCap := int(min(size, int64(512<<10)))
			if cfg.maxMemory > 0 && int64(detectCap) > cfg.maxMemory {
				detectCap = int(max(int64(4096), cfg.maxMemory/2))
				detectCap = int(min(int64(detectCap), size))
			}
			if detectCap > nPeek {
				detectRaw := make([]byte, detectCap)
				nDetect, derr := readAtFull(ra, detectRaw, 0, size)
				if derr != nil {
					return derr
				}
				detectSlice := detectRaw[:nDetect]
				if baseOff > 0 && len(detectSlice) >= int(baseOff) {
					detectSlice = detectSlice[baseOff:]
				}
				fmtMode = detectFormat(detectSlice, cfg.format, int64(nDetect) < size)
			} else {
				fmtMode = detectFormat(peek, cfg.format, int64(nPeek) < size)
			}
		}
	}

	// Delegate inputs requiring stateful cross-chunk framing (quoted CSV, FormatJSON, top-level .[], multi-line pretty JSON)
	// directly to the bounded-memory streaming engines over io.SectionReader.
	switch fmtMode {
	case FormatJSON:
		return q.execMultiLineJSONStream(peek, int64(nPeek), io.NewSectionReader(ra, int64(nPeek), size-int64(nPeek)), w, &cfg)
	case FormatCSV:
		if bytes.IndexByte(peek, '"') >= 0 || (cfg.csvHeader && bytes.IndexByte(peek, '\n') < 0) {
			return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
		}
	case FormatTSV:
		if cfg.csvHeader && bytes.IndexByte(peek, '\n') < 0 {
			return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
		}
	case FormatJSONL:
		if cfg.format == FormatAuto {
			if !q.canParallelPreadJSONL(peek) {
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
			}
		} else {
			pos := skipWS(peek, 0)
			if pos >= len(peek) || bytes.IndexByte(peek[pos:], '\n') < 0 || (peek[pos] == '[' && q.elemSubQuery != nil && isLikelySingleTopArray(peek[pos:])) {
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
			}
		}
	}

	dataStart := baseOff
	var headerMap map[string]int
	var headerNames []string
	slotPlan := tabularColPlan{maxCol: math.MaxInt, filterMaxCol: -1, usedColMask: ^uint64(0)}
	delim := byte(',')
	rfcQuotes := false
	if fmtMode == FormatCSV {
		rfcQuotes = true
	} else if fmtMode == FormatTSV {
		delim = '\t'
	}

	if fmtMode == FormatCSV || fmtMode == FormatTSV {
		if cfg.csvHeader {
			nl := bytes.IndexByte(peek, '\n')
			firstRow := bytes.TrimRight(peek[:nl], "\r")
			if cfg.maxMemory > 0 && int64(len(firstRow)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			if len(firstRow) > 0 {
				if cfg.strict && rfcQuotes && !validateStrictCSVRow(firstRow, delim) {
					return fmt.Errorf("%w: malformed CSV header row", ErrSyntax)
				}
				cols := parseTabularCells(firstRow, delim, rfcQuotes, nil)
				headerMap = make(map[string]int, len(cols))
				headerNames = make([]string, len(cols))
				for i, c := range cols {
					name, _ := c.String()
					headerNames[i] = name
					headerMap[name] = i
				}
				dataStart = baseOff + int64(nl) + 1
			}
		}
		slotPlan = q.bindCSVColumns(headerMap)
	}

	if cfg.stats != nil {
		cfg.stats.BytesRead = size
	}
	if dataStart >= size {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}

	redIdx := q.firstReducerIdx()
	orderSensitiveAgg := redIdx >= 0 && (q.stages[redIdx].kind == stageAgg || q.stages[redIdx].kind == stageGroupBy)
	vChunk := adaptiveShardTarget64(size-dataStart, cfg.workers, preadChunkSize)
	if orderSensitiveAgg {
		vChunk = int64(aggChunkSize)
	}
	if cfg.maxMemory > 0 {
		vChunk = min(vChunk, max(int64(4096), cfg.maxMemory/4))
	}
	lookahead := min(int64(preadLookahead), vChunk)
	if orderSensitiveAgg {
		lookahead = min(int64(8<<10), vChunk)
	}
	numChunks := (size - dataStart + vChunk - 1) / vChunk
	if orderSensitiveAgg && numChunks > 1 && (size-dataStart)-(numChunks-1)*vChunk <= vChunk/4 {
		numChunks--
	}

	// Sequential early-exit fast path for limit(N): reads only prefix chunks until limitN items match.
	if redIdx >= 0 && q.stages[redIdx].kind == stageLimit {
		wa, shardBase, prevCP := cfg.acquireLimitAgg(&q.stages[redIdx])
		ec := getEvalCtx()
		defer putEvalCtx(ec)
		var colBuf []Value
		wbPtr, wBuf := getPreadBuf(int(vChunk+lookahead), cfg.maxMemory)
		defer func() { putPreadBuf(wbPtr, wBuf) }()
		var totalRead, totalSkip int64
		for k := int64(0); k < numChunks; k++ {
			if err := cfg.ctx.Err(); err != nil {
				if cfg.sink == nil {
					wa.releaseAllMem()
				}
				return err
			}
			if wa.collectedCount() >= wa.st.limitN {
				break
			}
			slice, _, realEnd, rerr := readSnappedPreadChunk(ra, k, numChunks, dataStart, size, vChunk, lookahead, cfg.maxMemory, &wBuf)
			if rerr != nil {
				if cfg.sink == nil {
					wa.releaseAllMem()
				}
				return rerr
			}
			if len(slice) == 0 {
				continue
			}
			if fmtMode == FormatCSV && bytes.IndexByte(slice, '"') >= 0 && csvChunkHasEmbeddedNewline(slice, ',') {
				cfg.rollbackLimitAgg(wa, prevCP)
				if cfg.stats != nil {
					cfg.stats.BytesRead = 0
				}
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
			}
			wa.beginShard(shardBase + k)
			var rd, sk int64
			if fmtMode == FormatCSV || fmtMode == FormatTSV {
				rd, _, err = q.processTabularShard(slice, delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, ec, &colBuf, &cfg, nil, wa)
			} else {
				rd, sk, _, err = q.processJSONLShard(slice, slice, realEnd >= size, redIdx, ec, &cfg, nil, wa)
			}
			totalRead += rd
			totalSkip += sk
			if err != nil {
				var mlErr *multiLineJSONError
				if errors.As(err, &mlErr) {
					cfg.rollbackLimitAgg(wa, prevCP)
					if cfg.stats != nil {
						cfg.stats.BytesRead = 0
					}
					mlOpts := append(slices.Clone(opts), WithFormat(FormatJSON))
					return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, mlOpts...)
				}
				if cfg.sink == nil {
					wa.releaseAllMem()
				}
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsSkipped += totalSkip
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{wa}, numChunks, w, &cfg)
	}

	workers := int(min(int64(cfg.workers), numChunks))
	if cfg.maxMemory > 0 {
		maxW := int(max(int64(1), cfg.maxMemory/max(int64(1), vChunk+lookahead+int64(outBufPoolCap))))
		workers = min(workers, maxW)
	}

	if orderSensitiveAgg {
		chunkAggs, rd, sk, aerr := runOrderedChunkAggList(&q.stages[redIdx], numChunks, workers, &cfg, func() (func(int64, *workerAgg) (int64, int64, error), func()) {
			ec := getEvalCtx()
			var colBuf []Value
			wbPtr, wBuf := getPreadBuf(int(vChunk+lookahead), cfg.maxMemory)
			return func(k int64, wa *workerAgg) (int64, int64, error) {
				slice, _, realEnd, rerr := readSnappedPreadChunk(ra, k, numChunks, dataStart, size, vChunk, lookahead, cfg.maxMemory, &wBuf)
				if rerr != nil {
					return 0, 0, rerr
				}
				if len(slice) == 0 {
					return 0, 0, nil
				}
				if fmtMode == FormatCSV && bytes.IndexByte(slice, '"') >= 0 && csvChunkHasEmbeddedNewline(slice, ',') {
					return 0, 0, errEmbeddedCSVNewline
				}
				if fmtMode == FormatCSV || fmtMode == FormatTSV {
					rCnt, _, perr := q.processTabularShard(slice, delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, ec, &colBuf, &cfg, nil, wa)
					return rCnt, 0, perr
				}
				rCnt, sCnt, _, perr := q.processJSONLShard(slice, slice, realEnd >= size, redIdx, ec, &cfg, nil, wa)
				return rCnt, sCnt, perr
			}, func() { putEvalCtx(ec); putPreadBuf(wbPtr, wBuf) }
		})
		if aerr != nil {
			if errors.Is(aerr, errEmbeddedCSVNewline) {
				if cfg.stats != nil {
					cfg.stats.BytesRead = 0
				}
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
			}
			var mlErr *multiLineJSONError
			if errors.As(aerr, &mlErr) {
				if cfg.stats != nil {
					cfg.stats.BytesRead = 0
				}
				mlOpts := append(slices.Clone(opts), WithFormat(FormatJSON))
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, mlOpts...)
			}
			return aerr
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += rd
			cfg.stats.RecordsSkipped += sk
		}
		return q.commitOrFinishReducer(redIdx, chunkAggs, numChunks, w, &cfg)
	}

	// Parallel lock-free SortBy / Reverse path using exactly O(workers) workerAggs & buffers.
	if redIdx >= 0 {
		aggs, shardBase, _, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], workers)
		var nextChunk atomic.Int64
		var errs indexedErrTracker
		errs.init()
		var totalRead, totalSkip atomic.Int64
		var wg sync.WaitGroup
		for wIdx := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				wa := aggs[workerID]
				ec := getEvalCtx()
				defer putEvalCtx(ec)
				var colBuf []Value
				wbPtr, wBuf := getPreadBuf(int(vChunk+lookahead), cfg.maxMemory)
				defer func() { putPreadBuf(wbPtr, wBuf) }()
				for {
					k := nextChunk.Add(1) - 1
					if k >= numChunks || k >= errs.minIdx.Load() {
						return
					}
					if err := cfg.ctx.Err(); err != nil {
						errs.record(k, err)
						return
					}
					slice, _, realEnd, rerr := readSnappedPreadChunk(ra, k, numChunks, dataStart, size, vChunk, lookahead, cfg.maxMemory, &wBuf)
					if rerr != nil {
						errs.record(k, rerr)
						return
					}
					if len(slice) == 0 {
						continue
					}
					if fmtMode == FormatCSV && bytes.IndexByte(slice, '"') >= 0 && csvChunkHasEmbeddedNewline(slice, ',') {
						errs.record(k, errEmbeddedCSVNewline)
						return
					}
					wa.beginShard(shardBase + k)
					var rd, sk int64
					var perr error
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, _, perr = q.processTabularShard(slice, delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, ec, &colBuf, &cfg, nil, wa)
					} else {
						rd, sk, _, perr = q.processJSONLShard(slice, slice, realEnd >= size, redIdx, ec, &cfg, nil, wa)
					}
					if perr != nil {
						errs.record(k, perr)
						return
					}
					totalRead.Add(rd)
					if sk > 0 {
						totalSkip.Add(sk)
					}
				}
			}(wIdx)
		}
		wg.Wait()
		if fErr := errs.err(); fErr != nil {
			rollbackAggs()
			if errors.Is(fErr, errEmbeddedCSVNewline) {
				if cfg.stats != nil {
					cfg.stats.BytesRead = 0
				}
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, opts...)
			}
			var mlErr *multiLineJSONError
			if errors.As(fErr, &mlErr) {
				if cfg.stats != nil {
					cfg.stats.BytesRead = 0
				}
				mlOpts := append(slices.Clone(opts), WithFormat(FormatJSON))
				return q.ExecuteStream(io.NewSectionReader(ra, 0, size), w, mlOpts...)
			}
			return fErr
		}
		if err := cfg.ctx.Err(); err != nil {
			rollbackAggs()
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
			cfg.stats.RecordsSkipped += totalSkip.Load()
		}
		return q.commitOrFinishReducer(redIdx, aggs, numChunks, w, &cfg)
	}

	// Single-worker non-reducer fast path (1 recycled pread buffer + 1 pooled outBuf):
	if workers == 1 {
		bufPtr, out := getOutBuf(cfg.maxMemory)
		defer func() { putOutBuf(bufPtr, out) }()
		ec := getEvalCtx()
		defer putEvalCtx(ec)
		var colBuf []Value
		wbPtr, wBuf := getPreadBuf(int(vChunk+lookahead), cfg.maxMemory)
		defer func() { putPreadBuf(wbPtr, wBuf) }()
		var totalRead, totalSkip, totalEmitted int64
		for k := int64(0); k < numChunks; k++ {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			slice, realStart, realEnd, rerr := readSnappedPreadChunk(ra, k, numChunks, dataStart, size, vChunk, lookahead, cfg.maxMemory, &wBuf)
			if rerr != nil {
				return rerr
			}
			if len(slice) == 0 {
				continue
			}
			if fmtMode == FormatCSV && bytes.IndexByte(slice, '"') >= 0 && csvChunkHasEmbeddedNewline(slice, ',') {
				return q.finishTailViaStream(ra, realStart, size, fmtMode, headerMap, headerNames, &slotPlan, w, &cfg, totalRead, totalSkip, totalEmitted)
			}
			var rd, sk, em int64
			var perr error
			if fmtMode == FormatCSV || fmtMode == FormatTSV {
				rd, em, perr = q.processTabularShard(slice, delim, rfcQuotes, headerMap, headerNames, &slotPlan, len(q.stages), ec, &colBuf, &cfg, &out, nil)
			} else {
				rd, sk, em, perr = q.processJSONLShard(slice, slice, realEnd >= size, len(q.stages), ec, &cfg, &out, nil)
			}
			if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			var mlErr *multiLineJSONError
			if errors.As(perr, &mlErr) {
				totalRead += rd
				totalSkip += sk
				totalEmitted += em
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						return werr
					}
					out = out[:0]
				}
				return q.finishMultiLineTailViaReaderAt(ra, realStart+int64(mlErr.relOff), size, w, &cfg, totalRead, totalSkip, totalEmitted)
			}
			if perr != nil {
				return perr
			}
			totalRead += rd
			totalSkip += sk
			totalEmitted += em
			if len(out) > 0 {
				if _, werr := w.Write(out); werr != nil {
					return werr
				}
				out = out[:0]
			}
		}
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsSkipped += totalSkip
			cfg.stats.RecordsEmitted += totalEmitted
		}
		return nil
	}

	// Parallel ordered streaming pread ring: workers reuse private 1 MiB + 64 KiB input buffers;
	// output buffers flush to w in strict sequential chunk order 0, 1, 2, ...
	window := workers * 2
	if cfg.maxMemory > 0 {
		maxWin := int(max(int64(1), min(int64(window), cfg.maxMemory/int64(outBufPoolCap))))
		window = maxWin
		workers = min(workers, window)
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextChunk atomic.Int64
	var stopAfterChunk atomic.Int64
	stopAfterChunk.Store(math.MaxInt64)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ec := getEvalCtx()
			defer putEvalCtx(ec)
			var colBuf []Value
			wbPtr, wBuf := getPreadBuf(int(vChunk+lookahead), cfg.maxMemory)
			defer func() { putPreadBuf(wbPtr, wBuf) }()
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				k := nextChunk.Add(1) - 1
				if k >= numChunks || k > stopAfterChunk.Load() {
					<-sem
					return
				}
				slice, realStart, realEnd, rerr := readSnappedPreadChunk(ra, k, numChunks, dataStart, size, vChunk, lookahead, cfg.maxMemory, &wBuf)
				if rerr != nil {
					select {
					case resCh <- chunkResult{idx: k, startOff: realStart, endOff: realEnd, err: rerr}:
					case <-ctx.Done():
						<-sem
					}
					return
				}
				if fmtMode == FormatCSV && len(slice) > 0 && bytes.IndexByte(slice, '"') >= 0 && csvChunkHasEmbeddedNewline(slice, ',') {
					select {
					case resCh <- chunkResult{idx: k, startOff: realStart, endOff: realEnd, err: errEmbeddedCSVNewline}:
					case <-ctx.Done():
						<-sem
					}
					return
				}
				bp, buf := getOutBuf(cfg.maxMemory)
				var rd, sk, em int64
				var perr error
				if len(slice) > 0 {
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, em, perr = q.processTabularShard(slice, delim, rfcQuotes, headerMap, headerNames, &slotPlan, len(q.stages), ec, &colBuf, &cfg, &buf, nil)
					} else {
						rd, sk, em, perr = q.processJSONLShard(slice, slice, realEnd >= size, len(q.stages), ec, &cfg, &buf, nil)
					}
					if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory {
						perr = ErrLimitExceeded
					}
				}
				*bp = buf
				select {
				case resCh <- chunkResult{idx: k, bufPtr: bp, read: rd, skipped: sk, emitted: em, startOff: realStart, endOff: realEnd, err: perr}:
				case <-ctx.Done():
					putOutBuf(bp, buf)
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

	pending := make(map[int64]chunkResult, window)
	expect := int64(0)
	var totalRead, totalSkip, totalEmitted int64
	var retErr error
	errChunk := int64(math.MaxInt64)
	fallbackChunk := int64(math.MaxInt64)
	fallbackMultiLine := false
	fallbackRelOff := 0
	flushedEndOff := dataStart

	for r := range resCh {
		var mlErr *multiLineJSONError
		if errors.Is(r.err, errEmbeddedCSVNewline) {
			if r.idx < fallbackChunk {
				fallbackChunk = r.idx
				fallbackMultiLine = false
				fallbackRelOff = 0
				atomicMinInt64(&stopAfterChunk, r.idx)
			}
		} else if errors.As(r.err, &mlErr) {
			if r.idx < fallbackChunk {
				fallbackChunk = r.idx
				fallbackMultiLine = true
				fallbackRelOff = mlErr.relOff
				atomicMinInt64(&stopAfterChunk, r.idx)
			}
		} else if r.err != nil {
			if r.idx < errChunk {
				errChunk = r.idx
				retErr = r.err
				atomicMinInt64(&stopAfterChunk, r.idx)
			}
		}
		pending[r.idx] = r
		for {
			stopAt := min(errChunk, fallbackChunk)
			if expect == stopAt && (errChunk <= fallbackChunk || !fallbackMultiLine) {
				cancel()
				break
			}
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			if fallbackChunk < errChunk && fallbackMultiLine && cur.idx == fallbackChunk {
				flushedEndOff = cur.startOff + int64(fallbackRelOff)
			} else if cur.endOff > flushedEndOff && cur.idx < stopAt {
				flushedEndOff = cur.endOff
			}
			if cur.bufPtr != nil {
				out := *cur.bufPtr
				if cur.idx < stopAt || (fallbackChunk < errChunk && fallbackMultiLine && cur.idx == fallbackChunk) {
					totalRead += cur.read
					totalSkip += cur.skipped
					totalEmitted += cur.emitted
					if len(out) > 0 {
						if _, werr := w.Write(out); werr != nil {
							errChunk = cur.idx
							retErr = werr
							cancel()
						}
					}
				}
				putOutBuf(cur.bufPtr, out)
			}
			<-sem
			if cur.idx >= stopAt {
				cancel()
				break
			}
		}
	}
	for _, rem := range pending {
		if rem.bufPtr != nil {
			putOutBuf(rem.bufPtr, *rem.bufPtr)
		}
	}
	if retErr != nil && errChunk <= fallbackChunk {
		return retErr
	}
	if fallbackChunk < math.MaxInt64 {
		if fallbackMultiLine {
			return q.finishMultiLineTailViaReaderAt(ra, flushedEndOff, size, w, &cfg, totalRead, totalSkip, totalEmitted)
		}
		return q.finishTailViaStream(ra, flushedEndOff, size, fmtMode, headerMap, headerNames, &slotPlan, w, &cfg, totalRead, totalSkip, totalEmitted)
	}
	if err := cfg.ctx.Err(); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += totalRead
		cfg.stats.RecordsSkipped += totalSkip
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

func (q *Query) finishTailViaStream(ra io.ReaderAt, offset, size int64, fmtMode Format, headerMap map[string]int, headerNames []string, slotPlan *tabularColPlan, w io.Writer, cfg *execConfig, prevRead, prevSkip, prevEmitted int64) error {
	if cfg.stats != nil {
		cfg.stats.RecordsRead += prevRead
		cfg.stats.RecordsSkipped += prevSkip
		cfg.stats.RecordsEmitted += prevEmitted
	}
	if offset >= size {
		return nil
	}
	sr := io.NewSectionReader(ra, offset, size-offset)
	tailCfg := *cfg
	tailCfg.csvHeader = false
	var tailStats Stats
	if cfg.stats != nil {
		tailCfg.stats = &tailStats
	}
	err := q.execStreamingChunksWithHeader(nil, 0, sr, fmtMode, headerMap, headerNames, slotPlan, w, &tailCfg)
	if err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += tailStats.RecordsRead
		cfg.stats.RecordsSkipped += tailStats.RecordsSkipped
		cfg.stats.RecordsEmitted += tailStats.RecordsEmitted
	}
	return nil
}

func (q *Query) finishMultiLineTailViaReaderAt(ra io.ReaderAt, offset, size int64, w io.Writer, cfg *execConfig, prevRead, prevSkip, prevEmitted int64) error {
	if cfg.stats != nil {
		cfg.stats.RecordsRead += prevRead
		cfg.stats.RecordsSkipped += prevSkip
		cfg.stats.RecordsEmitted += prevEmitted
	}
	if offset >= size {
		return nil
	}
	sr := io.NewSectionReader(ra, offset, size-offset)
	tailCfg := *cfg
	var tailStats Stats
	if cfg.stats != nil {
		tailCfg.stats = &tailStats
	}
	if err := q.execMultiLineJSONStream(nil, 0, sr, w, &tailCfg); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += tailStats.RecordsRead
		cfg.stats.RecordsSkipped += tailStats.RecordsSkipped
		cfg.stats.RecordsEmitted += tailStats.RecordsEmitted
	}
	return nil
}

func (q *Query) canParallelPreadJSONL(peek []byte) bool {
	return q.canParallelPreadJSONLAt(peek, peek, false)
}

func (q *Query) canParallelPreadJSONLAt(peek, fullFromZero []byte, fullAtEOF bool) bool {
	pos := skipWS(peek, 0)
	if pos >= len(peek) {
		return false
	}
	if peek[pos] == '[' && q.elemSubQuery != nil && isLikelySingleTopArray(peek[pos:]) {
		return false
	}
	nl := bytes.IndexByte(peek[pos:], '\n')
	if nl < 0 {
		return false
	}
	lastNL := bytes.LastIndexByte(peek, '\n')
	off := pos
	checkedLines := 0
	for off <= lastNL {
		relNL := bytes.IndexByte(peek[off:lastNL+1], '\n')
		if relNL < 0 {
			break
		}
		lineStart := off
		line := peek[off : off+relNL]
		off += relNL + 1
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		lp := skipHorizontalWS(line, 0)
		if lp >= len(line) {
			continue
		}
		checkedLines++
		for lp < len(line) {
			endV, ok := skipValueFast(line, lp)
			if !ok {
				if (line[lp] == '{' || line[lp] == '[') && probeMultiLineJSON(fullFromZero[lineStart+lp:], fullAtEOF) {
					return false
				}
				break
			}
			nextLP := skipHorizontalWS(line, endV)
			if nextLP < len(line) && !lineRemainderValidJSONValues(line[nextLP:], false) {
				break
			}
			lp = nextLP
		}
	}
	return checkedLines > 0
}

const (
	mlObjKeyOrEnd uint8 = iota
	mlObjKey
	mlObjColon
	mlObjVal
	mlObjCommaOrEnd
	mlArrValOrEnd
	mlArrVal
	mlArrCommaOrEnd
)

const maxMultiLineProbeDepth = 1024

func skipWSTrackNL(b []byte, pos int, sawNL *bool) int {
	for pos < len(b) {
		c := b[pos]
		if c > ' ' {
			break
		}
		if c == '\n' {
			*sawNL = true
		} else if c != ' ' && c != '\t' && c != '\r' {
			break
		}
		pos++
	}
	return pos
}

func isTruncatedValidString(b []byte, pos int) bool {
	n := len(b)
	if pos >= n || b[pos] != '"' {
		return false
	}
	for i := pos + 1; i < n; i++ {
		c := b[i]
		if c < 0x20 || c == '"' {
			return false
		}
		if c == '\\' {
			i++
			if i >= n {
				return true
			}
			switch b[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			case 'u':
				for k := 1; k <= 4 && i+k < n; k++ {
					hc := b[i+k]
					if !((hc >= '0' && hc <= '9') || (hc >= 'a' && hc <= 'f') || (hc >= 'A' && hc <= 'F')) {
						return false
					}
				}
				if i+4 >= n {
					return true
				}
				i += 4
			default:
				return false
			}
		}
	}
	return true
}

// probeMultiLineJSON performs a fast zero-alloc RFC-8259 token-step check on rem (starting with '{' or '[').
// Malformed JSONL inputs like "{\ngarbage\n" or "40000 x {\n" fail at the next token in O(1).
func probeMultiLineJSON(rem []byte, atEOF bool) bool {
	if len(rem) == 0 || (rem[0] != '{' && rem[0] != '[') {
		return false
	}
	var objStack [maxMultiLineProbeDepth / 64]uint64
	setObjBit := func(d int, isObj bool) {
		w := uint(d) >> 6
		b := uint(d) & 63
		if isObj {
			objStack[w] |= uint64(1) << b
		} else {
			objStack[w] &^= uint64(1) << b
		}
	}
	isObjAt := func(d int) bool {
		return (objStack[uint(d)>>6] & (uint64(1) << (uint(d) & 63))) != 0
	}
	commaStateFor := func(d int) uint8 {
		if isObjAt(d) {
			return mlObjCommaOrEnd
		}
		return mlArrCommaOrEnd
	}

	depth := 1
	var expect uint8
	if rem[0] == '{' {
		setObjBit(0, true)
		expect = mlObjKeyOrEnd
	} else {
		setObjBit(0, false)
		expect = mlArrValOrEnd
	}

	sawNL := false
	pos := 1
	for depth > 0 {
		pos = skipWSTrackNL(rem, pos, &sawNL)
		if pos >= len(rem) {
			return !atEOF
		}
		c := rem[pos]
		switch expect {
		case mlObjKeyOrEnd:
			if c == '}' {
				depth--
				pos++
				if depth == 0 {
					return sawNL
				}
				expect = commaStateFor(depth - 1)
				continue
			}
			if c != '"' {
				return false
			}
			endS, okS := validateStringSpan(rem, pos)
			if !okS {
				return !atEOF && isTruncatedValidString(rem, pos)
			}
			pos = endS
			expect = mlObjColon

		case mlObjKey:
			if c != '"' {
				return false
			}
			endS, okS := validateStringSpan(rem, pos)
			if !okS {
				return !atEOF && isTruncatedValidString(rem, pos)
			}
			pos = endS
			expect = mlObjColon

		case mlObjColon:
			if c != ':' {
				return false
			}
			pos++
			expect = mlObjVal

		case mlObjCommaOrEnd:
			if c == ',' {
				pos++
				expect = mlObjKey
				continue
			}
			if c == '}' {
				depth--
				pos++
				if depth == 0 {
					return sawNL
				}
				expect = commaStateFor(depth - 1)
				continue
			}
			return false

		case mlArrCommaOrEnd:
			if c == ',' {
				pos++
				expect = mlArrVal
				continue
			}
			if c == ']' {
				depth--
				pos++
				if depth == 0 {
					return sawNL
				}
				expect = commaStateFor(depth - 1)
				continue
			}
			return false

		default: // mlObjVal, mlArrValOrEnd, mlArrVal
			if expect == mlArrValOrEnd && c == ']' {
				depth--
				pos++
				if depth == 0 {
					return sawNL
				}
				expect = commaStateFor(depth - 1)
				continue
			}
			switch c {
			case '{':
				if depth >= maxMultiLineProbeDepth {
					return false
				}
				setObjBit(depth, true)
				depth++
				pos++
				expect = mlObjKeyOrEnd
			case '[':
				if depth >= maxMultiLineProbeDepth {
					return false
				}
				setObjBit(depth, false)
				depth++
				pos++
				expect = mlArrValOrEnd
			case '"':
				endS, okS := validateStringSpan(rem, pos)
				if !okS {
					return !atEOF && isTruncatedValidString(rem, pos)
				}
				pos = endS
				expect = commaStateFor(depth - 1)
			case 't':
				if pos+4 > len(rem) {
					return !atEOF && bytes.HasPrefix([]byte("true"), rem[pos:])
				}
				if string(rem[pos:pos+4]) != "true" || !isJSONTerm(rem, pos+4) {
					return false
				}
				pos += 4
				expect = commaStateFor(depth - 1)
			case 'f':
				if pos+5 > len(rem) {
					return !atEOF && bytes.HasPrefix([]byte("false"), rem[pos:])
				}
				if string(rem[pos:pos+5]) != "false" || !isJSONTerm(rem, pos+5) {
					return false
				}
				pos += 5
				expect = commaStateFor(depth - 1)
			case 'n':
				if pos+4 > len(rem) {
					return !atEOF && bytes.HasPrefix([]byte("null"), rem[pos:])
				}
				if string(rem[pos:pos+4]) != "null" || !isJSONTerm(rem, pos+4) {
					return false
				}
				pos += 4
				expect = commaStateFor(depth - 1)
			default:
				if c == '-' || (c >= '0' && c <= '9') {
					endN, okN := scanJSONNumberEnd(rem, pos)
					if !okN {
						return !atEOF && isTruncatedValidNumber(rem[pos:])
					}
					pos = endN
					expect = commaStateFor(depth - 1)
				} else {
					return false
				}
			}
		}
	}
	return sawNL
}

func isTruncatedValidNumber(b []byte) bool {
	if len(b) == 0 {
		return false
	}
	for i, c := range b {
		if (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || (c == '-' && (i == 0 || b[i-1] == 'e' || b[i-1] == 'E')) {
			continue
		}
		return false
	}
	return true
}

func lineRemainderValidJSONValues(rem []byte, _ bool) bool {
	p := skipHorizontalWS(rem, 0)
	if p >= len(rem) {
		return true
	}
	for p < len(rem) {
		v, endV, ok := parseAt(rem, p)
		if !ok {
			return false
		}
		if v.kind == KindString && !validStringValue(v) {
			return false
		}
		p = skipHorizontalWS(rem, endV)
	}
	return true
}

func csvChunkHasEmbeddedNewline(slice []byte, delim byte) bool {
	var st simd.ScanState
	i := 0
	n := len(slice)
	for i+64 <= n {
		blk := slice[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		inStr, _, _ := simd.ResolveCSVMasks(blk, cm, delim, &st)
		if (cm.Newlines & inStr) != 0 {
			return true
		}
		i += 64
	}
	if i < n {
		tail := slice[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		inStr, _, _ := simd.ResolveCSVMasks(tail, cm, delim, &st)
		if (cm.Newlines & inStr) != 0 {
			return true
		}
	}
	return st.PrevInString != 0
}

// readSnappedPreadChunk reads the disjoint newline-snapped range [B(k), B(k+1)) for virtual chunk k.
func readSnappedPreadChunk(ra io.ReaderAt, k, numChunks, dataStart, size, vChunk, lookahead, maxMem int64, wBuf *[]byte) ([]byte, int64, int64, error) {
	vStart := dataStart + k*vChunk
	if vStart >= size {
		return nil, size, size, nil
	}
	vEnd := min(size, vStart+vChunk)
	wantRead := int(min(size-vStart, vChunk+lookahead))
	if k == numChunks-1 {
		vEnd = size
		wantRead = int(size - vStart)
	}
	if cap(*wBuf) < wantRead {
		*wBuf = make([]byte, wantRead)
	}
	buf := (*wBuf)[:wantRead]
	n, err := readAtFull(ra, buf, vStart, size)
	if err != nil {
		return nil, 0, 0, err
	}
	buf = buf[:n]

	localStart := 0
	if k > 0 {
		nl := bytes.IndexByte(buf, '\n')
		if nl < 0 {
			// No '\n' anywhere in [vStart, min(size, vEnd+lookahead)], so B(k) == B(k+1): empty chunk!
			return nil, 0, 0, nil
		}
		localStart = nl + 1
	}
	realStart := vStart + int64(localStart)

	if k == numChunks-1 || (vStart+int64(n) >= size && int64(n) <= vChunk) {
		if localStart >= n {
			return nil, realStart, realStart, nil
		}
		return buf[localStart:n], realStart, vStart + int64(n), nil
	}

	localVEnd := int(vEnd - vStart)
	if localStart > localVEnd {
		// First '\n' after vStart was already >= vEnd, so B(k) == B(k+1)!
		return nil, realStart, realStart, nil
	}
	if localVEnd >= n {
		return buf[localStart:n], realStart, vStart + int64(n), nil
	}
	if nlEnd := bytes.IndexByte(buf[localVEnd:], '\n'); nlEnd >= 0 {
		localEnd := localVEnd + nlEnd + 1
		return buf[localStart:localEnd], realStart, vStart + int64(localEnd), nil
	}
	if vStart+int64(n) >= size {
		return buf[localStart:n], realStart, size, nil
	}

	// Rare oversized line (> lookahead) crossing vEnd: compact live prefix to index 0 and extend up to maxMem.
	curLen := n - localStart
	copy((*wBuf)[:curLen], buf[localStart:n])
	fileOff := vStart + int64(n)
	const step = 64 << 10
	for fileOff < size {
		rem := int(min(int64(step), size-fileOff))
		if maxMem > 0 && int64(curLen)+1 > maxMem {
			// Check whether the single unsplit tail line since the last '\n' exceeds maxMem:
			tailStart := bytes.LastIndexByte((*wBuf)[:curLen], '\n') + 1
			if int64(curLen-tailStart+1) > maxMem {
				return nil, 0, 0, ErrLimitExceeded
			}
		}
		if cap(*wBuf) < curLen+rem {
			newCap := max(cap(*wBuf)*2, curLen+rem)
			grown := make([]byte, newCap)
			copy(grown, (*wBuf)[:curLen])
			*wBuf = grown
		}
		ext := (*wBuf)[curLen : curLen+rem]
		nr, rerr := readAtFull(ra, ext, fileOff, size)
		if rerr != nil {
			return nil, 0, 0, rerr
		}
		if nr == 0 {
			break
		}
		if nl := bytes.IndexByte(ext[:nr], '\n'); nl >= 0 {
			tailStart := bytes.LastIndexByte((*wBuf)[:curLen], '\n') + 1
			if maxMem > 0 && int64((curLen+nl)-tailStart) > maxMem {
				return nil, 0, 0, ErrLimitExceeded
			}
			endLen := curLen + nl + 1
			return (*wBuf)[:endLen], realStart, fileOff + int64(nl) + 1, nil
		}
		curLen += nr
		fileOff += int64(nr)
	}
	return (*wBuf)[:curLen], realStart, fileOff, nil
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
		initCap64 = min(initCap64, max(int64(4096), cfg.maxMemory/4))
	}
	initBuf := make([]byte, int(initCap64))
	n0, eof0, err0 := readUntilFullOrEOF(r, initBuf)
	if err0 != nil {
		return err0
	}
	if n0 == 0 {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, &cfg)
		}
		return nil
	}
	if eof0 {
		return q.ExecuteBytes(initBuf[:n0], w, opts...)
	}

	firstChunk := stripUTF8BOM(initBuf[:n0])
	fmtMode := detectFormat(firstChunk, cfg.format, true)

	if fmtMode != FormatCSV && fmtMode != FormatTSV {
		if fmtMode == FormatJSON {
			return q.execMultiLineJSONStream(firstChunk, int64(n0), r, w, &cfg)
		}
		pos := skipWS(firstChunk, 0)
		if pos >= len(firstChunk) {
			return q.execMultiLineJSONStream(firstChunk, int64(n0), r, w, &cfg)
		}
		if cfg.format == FormatAuto {
			if !q.canParallelPreadJSONL(firstChunk) {
				return q.execMultiLineJSONStream(firstChunk, int64(n0), r, w, &cfg)
			}
		} else if bytes.IndexByte(firstChunk[pos:], '\n') < 0 || (firstChunk[pos] == '[' && q.elemSubQuery != nil && isLikelySingleTopArray(firstChunk[pos:])) {
			return q.execMultiLineJSONStream(firstChunk, int64(n0), r, w, &cfg)
		}
	}

	return q.execStreamingChunks(firstChunk, int64(n0), r, fmtMode, w, &cfg)
}

func isLikelySingleTopArray(b []byte) bool {
	nl := bytes.IndexByte(b, '\n')
	if nl < 0 {
		return true
	}
	firstLine := bytes.TrimRight(b[:nl], "\r")
	endV, ok := skipValueFast(firstLine, 0)
	return !ok || endV == 0
}

func skipSpacesCR(b []byte, pos int) int {
	for pos < len(b) && (b[pos] == ' ' || b[pos] == '\r') {
		pos++
	}
	return pos
}

func followingLinesAreJSONL(rest []byte, windowTruncated, hasTab bool) bool {
	validLines := 0
	checkedCandidates := 0
	off := 0
	for off < len(rest) && validLines < 4 && checkedCandidates < 8 {
		nl := bytes.IndexByte(rest[off:], '\n')
		var line []byte
		if nl < 0 {
			if windowTruncated || validLines > 0 {
				break
			}
			line = rest[off:]
			off = len(rest)
		} else {
			line = rest[off : off+nl]
			off += nl + 1
		}
		line = bytes.TrimRight(line, "\r")
		lp := skipHorizontalWS(line, 0)
		if lp >= len(line) {
			continue
		}
		if validLines == 0 && checkedCandidates == 0 && line[lp] == '#' {
			continue
		}
		if hasTab && bytes.IndexByte(line[:lp], '\t') >= 0 {
			return false
		}
		if line[lp] != '{' && line[lp] != '[' {
			return false
		}
		_, endV, ok := parseAt(line, lp)
		if ok {
			tailEnd := skipHorizontalWS(line, endV)
			if hasTab {
				tailEnd = skipSpacesCR(line, endV)
			}
			if tailEnd != len(line) {
				return false
			}
			validLines++
			checkedCandidates++
			continue
		}
		endC, okC := skipComposite(line, lp)
		if !okC {
			return false
		}
		tailEnd := skipHorizontalWS(line, endC)
		if hasTab {
			tailEnd = skipSpacesCR(line, endC)
		}
		if tailEnd != len(line) {
			return false
		}
		checkedCandidates++
	}
	return validLines > 0
}

func detectFormat(data []byte, requested Format, dataTruncated bool) Format {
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
	const maxDetectWindow = 256 << 10
	winEnd := min(len(data), pos+maxDetectWindow)
	lineEnd := bytes.IndexByte(data[pos:winEnd], '\n')
	var line []byte
	var rest []byte
	restTruncated := dataTruncated
	if lineEnd >= 0 {
		line = data[pos : pos+lineEnd]
		restStart := pos + lineEnd + 1
		restEnd := min(len(data), restStart+maxDetectWindow)
		rest = data[restStart:restEnd]
		restTruncated = dataTruncated || restEnd < len(data)
	} else {
		line = data[pos:winEnd]
	}
	line = bytes.TrimRight(line, "\r")
	if c == '"' {
		_, _, nxt, ok := scanString(line, 0)
		if ok {
			nxt = skipWS(line, nxt)
			if nxt < len(line) {
				if line[nxt] == ',' {
					if followingLinesAreJSONL(rest, restTruncated, false) {
						return FormatJSONL
					}
					return FormatCSV
				}
				if line[nxt] == '\t' {
					if followingLinesAreJSONL(rest, restTruncated, true) {
						return FormatJSONL
					}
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
		if followingLinesAreJSONL(rest, restTruncated, true) {
			return FormatJSONL
		}
		return FormatTSV
	}
	if bytes.IndexByte(line, ',') >= 0 {
		if followingLinesAreJSONL(rest, restTruncated, false) {
			return FormatJSONL
		}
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
	if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
		return ErrLimitExceeded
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

func (q *Query) hasOrderSensitiveAgg() bool {
	redIdx := q.firstReducerIdx()
	if redIdx < 0 {
		return false
	}
	k := q.stages[redIdx].kind
	return k == stageAgg || k == stageGroupBy
}

// --- JSON / JSONL Execution ---

func (q *Query) execJSONBytes(data []byte, w io.Writer, cfg *execConfig) error {
	pos := skipWS(data, 0)
	if pos >= len(data) {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}

	if data[pos] == '[' && q.elemSubQuery != nil {
		end, ok := skipComposite(data, pos)
		if ok && skipWS(data, end) == len(data) {
			elemSlices, skipped, err := sliceTopLevelArrayElements(data[pos:end], cfg.strict)
			if err != nil {
				return err
			}
			if cfg.stats != nil {
				cfg.stats.RecordsSkipped += skipped
			}
			return q.elemSubQuery.execRecordSlices(elemSlices, w, cfg)
		}
	}

	singleLineJSONL := false
	switch cfg.format {
	case FormatJSON:
		singleLineJSONL = false
	case FormatJSONL:
		singleLineJSONL = true
	default:
		nl := bytes.IndexByte(data[pos:], '\n')
		if nl < 0 {
			singleLineJSONL = true
		} else {
			probeWindow := data[pos:min(len(data), pos+preadLookahead)]
			if bytes.IndexByte(probeWindow, '\n') < 0 {
				firstLine := bytes.TrimRight(data[pos:pos+nl], "\r")
				if endV, ok := skipValueFast(firstLine, 0); ok && endV > 0 {
					singleLineJSONL = true
				} else if !(firstLine[0] == '{' || firstLine[0] == '[') || !probeMultiLineJSON(data[pos:], true) {
					singleLineJSONL = true
				}
			} else {
				singleLineJSONL = q.canParallelPreadJSONLAt(probeWindow, data[pos:], true)
			}
		}
	}

	if singleLineJSONL {
		target := adaptiveShardTarget(len(data), cfg.workers, defaultChunkSize)
		absorbTail := false
		if q.hasOrderSensitiveAgg() {
			target = aggChunkSize
			absorbTail = true
		}
		if cfg.maxMemory > 0 {
			target = min(target, int(max(int64(4096), cfg.maxMemory/4)))
		}
		shards := cutNewlineShardsOpt(data, target, absorbTail)
		return q.execJSONShards(data, shards, w, cfg)
	}

	recSlices, skipped, err := sliceMultiLineJSONValues(data, cfg.strict)
	if err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsSkipped += skipped
	}
	return q.execRecordSlices(recSlices, w, cfg)
}

func skipHorizontalWS(b []byte, pos int) int {
	for pos < len(b) && (b[pos] == ' ' || b[pos] == '\t' || b[pos] == '\r') {
		pos++
	}
	return pos
}

func cutNewlineShards(data []byte, targetChunk int) [][]byte {
	return cutNewlineShardsOpt(data, targetChunk, false)
}

func cutNewlineShardsOpt(data []byte, targetChunk int, absorbTailSliver bool) [][]byte {
	tailLimit := targetChunk
	if absorbTailSliver {
		tailLimit = targetChunk + targetChunk/4
	}
	if len(data) <= tailLimit {
		return [][]byte{data}
	}
	shards := make([][]byte, 0, len(data)/targetChunk+2)
	off := 0
	for off < len(data) {
		if len(data)-off <= tailLimit {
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

func sliceTopLevelArrayElements(arr []byte, strict bool) ([][]byte, int64, error) {
	pos := skipWS(arr, 0)
	if pos >= len(arr) || arr[pos] != '[' {
		if strict {
			return nil, 0, fmt.Errorf("%w: expected '['", ErrSyntax)
		}
		return nil, 0, nil
	}
	pos = skipWS(arr, pos+1)
	if pos < len(arr) && arr[pos] == ']' {
		return nil, 0, nil
	}
	var elems [][]byte
	var skipped int64
	for pos < len(arr) {
		start := pos
		endV, ok := skipValueFast(arr, pos)
		if !ok {
			if strict {
				return nil, 0, fmt.Errorf("%w: malformed element in top-level JSON array", ErrSyntax)
			}
			skipped++
			return elems, skipped, nil
		}
		elems = append(elems, arr[start:endV])
		pos = skipWS(arr, endV)
		if pos >= len(arr) {
			if strict {
				return nil, 0, fmt.Errorf("%w: unclosed top-level JSON array", ErrSyntax)
			}
			break
		}
		if arr[pos] == ']' {
			return elems, skipped, nil
		}
		if arr[pos] != ',' {
			if strict {
				return nil, 0, fmt.Errorf("%w: expected ',' in JSON array", ErrSyntax)
			}
			skipped++
			break
		}
		pos = skipWS(arr, pos+1)
	}
	return elems, skipped, nil
}

func sliceMultiLineJSONValues(data []byte, strict bool) ([][]byte, int64, error) {
	var recs [][]byte
	var skipped int64
	pos := skipWS(data, 0)
	for pos < len(data) {
		start := pos
		end, ok := skipValueFast(data, pos)
		if !ok {
			if strict {
				return nil, 0, fmt.Errorf("%w: invalid JSON value at byte %d", ErrSyntax, pos)
			}
			skipped++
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
	return recs, skipped, nil
}

func (q *Query) execMultiLineJSONStream(first []byte, initBytes int64, r io.Reader, w io.Writer, cfg *execConfig) error {
	return q.execMultiLineJSONStreamInto(first, initBytes, r, w, cfg, nil)
}

func (q *Query) execMultiLineJSONStreamInto(first []byte, initBytes int64, r io.Reader, w io.Writer, cfg *execConfig, extAgg *workerAgg) error {
	carry := make([]byte, len(first))
	copy(carry, first)
	totalBytes := initBytes
	eof := false

	topLevelIterMode := q.elemSubQuery != nil && extAgg == nil
	inTopArray := false

	qRedIdx := q.firstReducerIdx()
	qStopStage := len(q.stages)
	if qRedIdx >= 0 {
		qStopStage = qRedIdx
	}
	elemStopStage := 0
	var aggStage *stage
	if qRedIdx >= 0 {
		aggStage = &q.stages[qRedIdx]
	}
	if q.elemSubQuery != nil {
		elemStopStage = len(q.elemSubQuery.stages)
		if eRed := q.elemSubQuery.firstReducerIdx(); eRed >= 0 {
			elemStopStage = eRed
			if cfg.sink == nil {
				aggStage = &q.elemSubQuery.stages[eRed]
			}
		}
	}

	wa := extAgg
	var rollbackAgg func()
	if wa == nil && qRedIdx >= 0 {
		if aggStage.kind == stageLimit {
			var shardBase int64
			var prevCP aggCheckpoint
			wa, shardBase, prevCP = cfg.acquireLimitAgg(aggStage)
			wa.beginShard(shardBase)
			rollbackAgg = func() {
				if cfg.sink == nil {
					wa.releaseAllMem()
				} else {
					cfg.rollbackLimitAgg(wa, prevCP)
				}
			}
		} else {
			var aggs []*workerAgg
			var shardBase int64
			aggs, shardBase, _, rollbackAgg = cfg.allocWorkerAggs(aggStage, 1)
			wa = aggs[0]
			wa.beginShard(shardBase)
		}
	}
	isLimit := wa != nil && wa.st.kind == stageLimit
	abortErr := func(err error) error {
		if rollbackAgg != nil {
			rollbackAgg()
		}
		return err
	}

	bufPtr, out := getOutBuf(cfg.maxMemory)
	defer func() { putOutBuf(bufPtr, out) }()
	flushLim := outFlushThreshold(cfg.maxMemory)

	var ec evalCtx
	var totalRead, totalSkip, totalEmitted int64
	scratchCap64 := int64(defaultChunkSize)
	if cfg.maxMemory > 0 {
		scratchCap64 = min(scratchCap64, max(int64(4096), cfg.maxMemory/4))
	}
	readScratch := make([]byte, int(scratchCap64))

	for {
		if err := cfg.ctx.Err(); err != nil {
			return abortErr(err)
		}
		if isLimit && wa.collectedCount() >= wa.st.limitN {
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
					return abortErr(fmt.Errorf("%w: malformed JSON in stream", ErrSyntax))
				}
				advance := max(p+1, endV)
				if advance >= len(carry) {
					if eof {
						totalSkip++
						p = len(carry)
					}
					break
				}
				nl := bytes.IndexByte(carry[advance:], '\n')
				if nl < 0 {
					if eof {
						totalSkip++
						p = len(carry)
					}
					break
				}
				totalSkip++
				p = advance + nl + 1
				madeProgress = true
				continue
			}
			if !eof && endV == len(carry) && carry[p] != '{' && carry[p] != '[' && carry[p] != '"' {
				break
			}
			rec := carry[p:endV]
			if cfg.maxMemory > 0 && int64(len(rec)) > cfg.maxMemory {
				return abortErr(ErrLimitExceeded)
			}
			execQ := q
			stopSt := qStopStage
			if inTopArray {
				execQ = q.elemSubQuery
				stopSt = elemStopStage
			}
			if err := execQ.processOneJSONRecord(rec, stopSt, &ec, cfg, &out, &totalEmitted, wa); err != nil {
				if cfg.strict || !errors.Is(err, ErrSyntax) {
					return abortErr(err)
				}
				totalSkip++
			} else {
				totalRead++
			}
			if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
				return abortErr(ErrLimitExceeded)
			}
			p = endV
			madeProgress = true
			if isLimit && wa.collectedCount() >= wa.st.limitN {
				break
			}
			if len(out) >= flushLim {
				if _, werr := w.Write(out); werr != nil {
					return abortErr(werr)
				}
				out = out[:0]
			}
		}

		if p > 0 {
			carry = append(carry[:0], carry[p:]...)
		}
		if eof && (!madeProgress || len(carry) == 0) {
			if len(skipWSBytes(carry)) > 0 {
				if cfg.strict {
					return abortErr(fmt.Errorf("%w: unclosed or trailing bytes at EOF", ErrSyntax))
				}
				totalSkip++
			} else if cfg.strict && inTopArray {
				return abortErr(fmt.Errorf("%w: unclosed or trailing bytes at EOF", ErrSyntax))
			}
			break
		}
		if eof {
			continue
		}

		nr, hitEOF, rerr := readUntilFullOrEOF(r, readScratch)
		if rerr != nil {
			return abortErr(rerr)
		}
		totalBytes += int64(nr)
		if nr > 0 {
			if cfg.maxMemory > 0 && len(carry) > 0 && int64(len(carry)+nr) > cfg.maxMemory {
				return abortErr(ErrLimitExceeded)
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
		cfg.stats.RecordsSkipped += totalSkip
	}
	if extAgg != nil {
		return nil
	}
	if wa != nil {
		return q.commitOrFinishReducer(qRedIdx, []*workerAgg{wa}, 1, w, cfg)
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
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}
	const batchSize = 4096
	numBatches := (len(recs) + batchSize - 1) / batchSize
	workers := min(cfg.workers, numBatches)
	redIdx := q.firstReducerIdx()

	if redIdx >= 0 {
		if q.stages[redIdx].kind == stageLimit {
			wa, shardBase, prevCP := cfg.acquireLimitAgg(&q.stages[redIdx])
			wa.beginShard(shardBase)
			var ec evalCtx
			var totalRead, totalSkip int64
			for _, raw := range recs {
				if err := cfg.ctx.Err(); err != nil {
					if cfg.sink == nil {
						wa.releaseAllMem()
					} else {
						cfg.rollbackLimitAgg(wa, prevCP)
					}
					return err
				}
				if wa.collectedCount() >= wa.st.limitN {
					break
				}
				if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
					if cfg.sink == nil {
						wa.releaseAllMem()
					} else {
						cfg.rollbackLimitAgg(wa, prevCP)
					}
					return ErrLimitExceeded
				}
				if err := q.processOneJSONRecord(raw, redIdx, &ec, cfg, nil, nil, wa); err != nil {
					if cfg.strict || !errors.Is(err, ErrSyntax) {
						if cfg.sink == nil {
							wa.releaseAllMem()
						} else {
							cfg.rollbackLimitAgg(wa, prevCP)
						}
						return err
					}
					totalSkip++
				} else {
					totalRead++
				}
			}
			if cfg.stats != nil {
				cfg.stats.RecordsRead += totalRead
				cfg.stats.RecordsSkipped += totalSkip
			}
			return q.commitOrFinishReducer(redIdx, []*workerAgg{wa}, 1, w, cfg)
		}

		if q.stages[redIdx].kind == stageAgg || q.stages[redIdx].kind == stageGroupBy {
			chunkAggs, rd, sk, aerr := runOrderedChunkAggList(&q.stages[redIdx], int64(numBatches), workers, cfg, func() (func(int64, *workerAgg) (int64, int64, error), func()) {
				var ec evalCtx
				return func(k int64, wa *workerAgg) (int64, int64, error) {
					var readCnt, skipCnt int64
					ferr := runFaultSafe(cfg.faultSafe, func() error {
						start := int(k) * batchSize
						end := min(len(recs), start+batchSize)
						for _, raw := range recs[start:end] {
							if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
								return ErrLimitExceeded
							}
							if err := q.processOneJSONRecord(raw, redIdx, &ec, cfg, nil, nil, wa); err != nil {
								if cfg.strict || !errors.Is(err, ErrSyntax) {
									return err
								}
								skipCnt++
							} else {
								readCnt++
							}
						}
						return nil
					})
					return readCnt, skipCnt, ferr
				}, func() {}
			})
			if aerr != nil {
				return aerr
			}
			if cfg.stats != nil {
				cfg.stats.RecordsRead += rd
				cfg.stats.RecordsSkipped += sk
			}
			return q.commitOrFinishReducer(redIdx, chunkAggs, int64(numBatches), w, cfg)
		}

		// O(workers) workerAggs instead of O(numBatches)!
		aggs, shardBase, _, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], workers)
		var nextBatch atomic.Int64
		var errs indexedErrTracker
		errs.init()
		var totalRead, totalSkip atomic.Int64
		var wg sync.WaitGroup
		for wIdx := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				wa := aggs[workerID]
				curBatch := int64(0)
				if ferr := runFaultSafe(cfg.faultSafe, func() error {
					var ec evalCtx
					for {
						bIdx := int(nextBatch.Add(1) - 1)
						curBatch = int64(bIdx)
						if bIdx >= numBatches || curBatch >= errs.minIdx.Load() {
							return nil
						}
						if err := cfg.ctx.Err(); err != nil {
							errs.record(curBatch, err)
							return nil
						}
						wa.beginShard(shardBase + curBatch)
						start := bIdx * batchSize
						end := min(len(recs), start+batchSize)
						var readCnt, skipCnt int64
						for _, raw := range recs[start:end] {
							if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
								errs.record(curBatch, ErrLimitExceeded)
								return nil
							}
							if err := q.processOneJSONRecord(raw, redIdx, &ec, cfg, nil, nil, wa); err != nil {
								if cfg.strict || !errors.Is(err, ErrSyntax) {
									errs.record(curBatch, err)
									return nil
								}
								skipCnt++
							} else {
								readCnt++
							}
						}
						totalRead.Add(readCnt)
						if skipCnt > 0 {
							totalSkip.Add(skipCnt)
						}
					}
				}); ferr != nil {
					errs.record(curBatch, ferr)
				}
			}(wIdx)
		}
		wg.Wait()
		if fErr := errs.err(); fErr != nil {
			rollbackAggs()
			return fErr
		}
		if err := cfg.ctx.Err(); err != nil {
			rollbackAggs()
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
			cfg.stats.RecordsSkipped += totalSkip.Load()
		}
		return q.commitOrFinishReducer(redIdx, aggs, int64(numBatches), w, cfg)
	}

	var ec evalCtx
	bufPtr, out := getOutBuf(cfg.maxMemory)
	defer func() { putOutBuf(bufPtr, out) }()
	flushLim := outFlushThreshold(cfg.maxMemory)

	var totalRead, totalSkip, totalEmitted int64
	for _, raw := range recs {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if err := q.processOneJSONRecord(raw, len(q.stages), &ec, cfg, &out, &totalEmitted, nil); err != nil {
			if cfg.strict || !errors.Is(err, ErrSyntax) {
				return err
			}
			totalSkip++
		} else {
			totalRead++
		}
		if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if len(out) >= flushLim {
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
		cfg.stats.RecordsSkipped += totalSkip
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

type chunkResult struct {
	idx      int64
	bufPtr   *[]byte
	read     int64
	skipped  int64
	emitted  int64
	startOff int64
	endOff   int64
	err      error
}

func (q *Query) finishMultiLineTailBytes(tail []byte, w io.Writer, cfg *execConfig, prevRead, prevSkip, prevEmitted int64) error {
	if cfg.stats != nil {
		cfg.stats.RecordsRead += prevRead
		cfg.stats.RecordsSkipped += prevSkip
		cfg.stats.RecordsEmitted += prevEmitted
	}
	if len(tail) == 0 {
		return nil
	}
	recs, skipped, err := sliceMultiLineJSONValues(tail, cfg.strict)
	if err != nil {
		return err
	}
	tailCfg := *cfg
	var tailStats Stats
	if cfg.stats != nil {
		tailCfg.stats = &tailStats
	}
	if err := q.execRecordSlices(recs, w, &tailCfg); err != nil {
		return err
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += tailStats.RecordsRead
		cfg.stats.RecordsSkipped += skipped + tailStats.RecordsSkipped
		cfg.stats.RecordsEmitted += tailStats.RecordsEmitted
	}
	return nil
}

func (q *Query) execJSONShards(fullData []byte, shards [][]byte, w io.Writer, cfg *execConfig) error {
	shardOffs := make([]int, len(shards))
	curOff := 0
	for i, sh := range shards {
		shardOffs[i] = curOff
		curOff += len(sh)
	}
	restartAllMultiLine := func() error {
		recs, skipped, err := sliceMultiLineJSONValues(fullData, cfg.strict)
		if err != nil {
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsSkipped += skipped
		}
		return q.execRecordSlices(recs, w, cfg)
	}

	redIdx := q.firstReducerIdx()

	if redIdx >= 0 && q.stages[redIdx].kind == stageLimit {
		wa, shardBase, prevCP := cfg.acquireLimitAgg(&q.stages[redIdx])
		var ec evalCtx
		var totalRead, totalSkip int64
		for sIdx, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				if cfg.sink == nil {
					wa.releaseAllMem()
				}
				return err
			}
			if wa.collectedCount() >= wa.st.limitN {
				break
			}
			wa.beginShard(shardBase + int64(sIdx))
			rd, sk, _, err := q.processJSONLShard(sh, fullData[shardOffs[sIdx]:], true, redIdx, &ec, cfg, nil, wa)
			totalRead += rd
			totalSkip += sk
			if err != nil {
				var mlErr *multiLineJSONError
				if errors.As(err, &mlErr) {
					cfg.rollbackLimitAgg(wa, prevCP)
					return restartAllMultiLine()
				}
				if cfg.sink == nil {
					wa.releaseAllMem()
				}
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsSkipped += totalSkip
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{wa}, int64(len(shards)), w, cfg)
	}

	if redIdx >= 0 && (q.stages[redIdx].kind == stageAgg || q.stages[redIdx].kind == stageGroupBy) {
		workers := min(cfg.workers, len(shards))
		chunkAggs, rd, sk, aerr := runOrderedChunkAggList(&q.stages[redIdx], int64(len(shards)), workers, cfg, func() (func(int64, *workerAgg) (int64, int64, error), func()) {
			ec := getEvalCtx()
			return func(k int64, wa *workerAgg) (int64, int64, error) {
				sIdx := int(k)
				var rCnt, sCnt int64
				ferr := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rCnt, sCnt, _, e = q.processJSONLShard(shards[sIdx], fullData[shardOffs[sIdx]:], true, redIdx, ec, cfg, nil, wa)
					return e
				})
				return rCnt, sCnt, ferr
			}, func() { putEvalCtx(ec) }
		})
		if aerr != nil {
			var mlErr *multiLineJSONError
			if errors.As(aerr, &mlErr) {
				return restartAllMultiLine()
			}
			return aerr
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += rd
			cfg.stats.RecordsSkipped += sk
		}
		return q.commitOrFinishReducer(redIdx, chunkAggs, int64(len(shards)), w, cfg)
	}

	if cfg.workers == 1 || len(shards) == 1 {
		if redIdx >= 0 {
			aggs, shardBase, _, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], 1)
			wa := aggs[0]
			var ec evalCtx
			var totalRead, totalSkip int64
			for sIdx, sh := range shards {
				if err := cfg.ctx.Err(); err != nil {
					rollbackAggs()
					return err
				}
				wa.beginShard(shardBase + int64(sIdx))
				rd, sk, _, err := q.processJSONLShard(sh, fullData[shardOffs[sIdx]:], true, redIdx, &ec, cfg, nil, wa)
				if err != nil {
					rollbackAggs()
					var mlErr *multiLineJSONError
					if errors.As(err, &mlErr) {
						return restartAllMultiLine()
					}
					return err
				}
				totalRead += rd
				totalSkip += sk
			}
			if cfg.stats != nil {
				cfg.stats.RecordsRead += totalRead
				cfg.stats.RecordsSkipped += totalSkip
			}
			return q.commitOrFinishReducer(redIdx, aggs, int64(len(shards)), w, cfg)
		}

		bufPtr, out := getOutBuf(cfg.maxMemory)
		defer func() { putOutBuf(bufPtr, out) }()
		var ec evalCtx
		var totalRead, totalSkip, totalEmitted int64
		for sIdx, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			rd, sk, em, err := q.processJSONLShard(sh, fullData[shardOffs[sIdx]:], true, len(q.stages), &ec, cfg, &out, nil)
			if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			var mlErr *multiLineJSONError
			if errors.As(err, &mlErr) {
				totalRead += rd
				totalSkip += sk
				totalEmitted += em
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						return werr
					}
					out = out[:0]
				}
				return q.finishMultiLineTailBytes(fullData[shardOffs[sIdx]+mlErr.relOff:], w, cfg, totalRead, totalSkip, totalEmitted)
			}
			if err != nil {
				return err
			}
			totalRead += rd
			totalSkip += sk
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
			cfg.stats.RecordsSkipped += totalSkip
			cfg.stats.RecordsEmitted += totalEmitted
		}
		return nil
	}

	workers := min(cfg.workers, len(shards))

	// Parallel lock-free Reducer / GroupBy / SortBy / Reverse path using O(workers) workerAggs!
	if redIdx >= 0 {
		aggs, shardBase, _, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], workers)
		var nextShard atomic.Int64
		var errs indexedErrTracker
		errs.init()
		var totalRead, totalSkip atomic.Int64
		var wg sync.WaitGroup
		for wIdx := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				wa := aggs[workerID]
				curShard := int64(0)
				if ferr := runFaultSafe(cfg.faultSafe, func() error {
					ec := getEvalCtx()
					defer putEvalCtx(ec)
					for {
						sIdx := int(nextShard.Add(1) - 1)
						curShard = int64(sIdx)
						if sIdx >= len(shards) || curShard >= errs.minIdx.Load() {
							return nil
						}
						if err := cfg.ctx.Err(); err != nil {
							errs.record(curShard, err)
							return nil
						}
						wa.beginShard(shardBase + curShard)
						rd, sk, _, err := q.processJSONLShard(shards[sIdx], fullData[shardOffs[sIdx]:], true, redIdx, ec, cfg, nil, wa)
						if err != nil {
							errs.record(curShard, err)
							return nil
						}
						totalRead.Add(rd)
						if sk > 0 {
							totalSkip.Add(sk)
						}
					}
				}); ferr != nil {
					errs.record(curShard, ferr)
				}
			}(wIdx)
		}
		wg.Wait()
		if fErr := errs.err(); fErr != nil {
			rollbackAggs()
			var mlErr *multiLineJSONError
			if errors.As(fErr, &mlErr) {
				return restartAllMultiLine()
			}
			return fErr
		}
		if err := cfg.ctx.Err(); err != nil {
			rollbackAggs()
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
			cfg.stats.RecordsSkipped += totalSkip.Load()
		}
		return q.commitOrFinishReducer(redIdx, aggs, int64(len(shards)), w, cfg)
	}

	window := workers * 2
	if cfg.maxMemory > 0 {
		maxWin := int(max(int64(1), min(int64(window), cfg.maxMemory/int64(outBufPoolCap))))
		window = maxWin
		workers = min(workers, window)
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextShard atomic.Int64
	var stopAfterShard atomic.Int64
	stopAfterShard.Store(math.MaxInt64)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ec := getEvalCtx()
			defer putEvalCtx(ec)
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				sIdx := int(nextShard.Add(1) - 1)
				if sIdx >= len(shards) || int64(sIdx) > stopAfterShard.Load() {
					<-sem
					return
				}
				bp, buf := getOutBuf(cfg.maxMemory)
				var rd, sk, em int64
				err := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rd, sk, em, e = q.processJSONLShard(shards[sIdx], fullData[shardOffs[sIdx]:], true, len(q.stages), ec, cfg, &buf, nil)
					return e
				})
				if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory {
					err = ErrLimitExceeded
				}
				*bp = buf
				select {
				case resCh <- chunkResult{idx: int64(sIdx), bufPtr: bp, read: rd, skipped: sk, emitted: em, err: err}:
				case <-ctx.Done():
					putOutBuf(bp, buf)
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

	pending := make(map[int64]chunkResult, window)
	expect := int64(0)
	var totalRead, totalSkip, totalEmitted int64
	var retErr error
	errChunk := int64(math.MaxInt64)
	fallbackChunk := int64(math.MaxInt64)
	fallbackRelOff := 0

	for r := range resCh {
		var mlErr *multiLineJSONError
		if errors.As(r.err, &mlErr) {
			if r.idx < fallbackChunk {
				fallbackChunk = r.idx
				fallbackRelOff = mlErr.relOff
				atomicMinInt64(&stopAfterShard, r.idx)
			}
		} else if r.err != nil {
			if r.idx < errChunk {
				errChunk = r.idx
				retErr = r.err
				atomicMinInt64(&stopAfterShard, r.idx)
			}
		}
		pending[r.idx] = r
		for {
			stopAt := min(errChunk, fallbackChunk)
			if expect == stopAt && errChunk <= fallbackChunk {
				cancel()
				break
			}
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			out := *cur.bufPtr
			if cur.idx < stopAt || (fallbackChunk < errChunk && cur.idx == fallbackChunk) {
				totalRead += cur.read
				totalSkip += cur.skipped
				totalEmitted += cur.emitted
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						errChunk = cur.idx
						retErr = werr
						cancel()
					}
				}
			}
			putOutBuf(cur.bufPtr, out)
			<-sem
			if cur.idx >= stopAt {
				cancel()
				break
			}
		}
	}
	for _, rem := range pending {
		putOutBuf(rem.bufPtr, *rem.bufPtr)
	}
	if retErr == nil && fallbackChunk == math.MaxInt64 {
		retErr = cfg.ctx.Err()
	}
	if retErr != nil && errChunk <= fallbackChunk {
		return retErr
	}
	if fallbackChunk < math.MaxInt64 {
		return q.finishMultiLineTailBytes(fullData[shardOffs[int(fallbackChunk)]+fallbackRelOff:], w, cfg, totalRead, totalSkip, totalEmitted)
	}
	if cfg.stats != nil {
		cfg.stats.RecordsRead += totalRead
		cfg.stats.RecordsSkipped += totalSkip
		cfg.stats.RecordsEmitted += totalEmitted
	}
	return nil
}

func (q *Query) processJSONLShard(shard, fullFromShardStart []byte, fullAtEOF bool, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, wa *workerAgg) (readCnt, skipCnt, emitCnt int64, err error) {
	isLimit := wa != nil && wa.st.kind == stageLimit
	off := 0
	n := len(shard)
	for off < n {
		if isLimit && wa.collectedCount() >= wa.st.limitN {
			return readCnt, skipCnt, emitCnt, nil
		}
		lineStart := off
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
			return readCnt, skipCnt, emitCnt, ErrLimitExceeded
		}

		for pos < len(line) {
			if isLimit && wa.collectedCount() >= wa.st.limitN {
				return readCnt, skipCnt, emitCnt, nil
			}
			endRec, errRec := q.processLineJSONValueAt(line[pos:], true, stopStage, ec, cfg, out, &emitCnt, wa)
			if errRec != nil {
				if errRec == ErrLimitExceeded {
					return readCnt, skipCnt, emitCnt, errRec
				}
				if cfg.format == FormatAuto && (line[pos] == '{' || line[pos] == '[') && probeMultiLineJSON(fullFromShardStart[lineStart+pos:], fullAtEOF) {
					return readCnt, skipCnt, emitCnt, &multiLineJSONError{relOff: lineStart + pos}
				}
				if cfg.strict {
					return readCnt, skipCnt, emitCnt, errRec
				}
				skipCnt++
				break
			}
			readCnt++
			pos += endRec
			pos = skipHorizontalWS(line, pos)
		}
	}
	return readCnt, skipCnt, emitCnt, nil
}

// extractRootSlots scans and validates top-level key/value pairs of a JSON object starting at rec[0] == '{'
// using ec.rootSeenMask (zero O(K) clearing) in a single RFC-8259 pass.
func (q *Query) extractRootSlots(rec []byte, ec *evalCtx) (endPos int, aborted, ok bool) {
	ec.rootSeenMask = 0
	if len(rec) == 0 || rec[0] != '{' {
		return 0, false, false
	}
	pos := 1
	if pos < len(rec) && rec[pos] <= ' ' {
		pos = skipWS(rec, pos)
	}
	if pos < len(rec) && rec[pos] == '}' {
		ec.hasRootSlots = true
		if q.hasLeadSel {
			if !evalBool(q.stages[0].expr, Value{kind: KindObject, raw: rec[:pos+1]}, ec) {
				return pos + 1, true, true
			}
		}
		return pos + 1, false, true
	}

	n := len(rec)
	for pos < n {
		if rec[pos] != '"' {
			return pos, false, false
		}
		var kInner []byte
		var kEsc bool
		{
			start := pos + 1
			i := start
			doneK := false
			for i+8 <= n {
				w := binary.LittleEndian.Uint64(rec[i:])
				m := swarNeedEscapeMask(w) | (w & swarHi80)
				if m == 0 {
					i += 8
					continue
				}
				idx := i + (bits.TrailingZeros64(m) >> 3)
				if rec[idx] == '"' {
					kInner = rec[start:idx]
					pos = idx + 1
					doneK = true
				}
				break
			}
			if !doneK {
				var nxt int
				var okK bool
				kInner, kEsc, nxt, okK = scanValidStringSlow(rec, pos)
				if !okK {
					return pos, false, false
				}
				pos = nxt
			}
		}
		if pos < n && rec[pos] <= ' ' {
			pos = skipWS(rec, pos)
		}
		if pos >= n || rec[pos] != ':' {
			return pos, false, false
		}
		pos++
		if pos < n && rec[pos] <= ' ' {
			pos = skipWS(rec, pos)
		}
		if pos >= n {
			return pos, false, false
		}

		slot := q.lookupRootSlot(kInner, kEsc)
		var endV int
		var okV bool
		if slot >= 0 {
			slotBit := uint64(1) << uint(slot)
			var v Value
			switch rec[pos] {
			case '"':
				start := pos + 1
				i := start
				doneS := false
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(rec[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if rec[idx] == '"' {
						v = Value{kind: KindString, raw: rec[start:idx]}
						endV, okV = idx+1, true
						doneS = true
					}
					break
				}
				if !doneS {
					sInner, sEsc, sEnd, okS := scanValidStringSlow(rec, pos)
					if !okS {
						return pos, false, false
					}
					v = Value{kind: KindString, raw: sInner, hasEsc: sEsc}
					endV, okV = sEnd, true
				}
			case '{':
				endV, okV = validateValueSpan(rec, pos)
				if !okV {
					return pos, false, false
				}
				v = Value{kind: KindObject, raw: rec[pos:endV]}
			case '[':
				endV, okV = validateValueSpan(rec, pos)
				if !okV {
					return pos, false, false
				}
				v = Value{kind: KindArray, raw: rec[pos:endV]}
			default:
				v, _, endV, okV = parseAtLazyComposite(rec, pos)
				if !okV {
					return pos, false, false
				}
			}
			ec.rootSlots[slot] = v
			ec.rootSeenMask |= slotBit
		} else {
			switch rec[pos] {
			case '"':
				i := pos + 1
				for i+8 <= n {
					w := binary.LittleEndian.Uint64(rec[i:])
					m := swarNeedEscapeMask(w) | (w & swarHi80)
					if m == 0 {
						i += 8
						continue
					}
					idx := i + (bits.TrailingZeros64(m) >> 3)
					if rec[idx] == '"' {
						endV, okV = idx+1, true
					}
					break
				}
				if !okV {
					_, _, endV, okV = scanValidStringSlow(rec, pos)
				}
			case '{', '[':
				endV, okV = validateValueSpan(rec, pos)
			case 't':
				if pos+4 <= n && string(rec[pos:pos+4]) == "true" && isJSONTerm(rec, pos+4) {
					endV, okV = pos+4, true
				}
			case 'f':
				if pos+5 <= n && string(rec[pos:pos+5]) == "false" && isJSONTerm(rec, pos+5) {
					endV, okV = pos+5, true
				}
			case 'n':
				if pos+4 <= n && string(rec[pos:pos+4]) == "null" && isJSONTerm(rec, pos+4) {
					endV, okV = pos+4, true
				}
			default:
				endV, okV = scanJSONNumberEnd(rec, pos)
			}
			if !okV {
				return pos, false, false
			}
		}

		pos = endV
		if pos < len(rec) && rec[pos] <= ' ' {
			pos = skipWS(rec, pos)
		}
		if pos >= len(rec) {
			return pos, false, false
		}
		if rec[pos] == '}' {
			endObj := pos + 1
			ec.hasRootSlots = true
			if q.hasLeadSel {
				if !evalBool(q.stages[0].expr, Value{kind: KindObject, raw: rec[:endObj]}, ec) {
					return endObj, true, true
				}
			}
			return endObj, false, true
		}
		if rec[pos] != ',' {
			return pos, false, false
		}
		pos++
		if pos < len(rec) && rec[pos] <= ' ' {
			pos = skipWS(rec, pos)
		}
	}
	return len(rec), false, false
}

func (q *Query) processLineJSONValueAt(buf []byte, checkLineTail bool, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) (int, error) {
	ec.scratch = ec.scratch[:0]
	ec.csvCols = nil
	ec.csvSlotCols = nil
	ec.csvHeaderIdx = nil
	ec.hasRootSlots = false

	if len(buf) > 0 && buf[0] == '{' && len(q.rootKeys) > 0 {
		endObj, aborted, ok := q.extractRootSlots(buf, ec)
		if !ok {
			return 0, fmt.Errorf("%w: malformed JSON object", ErrSyntax)
		}
		if checkLineTail {
			if nextPos := skipHorizontalWS(buf, endObj); nextPos < len(buf) && !lineRemainderValidJSONValues(buf[nextPos:], true) {
				return 0, fmt.Errorf("%w: invalid trailing bytes on JSONL line", ErrSyntax)
			}
		} else if skipWS(buf, endObj) != len(buf) {
			return 0, fmt.Errorf("%w: trailing characters after JSON value", ErrSyntax)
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
	if val.kind == KindString {
		if !validStringValue(val) {
			return 0, fmt.Errorf("%w: invalid JSON string escape or control character", ErrSyntax)
		}
	}
	if checkLineTail {
		if nextPos := skipHorizontalWS(buf, endV); nextPos < len(buf) && !lineRemainderValidJSONValues(buf[nextPos:], true) {
			return 0, fmt.Errorf("%w: invalid trailing bytes on JSONL line", ErrSyntax)
		}
	} else if skipWS(buf, endV) != len(buf) {
		return 0, fmt.Errorf("%w: trailing characters after JSON value", ErrSyntax)
	}
	return endV, q.evalStagesBounded(0, stopStage, val, ec, cfg, out, emitCnt, wa)
}

func (q *Query) processOneJSONRecord(rec []byte, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	_, err := q.processLineJSONValueAt(rec, false, stopStage, ec, cfg, out, emitCnt, wa)
	return err
}

// --- SIMD CSV / TSV Tabular Engine ---

type tabularColPlan struct {
	slotCols     [64]int32
	maxCol       int
	filterMaxCol int
	usedColMask  uint64
}

func (q *Query) bindCSVColumns(headerMap map[string]int) tabularColPlan {
	var plan tabularColPlan
	for i := range len(q.rootKeys) {
		if headerMap != nil {
			if idx, ok := headerMap[q.rootKeys[i]]; ok {
				plan.slotCols[i] = int32(idx)
			} else {
				plan.slotCols[i] = -1
			}
		} else {
			plan.slotCols[i] = -1
		}
	}
	if q.csvNeedsRoot || q.hasUnboundRootKey {
		plan.maxCol = math.MaxInt
		plan.filterMaxCol = -1
		plan.usedColMask = ^uint64(0)
		return plan
	}
	maxCol := q.maxDollarCol
	var usedMask uint64
	if q.maxDollarCol >= 63 {
		usedMask = ^uint64(0)
	} else if q.maxDollarCol >= 0 {
		usedMask = (uint64(1) << uint(q.maxDollarCol+1)) - 1
	}
	for i := range len(q.rootKeys) {
		c := int(plan.slotCols[i])
		if c > maxCol {
			maxCol = c
		}
		if c >= 64 {
			usedMask = ^uint64(0)
		} else if c >= 0 {
			usedMask |= uint64(1) << uint(c)
		}
	}
	plan.maxCol = maxCol
	plan.filterMaxCol = -1
	plan.usedColMask = usedMask
	if q.hasLeadSel && maxCol >= 0 && maxCol < 64 {
		fMax := -1
		fm := q.filterSlot
		for fm != 0 {
			s := bits.TrailingZeros64(fm)
			fm &^= uint64(1) << uint(s)
			if c := int(plan.slotCols[s]); c > fMax {
				fMax = c
			}
		}
		if fMax >= 0 && fMax < maxCol {
			plan.filterMaxCol = fMax
		}
	}
	return plan
}

func (q *Query) execTabularBytes(data []byte, delim byte, rfcQuotes bool, w io.Writer, cfg *execConfig) error {
	if len(data) == 0 {
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}
	var headerMap map[string]int
	var headerNames []string
	body := data

	if cfg.csvHeader {
		firstRow, rest, headerClosed := splitFirstTabularRowState(data, delim, rfcQuotes)
		if cfg.maxMemory > 0 && int64(len(firstRow)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if cfg.strict && rfcQuotes && (!headerClosed || !validateStrictCSVRow(firstRow, delim)) {
			return fmt.Errorf("%w: malformed CSV header row", ErrSyntax)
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
		if q.hasAgg && cfg.sink == nil {
			return q.execEmptyAgg(w, cfg)
		}
		return nil
	}

	slotPlan := q.bindCSVColumns(headerMap)
	target := adaptiveShardTarget(len(body), cfg.workers, defaultChunkSize)
	absorbTail := false
	if q.hasOrderSensitiveAgg() {
		target = aggChunkSize
		absorbTail = true
	}
	if cfg.maxMemory > 0 {
		target = min(target, int(max(int64(4096), cfg.maxMemory/4)))
	}
	shards := cutTabularShardsSIMDOpt(body, delim, rfcQuotes, target, absorbTail)
	redIdx := q.firstReducerIdx()

	if redIdx >= 0 && q.stages[redIdx].kind == stageLimit {
		wa, shardBase, prevCP := cfg.acquireLimitAgg(&q.stages[redIdx])
		var ec evalCtx
		var colBuf []Value
		var totalRead int64
		for sIdx, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				if cfg.sink == nil {
					wa.releaseAllMem()
				} else {
					cfg.rollbackLimitAgg(wa, prevCP)
				}
				return err
			}
			if wa.collectedCount() >= wa.st.limitN {
				break
			}
			wa.beginShard(shardBase + int64(sIdx))
			rd, _, err := q.processTabularShard(sh, delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, &ec, &colBuf, cfg, nil, wa)
			totalRead += rd
			if err != nil {
				if cfg.sink == nil {
					wa.releaseAllMem()
				} else {
					cfg.rollbackLimitAgg(wa, prevCP)
				}
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{wa}, int64(len(shards)), w, cfg)
	}

	workers := min(cfg.workers, len(shards))

	if redIdx >= 0 && (q.stages[redIdx].kind == stageAgg || q.stages[redIdx].kind == stageGroupBy) {
		chunkAggs, rd, _, aerr := runOrderedChunkAggList(&q.stages[redIdx], int64(len(shards)), workers, cfg, func() (func(int64, *workerAgg) (int64, int64, error), func()) {
			ec := getEvalCtx()
			var colBuf []Value
			return func(k int64, wa *workerAgg) (int64, int64, error) {
				sIdx := int(k)
				var rCnt int64
				ferr := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rCnt, _, e = q.processTabularShard(shards[sIdx], delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, ec, &colBuf, cfg, nil, wa)
					return e
				})
				return rCnt, 0, ferr
			}, func() { putEvalCtx(ec) }
		})
		if aerr != nil {
			return aerr
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += rd
		}
		return q.commitOrFinishReducer(redIdx, chunkAggs, int64(len(shards)), w, cfg)
	}

	if redIdx >= 0 {
		aggs, shardBase, _, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], workers)
		var nextShard atomic.Int64
		var errs indexedErrTracker
		errs.init()
		var totalRead atomic.Int64
		var wg sync.WaitGroup
		for wIdx := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				wa := aggs[workerID]
				curShard := int64(0)
				if ferr := runFaultSafe(cfg.faultSafe, func() error {
					ec := getEvalCtx()
					defer putEvalCtx(ec)
					var colBuf []Value
					for {
						sIdx := int(nextShard.Add(1) - 1)
						curShard = int64(sIdx)
						if sIdx >= len(shards) || curShard >= errs.minIdx.Load() {
							return nil
						}
						if err := cfg.ctx.Err(); err != nil {
							errs.record(curShard, err)
							return nil
						}
						wa.beginShard(shardBase + curShard)
						rd, _, err := q.processTabularShard(shards[sIdx], delim, rfcQuotes, headerMap, headerNames, &slotPlan, redIdx, ec, &colBuf, cfg, nil, wa)
						if err != nil {
							errs.record(curShard, err)
							return nil
						}
						totalRead.Add(rd)
					}
				}); ferr != nil {
					errs.record(curShard, ferr)
				}
			}(wIdx)
		}
		wg.Wait()
		if fErr := errs.err(); fErr != nil {
			rollbackAggs()
			return fErr
		}
		if err := cfg.ctx.Err(); err != nil {
			rollbackAggs()
			return err
		}
		if cfg.stats != nil {
			cfg.stats.RecordsRead += totalRead.Load()
		}
		return q.commitOrFinishReducer(redIdx, aggs, int64(len(shards)), w, cfg)
	}

	if workers == 1 {
		bufPtr, out := getOutBuf(cfg.maxMemory)
		defer func() { putOutBuf(bufPtr, out) }()
		ec := getEvalCtx()
		defer putEvalCtx(ec)
		var colBuf []Value
		var totalRead, totalEmitted int64
		for _, sh := range shards {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			rd, em, err := q.processTabularShard(sh, delim, rfcQuotes, headerMap, headerNames, &slotPlan, len(q.stages), ec, &colBuf, cfg, &out, nil)
			if err != nil {
				return err
			}
			if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
				return ErrLimitExceeded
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
		maxWin := int(max(int64(1), min(int64(window), cfg.maxMemory/int64(outBufPoolCap))))
		window = maxWin
		workers = min(workers, window)
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextShard atomic.Int64
	var stopAfterShard atomic.Int64
	stopAfterShard.Store(math.MaxInt64)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ec := getEvalCtx()
			defer putEvalCtx(ec)
			var colBuf []Value
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				sIdx := int(nextShard.Add(1) - 1)
				if sIdx >= len(shards) || int64(sIdx) > stopAfterShard.Load() {
					<-sem
					return
				}
				bp, buf := getOutBuf(cfg.maxMemory)
				var rd, em int64
				err := runFaultSafe(cfg.faultSafe, func() error {
					var e error
					rd, em, e = q.processTabularShard(shards[sIdx], delim, rfcQuotes, headerMap, headerNames, &slotPlan, len(q.stages), ec, &colBuf, cfg, &buf, nil)
					return e
				})
				if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory && err == nil {
					err = ErrLimitExceeded
				}
				*bp = buf
				select {
				case resCh <- chunkResult{idx: int64(sIdx), bufPtr: bp, read: rd, emitted: em, err: err}:
				case <-ctx.Done():
					putOutBuf(bp, buf)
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

	pending := make(map[int64]chunkResult, window)
	expect := int64(0)
	var totalRead, totalEmitted int64
	var retErr error
	errChunk := int64(math.MaxInt64)
	for r := range resCh {
		if r.err != nil && r.idx < errChunk {
			errChunk = r.idx
			retErr = r.err
			atomicMinInt64(&stopAfterShard, r.idx)
		}
		pending[r.idx] = r
		for {
			if expect == errChunk {
				cancel()
				break
			}
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			out := *cur.bufPtr
			if cur.idx < errChunk {
				totalRead += cur.read
				totalEmitted += cur.emitted
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						errChunk = cur.idx
						retErr = werr
						cancel()
					}
				}
			}
			putOutBuf(cur.bufPtr, out)
			<-sem
			if cur.idx >= errChunk {
				cancel()
				break
			}
		}
	}
	for _, rem := range pending {
		putOutBuf(rem.bufPtr, *rem.bufPtr)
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
	row, rest, _ = splitFirstTabularRowState(data, delim, rfcQuotes)
	return row, rest
}

func splitFirstTabularRowState(data []byte, delim byte, rfcQuotes bool) (row, rest []byte, closed bool) {
	if !rfcQuotes {
		nl := bytes.IndexByte(data, '\n')
		if nl < 0 {
			return bytes.TrimRight(data, "\r"), nil, true
		}
		return bytes.TrimRight(data[:nl], "\r"), data[nl+1:], true
	}
	var st simd.ScanState
	i := 0
	n := len(data)
	for i+64 <= n {
		blk := data[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVMasks(blk, cm, delim, &st)
		if nls != 0 {
			pos := i + bits.TrailingZeros64(nls)
			return bytes.TrimRight(data[:pos], "\r"), data[pos+1:], true
		}
		i += 64
	}
	if i < n {
		tail := data[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		_, _, nls := simd.ResolveCSVMasks(tail, cm, delim, &st)
		if nls != 0 {
			pos := i + bits.TrailingZeros64(nls)
			return bytes.TrimRight(data[:pos], "\r"), data[pos+1:], true
		}
	}
	return bytes.TrimRight(data, "\r"), nil, st.PrevInString == 0
}

// cutTabularShardsSIMD partitions CSV/TSV bytes into ~targetChunk shards at unquoted record boundaries,
// leaping across quote-free spans at memory bandwidth via bytes.IndexByte(data[i:], '"').
func cutTabularShardsSIMD(data []byte, delim byte, rfcQuotes bool, targetChunk int) [][]byte {
	return cutTabularShardsSIMDOpt(data, delim, rfcQuotes, targetChunk, false)
}

func cutTabularShardsSIMDOpt(data []byte, delim byte, rfcQuotes bool, targetChunk int, absorbTailSliver bool) [][]byte {
	tailLimit := targetChunk
	if absorbTailSliver {
		tailLimit = targetChunk + targetChunk/4
	}
	if len(data) <= tailLimit {
		return [][]byte{data}
	}
	if !rfcQuotes {
		return cutNewlineShardsOpt(data, targetChunk, absorbTailSliver)
	}
	shards := make([][]byte, 0, len(data)/targetChunk+2)
	var st simd.ScanState
	start := 0
	i := 0
	n := len(data)

	for i < n {
		if n-start <= tailLimit {
			break
		}
		// Quote-free leap when outside quotes: skip directly across unquoted spans!
		if st.PrevInString == 0 {
			qRel := bytes.IndexByte(data[i:], '"')
			if qRel < 0 {
				// Zero quotes remain in data[i:]: every '\n' from here to EOF is unquoted!
				for n-start > tailLimit {
					seek := max(i, start+targetChunk)
					if seek >= n {
						break
					}
					nl := bytes.IndexByte(data[seek:], '\n')
					if nl < 0 {
						break
					}
					cutEnd := seek + nl + 1
					shards = append(shards, data[start:cutEnd])
					start = cutEnd
					i = cutEnd
				}
				break
			}
			qPos := i + qRel
			// Cut any full targetChunk shards sitting strictly inside the quote-free prefix [i, qPos):
			cutAny := false
			for start+targetChunk < qPos {
				seek := max(i, start+targetChunk)
				nl := bytes.IndexByte(data[seek:qPos], '\n')
				if nl < 0 {
					break
				}
				cutEnd := seek + nl + 1
				shards = append(shards, data[start:cutEnd])
				start = cutEnd
				i = cutEnd
				st = simd.ScanState{}
				cutAny = true
			}
			if cutAny {
				continue
			}
			// Advance i right up to qPos, reconstructing exact cell-start state from the last non-'\r' byte before '"':
			if qPos > i {
				st = advanceScanStateQuoteFree(data, i, qPos, delim, st)
				i = qPos
			}
		}

		if i+64 > n {
			break
		}
		blk := data[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVMasks(blk, cm, delim, &st)
		if nls != 0 && (i+64-start) >= targetChunk {
			pos := i + bits.TrailingZeros64(nls)
			shards = append(shards, data[start:pos+1])
			start = pos + 1
			st = simd.ScanState{}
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

func advanceScanStateQuoteFree(data []byte, from, to int, delim byte, prev simd.ScanState) simd.ScanState {
	// data[from:to] contains zero '"' bytes and to > from, so PrevInString=0 and pendingQuote=false.
	var next simd.ScanState
	next.NotCellStart = prev.NotCellStart
	for k := to - 1; k >= from; k-- {
		c := data[k]
		if c == '\r' {
			continue
		}
		next.NotCellStart = !(c == delim || c == '\n')
		break
	}
	return next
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
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, delims, _ := simd.ResolveCSVMasks(blk, cm, delim, &st)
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
		cm := simd.ClassifyCSVTail(tail, delim)
		_, delims, _ := simd.ResolveCSVMasks(tail, cm, delim, &st)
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

func validateStrictCSVCell(raw []byte) bool {
	if len(raw) == 0 {
		return true
	}
	if raw[0] != '"' {
		return bytes.IndexByte(raw, '"') < 0
	}
	if len(raw) < 2 || raw[len(raw)-1] != '"' {
		return false
	}
	inner := raw[1 : len(raw)-1]
	for i := 0; i < len(inner); i++ {
		if inner[i] == '"' {
			if i+1 >= len(inner) || inner[i+1] != '"' {
				return false
			}
			i++
		}
	}
	return true
}

func validateStrictCSVRow(row []byte, delim byte) bool {
	if len(row) == 0 || bytes.IndexByte(row, '"') < 0 {
		return true
	}
	var st simd.ScanState
	n := len(row)
	cellStart := 0
	i := 0
	for i+64 <= n {
		blk := row[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, delims, _ := simd.ResolveCSVMasks(blk, cm, delim, &st)
		for delims != 0 {
			bit := bits.TrailingZeros64(delims)
			dPos := i + bit
			if !validateStrictCSVCell(row[cellStart:dPos]) {
				return false
			}
			cellStart = dPos + 1
			delims &^= uint64(1) << uint(bit)
		}
		i += 64
	}
	if i < n {
		tail := row[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		_, delims, _ := simd.ResolveCSVMasks(tail, cm, delim, &st)
		for delims != 0 {
			bit := bits.TrailingZeros64(delims)
			dPos := i + bit
			if !validateStrictCSVCell(row[cellStart:dPos]) {
				return false
			}
			cellStart = dPos + 1
			delims &^= uint64(1) << uint(bit)
		}
	}
	return st.PrevInString == 0 && validateStrictCSVCell(row[cellStart:])
}

func resolveTabularNumberSlow(v Value) Value {
	b := v.raw
	n := len(b)
	c0 := b[0]
	if n <= 15 && c0 >= '1' && c0 <= '9' {
		mant := uint64(c0 - '0')
		i := 1
		for i < n && uint(b[i]-'0') <= 9 {
			mant = mant*10 + uint64(b[i]-'0')
			i++
		}
		if i == n {
			return Value{kind: KindNumber, raw: b, num: float64(mant), hasNum: true, isCSV: true}
		}
		if b[i] == '.' && i+1 < n && uint(b[i+1]-'0') <= 9 {
			i++
			frac := 0
			for i < n && uint(b[i]-'0') <= 9 {
				mant = mant*10 + uint64(b[i]-'0')
				frac++
				i++
			}
			if i == n {
				return Value{kind: KindNumber, raw: b, num: float64(mant) / pow10Table22[frac], hasNum: true, isCSV: true}
			}
		}
	} else if c0 == '0' {
		if n == 1 {
			return Value{kind: KindNumber, raw: b, num: 0, hasNum: true, isCSV: true}
		}
		if b[1] != '.' && b[1] != 'e' && b[1] != 'E' {
			return v
		}
	}
	if end, ok := scanJSONNumberEnd(b, 0); ok && end == n {
		if n <= 15 {
			if f, okF := parseFastFloat(b); okF {
				return Value{kind: KindNumber, raw: b, num: f, hasNum: true, isCSV: true}
			}
		}
		return Value{kind: KindNumber, raw: b}
	}
	return v
}

func resolveTabularCell(v Value) Value {
	if !v.hasEsc && len(v.raw) > 0 && (uint(v.raw[0]-'0') <= 9 || v.raw[0] == '-') {
		return resolveTabularNumberSlow(v)
	}
	return v
}

func makeCSVCellValue(raw []byte) Value {
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' {
		inner := raw[1 : len(raw)-1]
		hasEsc := bytes.IndexByte(inner, '"') >= 0
		return Value{kind: KindString, raw: inner, hasEsc: hasEsc, isCSV: true}
	}
	return Value{kind: KindString, raw: raw, isCSV: true}
}

func (q *Query) processTabularShard(shard []byte, delim byte, rfcQuotes bool, headerMap map[string]int, headerNames []string, plan *tabularColPlan, stopStage int, ec *evalCtx, colBuf *[]Value, cfg *execConfig, out *[]byte, wa *workerAgg) (readCnt, emitCnt int64, err error) {
	isLimit := wa != nil && wa.st.kind == stageLimit
	maxCol := plan.maxCol
	usedMask := plan.usedColMask
	filterMaxCol := plan.filterMaxCol
	if stopStage <= 0 {
		filterMaxCol = -1
	}
	slotCols := &plan.slotCols
	rowCols := &ec.rowCols
	cols := (*colBuf)[:0]

	if !rfcQuotes || bytes.IndexByte(shard, '"') < 0 {
		off := 0
		for off < len(shard) {
			if isLimit && wa.collectedCount() >= wa.st.limitN {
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

			if maxCol < 0 {
				if err := q.evalOneTabularRowFrom(0, nil, headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
				continue
			}

			if maxCol < 64 {
				colIdx := 0
				start := 0
				if filterMaxCol >= 0 {
					for i := 0; i < len(row); i++ {
						if row[i] == delim {
							if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
								rowCols[colIdx] = Value{kind: KindString, raw: row[start:i], isCSV: true}
							}
							colIdx++
							start = i + 1
							if colIdx > filterMaxCol {
								break
							}
						}
					}
					if colIdx <= filterMaxCol {
						if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
							rowCols[colIdx] = Value{kind: KindString, raw: row[start:], isCSV: true}
						}
						colIdx++
						if err := q.evalOneTabularRowFrom(0, rowCols[:colIdx], headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
							*colBuf = cols
							return readCnt, emitCnt, err
						}
						continue
					}
					ec.scratch = ec.scratch[:0]
					ec.hasRootSlots = false
					ec.csvCols = rowCols[:colIdx]
					ec.csvSlotCols = slotCols
					ec.csvHeaderIdx = headerMap
					if !evalBool(q.stages[0].expr, Value{kind: KindObject}, ec) {
						continue
					}
					earlyDone := false
					for i := start; i < len(row); i++ {
						if row[i] == delim {
							if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
								rowCols[colIdx] = Value{kind: KindString, raw: row[start:i], isCSV: true}
							}
							colIdx++
							start = i + 1
							if colIdx > maxCol {
								earlyDone = true
								break
							}
						}
					}
					if !earlyDone {
						if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
							rowCols[colIdx] = Value{kind: KindString, raw: row[start:], isCSV: true}
						}
						colIdx++
					}
					if err := q.evalOneTabularRowFrom(1, rowCols[:colIdx], headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
						*colBuf = cols
						return readCnt, emitCnt, err
					}
					continue
				}

				earlyDone := false
				for i := 0; i < len(row); i++ {
					if row[i] == delim {
						if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
							rowCols[colIdx] = Value{kind: KindString, raw: row[start:i], isCSV: true}
						}
						colIdx++
						start = i + 1
						if colIdx > maxCol {
							earlyDone = true
							break
						}
					}
				}
				if !earlyDone {
					if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
						rowCols[colIdx] = Value{kind: KindString, raw: row[start:], isCSV: true}
					}
					colIdx++
				}
				if err := q.evalOneTabularRowFrom(0, rowCols[:colIdx], headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
				continue
			}

			cols = cols[:0]
			start := 0
			earlyDone := false
			for i := 0; i < len(row); i++ {
				if row[i] == delim {
					cols = append(cols, Value{kind: KindString, raw: row[start:i], isCSV: true})
					start = i + 1
					if len(cols) > maxCol {
						earlyDone = true
						break
					}
				}
			}
			if !earlyDone {
				cols = append(cols, Value{kind: KindString, raw: row[start:], isCSV: true})
			}
			if err := q.evalOneTabularRowFrom(0, cols, headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
				*colBuf = cols
				return readCnt, emitCnt, err
			}
		}
		*colBuf = cols
		return readCnt, emitCnt, nil
	}

	// Single-pass SIMD CSV cell & record scanner from combined (delims | nls) bitmasks!
	var st simd.ScanState
	rowStart := 0
	cellStart := 0
	colIdx := 0
	rowRejected := false
	useFixedCols := maxCol >= 0 && maxCol < 64
	i := 0
	n := len(shard)
	strictCSV := cfg.strict && rfcQuotes

	handleDelimCell := func(pos int) error {
		cellRaw := shard[cellStart:pos]
		if strictCSV && !validateStrictCSVCell(cellRaw) {
			return fmt.Errorf("%w: malformed CSV quoted field", ErrSyntax)
		}
		if useFixedCols {
			if !rowRejected && colIdx <= maxCol {
				if (usedMask & (uint64(1) << uint(colIdx))) != 0 {
					rowCols[colIdx] = makeCSVCellValue(cellRaw)
				}
				if colIdx == filterMaxCol {
					ec.scratch = ec.scratch[:0]
					ec.hasRootSlots = false
					ec.csvCols = rowCols[:colIdx+1]
					ec.csvSlotCols = slotCols
					ec.csvHeaderIdx = headerMap
					if !evalBool(q.stages[0].expr, Value{kind: KindObject}, ec) {
						rowRejected = true
					}
				}
			}
			colIdx++
		} else if maxCol >= 0 && len(cols) <= maxCol {
			cols = append(cols, makeCSVCellValue(cellRaw))
		}
		cellStart = pos + 1
		return nil
	}

	finishRow := func(nlPos int) error {
		rowEnd := nlPos
		if rowEnd > rowStart && shard[rowEnd-1] == '\r' {
			rowEnd--
		}
		if rowEnd == rowStart {
			cols = cols[:0]
			colIdx = 0
			rowRejected = false
			rowStart = nlPos + 1
			cellStart = nlPos + 1
			return nil
		}
		if cfg.maxMemory > 0 && int64(rowEnd-rowStart) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		lastRaw := shard[cellStart:rowEnd]
		if strictCSV && !validateStrictCSVCell(lastRaw) {
			return fmt.Errorf("%w: malformed CSV quoted field", ErrSyntax)
		}
		readCnt++
		var rerr error
		if useFixedCols {
			if !rowRejected {
				startStage := 0
				if filterMaxCol >= 0 && colIdx > filterMaxCol {
					startStage = 1
				}
				if colIdx <= maxCol && (usedMask&(uint64(1)<<uint(colIdx))) != 0 {
					rowCols[colIdx] = makeCSVCellValue(lastRaw)
				}
				numCols := min(colIdx+1, 64)
				rerr = q.evalOneTabularRowFrom(startStage, rowCols[:numCols], headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa)
			}
		} else {
			if maxCol >= 0 && len(cols) <= maxCol {
				cols = append(cols, makeCSVCellValue(lastRaw))
			}
			rerr = q.evalOneTabularRowFrom(0, cols, headerMap, headerNames, slotCols, stopStage, ec, cfg, out, &emitCnt, wa)
		}
		cols = cols[:0]
		colIdx = 0
		rowRejected = false
		rowStart = nlPos + 1
		cellStart = nlPos + 1
		return rerr
	}

	for i+64 <= n {
		if isLimit && wa.collectedCount() >= wa.st.limitN {
			*colBuf = cols
			return readCnt, emitCnt, nil
		}
		blk := shard[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, delims, nls := simd.ResolveCSVMasks(blk, cm, delim, &st)
		if (maxCol < 0 || rowRejected) && !strictCSV {
			if nls == 0 {
				i += 64
				continue
			}
			if maxCol < 0 {
				for nls != 0 {
					bit := bits.TrailingZeros64(nls)
					nls &^= uint64(1) << uint(bit)
					if err := finishRow(i + bit); err != nil {
						*colBuf = cols
						return readCnt, emitCnt, err
					}
					if isLimit && wa.collectedCount() >= wa.st.limitN {
						*colBuf = cols
						return readCnt, emitCnt, nil
					}
				}
				i += 64
				continue
			}
		}
		events := delims | nls
		for events != 0 {
			bit := bits.TrailingZeros64(events)
			mask := uint64(1) << uint(bit)
			events &^= mask
			pos := i + bit
			if (delims & mask) != 0 {
				if err := handleDelimCell(pos); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
			} else {
				if err := finishRow(pos); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
				if isLimit && wa.collectedCount() >= wa.st.limitN {
					*colBuf = cols
					return readCnt, emitCnt, nil
				}
			}
		}
		i += 64
	}
	if i < n {
		tail := shard[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		_, delims, nls := simd.ResolveCSVMasks(tail, cm, delim, &st)
		events := delims | nls
		if maxCol < 0 && !strictCSV {
			events = nls
		}
		for events != 0 {
			bit := bits.TrailingZeros64(events)
			mask := uint64(1) << uint(bit)
			events &^= mask
			pos := i + bit
			if (maxCol >= 0 || strictCSV) && (delims&mask) != 0 {
				if err := handleDelimCell(pos); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
			} else {
				if err := finishRow(pos); err != nil {
					*colBuf = cols
					return readCnt, emitCnt, err
				}
				if isLimit && wa.collectedCount() >= wa.st.limitN {
					*colBuf = cols
					return readCnt, emitCnt, nil
				}
			}
		}
	}
	if strictCSV && !(isLimit && wa.collectedCount() >= wa.st.limitN) && st.PrevInString != 0 {
		*colBuf = cols
		return readCnt, emitCnt, fmt.Errorf("%w: unclosed CSV quoted field", ErrSyntax)
	}
	if rowStart < n && !(isLimit && wa.collectedCount() >= wa.st.limitN) {
		if err := finishRow(n); err != nil {
			*colBuf = cols
			return readCnt, emitCnt, err
		}
	}
	*colBuf = cols
	return readCnt, emitCnt, nil
}

func (q *Query) evalOneTabularRowFrom(startStage int, cols []Value, headerMap map[string]int, headerNames []string, slotCols *[64]int32, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	ec.scratch = ec.scratch[:0]
	ec.hasRootSlots = false
	ec.csvCols = cols
	ec.csvSlotCols = slotCols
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
			rootVal = compactObjectValue(ec.allocScratch(b))
		} else {
			b = append(b, '[')
			for i, c := range cols {
				if i > 0 {
					b = append(b, ',')
				}
				b = appendCSVAutoTypedJSON(b, c)
			}
			b = append(b, ']')
			rootVal = compactArrayValue(ec.allocScratch(b))
		}
	}
	return q.evalStagesBounded(startStage, stopStage, rootVal, ec, cfg, out, emitCnt, wa)
}

func appendCSVAutoTypedJSON(dst []byte, c Value) []byte {
	c = resolveTabularCell(c)
	if c.kind == KindNumber {
		return append(dst, c.raw...)
	}
	plain := c.raw
	var tmp [128]byte
	if c.hasEsc {
		plain, _ = c.StringBytes(tmp[:0])
	}
	return appendQuotedJSONString(dst, plain)
}

func (q *Query) computeCSVNeedsRoot() bool {
	curIsRoot := true
	for i := range q.stages {
		st := &q.stages[i]
		switch st.kind {
		case stageSelect:
			if curIsRoot && exprUsesIdentity(st.expr) {
				return true
			}
		case stageSortBy, stageReverse, stageLimit:
			if curIsRoot {
				return true
			}
		case stageIter:
			if curIsRoot {
				return true
			}
			curIsRoot = false
		case stageFormatTSV, stageFormatCSV:
			if st.expr != nil {
				if curIsRoot && exprUsesIdentity(st.expr) {
					return true
				}
			} else if curIsRoot {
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
	if n.kind == exprIdentity || (n.kind == exprNot && n.arg == nil) {
		return true
	}
	if n.kind == exprPath && len(n.steps) > 0 && n.steps[0].isIndex {
		return true
	}
	if n.kind == exprCall1 && (n.fnCode == fnKeys || n.fnCode == fnHas ||
		n.fnCode == fnContains || n.fnCode == fnStartsWith || n.fnCode == fnEndsWith ||
		(n.arg == nil && (n.fnCode == fnLength || n.fnCode == fnType || n.fnCode == fnToString || n.fnCode == fnToNumber))) {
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

// --- Recycled-Buffer Streaming Ring for NDJSON / CSV / TSV io.Reader ---

type streamChunkTask struct {
	seq    int64
	data   []byte
	rawBuf []byte
	atEOF  bool
}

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
		row, rest, headerClosed := splitFirstTabularRowState(carry, delim, rfcQuotes)
		if cfg.maxMemory > 0 && int64(len(row)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if cfg.strict && rfcQuotes && (!headerClosed || !validateStrictCSVRow(row, delim)) {
			return fmt.Errorf("%w: malformed CSV header row", ErrSyntax)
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

	slotPlan := q.bindCSVColumns(headerMap)
	if eof {
		return q.execStreamingEOFRemainder(carry, totalBytes, fmtMode, headerMap, headerNames, &slotPlan, w, cfg)
	}
	return q.execStreamingChunksWithHeader(carry, totalBytes, r, fmtMode, headerMap, headerNames, &slotPlan, w, cfg)
}

func (q *Query) execStreamingEOFRemainder(carry []byte, totalBytes int64, fmtMode Format, headerMap map[string]int, headerNames []string, slotPlan *tabularColPlan, w io.Writer, cfg *execConfig) error {
	delim := byte(',')
	rfcQuotes := fmtMode == FormatCSV
	if fmtMode == FormatTSV {
		delim = '\t'
	}
	redIdx := q.firstReducerIdx()
	if redIdx >= 0 {
		var wa *workerAgg
		var shardBase int64
		var rollbackAgg func()
		if q.stages[redIdx].kind == stageLimit {
			var prevCP aggCheckpoint
			wa, shardBase, prevCP = cfg.acquireLimitAgg(&q.stages[redIdx])
			rollbackAgg = func() {
				cfg.rollbackLimitAgg(wa, prevCP)
			}
		} else {
			var aggs []*workerAgg
			aggs, shardBase, _, rollbackAgg = cfg.allocWorkerAggs(&q.stages[redIdx], 1)
			wa = aggs[0]
		}
		wa.beginShard(shardBase)
		var ec evalCtx
		var colBuf []Value
		var rd, sk int64
		var err error
		if len(carry) > 0 {
			if fmtMode == FormatCSV || fmtMode == FormatTSV {
				rd, _, err = q.processTabularShard(carry, delim, rfcQuotes, headerMap, headerNames, slotPlan, redIdx, &ec, &colBuf, cfg, nil, wa)
			} else {
				rd, sk, _, err = q.processJSONLShard(carry, carry, true, redIdx, &ec, cfg, nil, wa)
			}
			var mlErr *multiLineJSONError
			if errors.As(err, &mlErr) {
				rollbackAgg()
				recs, skipped, serr := sliceMultiLineJSONValues(carry, cfg.strict)
				if serr != nil {
					return serr
				}
				if cfg.stats != nil {
					cfg.stats.BytesRead = totalBytes
					cfg.stats.RecordsSkipped += skipped
				}
				return q.execRecordSlices(recs, w, cfg)
			}
			if err != nil {
				rollbackAgg()
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.BytesRead = totalBytes
			cfg.stats.RecordsRead += rd
			cfg.stats.RecordsSkipped += sk
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{wa}, 1, w, cfg)
	}
	bufPtr, out := getOutBuf(cfg.maxMemory)
	defer func() { putOutBuf(bufPtr, out) }()
	var ec evalCtx
	var colBuf []Value
	var rd, sk, em int64
	var err error
	if len(carry) > 0 {
		if fmtMode == FormatCSV || fmtMode == FormatTSV {
			rd, em, err = q.processTabularShard(carry, delim, rfcQuotes, headerMap, headerNames, slotPlan, len(q.stages), &ec, &colBuf, cfg, &out, nil)
		} else {
			rd, sk, em, err = q.processJSONLShard(carry, carry, true, len(q.stages), &ec, cfg, &out, nil)
		}
		if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		var mlErr *multiLineJSONError
		if errors.As(err, &mlErr) {
			if len(out) > 0 {
				if _, werr := w.Write(out); werr != nil {
					return werr
				}
				out = out[:0]
			}
			if cfg.stats != nil {
				cfg.stats.BytesRead = totalBytes
			}
			return q.finishMultiLineTailBytes(carry[mlErr.relOff:], w, cfg, rd, sk, em)
		}
		if err != nil {
			return err
		}
	}
	if len(out) > 0 {
		if _, werr := w.Write(out); werr != nil {
			return werr
		}
	}
	if cfg.stats != nil {
		cfg.stats.BytesRead = totalBytes
		cfg.stats.RecordsRead += rd
		cfg.stats.RecordsSkipped += sk
		cfg.stats.RecordsEmitted += em
	}
	return nil
}

// isCompleteJSONLBoundary checks in O(1) (~25 ns per 1 MiB chunk) that a newline cut at buf[:cut]
// cannot split an in-progress multi-line RFC-8259 JSON object or array across chunks.
func isCompleteJSONLBoundary(buf []byte, cut int) bool {
	nextPos := skipWS(buf, cut)
	if nextPos >= len(buf) {
		return false
	}
	nc := buf[nextPos]
	if nc == ':' || nc == ',' || nc == '}' || nc == ']' {
		return false
	}
	end := cut
	for end > 0 && (buf[end-1] == '\n' || buf[end-1] == '\r' || buf[end-1] == ' ' || buf[end-1] == '\t') {
		end--
	}
	if end == 0 {
		return true
	}
	lineStart := bytes.LastIndexByte(buf[:end], '\n') + 1
	line := buf[lineStart:end]
	lp := skipHorizontalWS(line, 0)
	if lp >= len(line) {
		return true
	}
	for lp < len(line) {
		endV, ok := skipValueFast(line, lp)
		if !ok {
			return false
		}
		lp = skipHorizontalWS(line, endV)
	}
	return true
}

func chunkContainsMultiLineJSON(buf []byte, atEOF bool) bool {
	off := 0
	for off < len(buf) {
		lineStart := off
		nl := bytes.IndexByte(buf[off:], '\n')
		var line []byte
		if nl < 0 {
			line = buf[off:]
			off = len(buf)
		} else {
			line = buf[off : off+nl]
			off += nl + 1
		}
		if len(line) > 0 && line[len(line)-1] == '\r' {
			line = line[:len(line)-1]
		}
		lp := skipHorizontalWS(line, 0)
		if lp >= len(line) {
			continue
		}
		for lp < len(line) {
			endV, ok := skipValueFast(line, lp)
			if !ok {
				if (line[lp] == '{' || line[lp] == '[') && probeMultiLineJSON(buf[lineStart+lp:], atEOF) {
					return true
				}
				break
			}
			nextLP := skipHorizontalWS(line, endV)
			if nextLP < len(line) && !lineRemainderValidJSONValues(line[nextLP:], false) {
				break
			}
			lp = nextLP
		}
	}
	return false
}

func (q *Query) processSelfContainedMultiLineTail(tail []byte, stopStage int, ec *evalCtx, cfg *execConfig, out *[]byte, wa *workerAgg) (readCnt, skipCnt, emitCnt int64, err error) {
	recs, skipped, err := sliceMultiLineJSONValues(tail, cfg.strict)
	if err != nil {
		return 0, 0, 0, err
	}
	skipCnt = skipped
	isLimit := wa != nil && wa.st.kind == stageLimit
	for _, raw := range recs {
		if isLimit && wa.collectedCount() >= wa.st.limitN {
			break
		}
		if cfg.maxMemory > 0 && int64(len(raw)) > cfg.maxMemory {
			return readCnt, skipCnt, emitCnt, ErrLimitExceeded
		}
		if err := q.processOneJSONRecord(raw, stopStage, ec, cfg, out, &emitCnt, wa); err != nil {
			if cfg.strict || !errors.Is(err, ErrSyntax) {
				return readCnt, skipCnt, emitCnt, err
			}
			skipCnt++
		} else {
			readCnt++
		}
		if out != nil && cfg.maxMemory > 0 && int64(len(*out)) > cfg.maxMemory {
			return readCnt, skipCnt, emitCnt, ErrLimitExceeded
		}
	}
	return readCnt, skipCnt, emitCnt, nil
}

func (q *Query) execStreamingChunksWithHeader(initCarry []byte, initBytes int64, r io.Reader, fmtMode Format, headerMap map[string]int, headerNames []string, slotPlan *tabularColPlan, w io.Writer, cfg *execConfig) error {
	delim := byte(',')
	rfcQuotes := false
	if fmtMode == FormatCSV {
		rfcQuotes = true
	} else if fmtMode == FormatTSV {
		delim = '\t'
	}
	autoJSONL := cfg.format == FormatAuto && fmtMode != FormatCSV && fmtMode != FormatTSV

	redIdx := q.firstReducerIdx()
	isLimit := redIdx >= 0 && q.stages[redIdx].kind == stageLimit
	orderSensitiveAgg := redIdx >= 0 && (q.stages[redIdx].kind == stageAgg || q.stages[redIdx].kind == stageGroupBy)

	chunkAlloc64 := int64(preadChunkSize)
	if orderSensitiveAgg {
		chunkAlloc64 = int64(aggChunkSize)
	}
	if cfg.maxMemory > 0 {
		chunkAlloc64 = min(chunkAlloc64, max(int64(4096), cfg.maxMemory/4))
	}
	chunkAlloc := int(chunkAlloc64)

	// Fast sequential limit(N) streaming path with 1 recycled buffer:
	if isLimit {
		limitAgg, shardBase, _ := cfg.acquireLimitAgg(&q.stages[redIdx])
		var quoteState simd.ScanState
		var ec evalCtx
		var colBuf []Value
		carry := make([]byte, len(initCarry))
		copy(carry, initCarry)
		buf := make([]byte, chunkAlloc+(64<<10))
		totalBytes := initBytes
		var totalRead, totalSkip int64
		eof := false
		seq := int64(0)

		for (!eof || len(carry) > 0) && limitAgg.collectedCount() < limitAgg.st.limitN {
			if err := cfg.ctx.Err(); err != nil {
				return err
			}
			if cfg.maxMemory > 0 && int64(len(carry)) > cfg.maxMemory {
				return ErrLimitExceeded
			}
			need := len(carry) + chunkAlloc
			if cap(buf) < need {
				buf = make([]byte, need)
			}
			cur := buf[:need]
			copy(cur, carry)
			nr := 0
			if !eof {
				var hitEOF bool
				var err error
				nr, hitEOF, err = readUntilFullOrEOF(r, cur[len(carry):])
				if err != nil {
					return err
				}
				totalBytes += int64(nr)
				if hitEOF {
					eof = true
				}
			}
			cur = cur[:len(carry)+nr]
			carry = carry[:0]
			if len(cur) == 0 {
				break
			}
			var chunk []byte
			if eof {
				chunk = cur
			} else {
				cut := findSafeRecordCut(cur, delim, rfcQuotes, &quoteState)
				if cut <= 0 {
					if cfg.maxMemory > 0 && int64(len(cur)) > cfg.maxMemory {
						return ErrLimitExceeded
					}
					carry = append(carry[:0], cur...)
					continue
				}
				if autoJSONL && !isCompleteJSONLBoundary(cur, cut) && chunkContainsMultiLineJSON(cur, false) {
					limitAgg.beginShard(shardBase + seq)
					seq++
					tailCfg := *cfg
					var tailStats Stats
					tailCfg.stats = &tailStats
					if err := q.execMultiLineJSONStreamInto(cur, totalBytes, r, w, &tailCfg, limitAgg); err != nil {
						return err
					}
					totalBytes = tailStats.BytesRead
					totalRead += tailStats.RecordsRead
					totalSkip += tailStats.RecordsSkipped
					break
				}
				chunk = cur[:cut]
				carry = append(carry[:0], cur[cut:]...)
			}
			limitAgg.beginShard(shardBase + seq)
			seq++
			var rd, sk int64
			var err error
			if fmtMode == FormatCSV || fmtMode == FormatTSV {
				rd, _, err = q.processTabularShard(chunk, delim, rfcQuotes, headerMap, headerNames, slotPlan, redIdx, &ec, &colBuf, cfg, nil, limitAgg)
			} else {
				rd, sk, _, err = q.processJSONLShard(chunk, chunk, eof, redIdx, &ec, cfg, nil, limitAgg)
			}
			totalRead += rd
			totalSkip += sk
			var mlErr *multiLineJSONError
			if errors.As(err, &mlErr) {
				rem := make([]byte, len(chunk[mlErr.relOff:])+len(carry))
				n1 := copy(rem, chunk[mlErr.relOff:])
				copy(rem[n1:], carry)
				tailCfg := *cfg
				var tailStats Stats
				tailCfg.stats = &tailStats
				var remR io.Reader = bytes.NewReader(nil)
				if !eof {
					remR = r
				}
				if err := q.execMultiLineJSONStreamInto(rem, totalBytes, remR, w, &tailCfg, limitAgg); err != nil {
					return err
				}
				totalBytes = tailStats.BytesRead
				totalRead += tailStats.RecordsRead
				totalSkip += tailStats.RecordsSkipped
				break
			}
			if err != nil {
				return err
			}
		}
		if cfg.stats != nil {
			cfg.stats.BytesRead = totalBytes
			cfg.stats.RecordsRead += totalRead
			cfg.stats.RecordsSkipped += totalSkip
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{limitAgg}, seq, w, cfg)
	}

	workers := max(1, cfg.workers)
	poolSize := workers + 2
	if cfg.maxMemory > 0 {
		maxPool := int(max(int64(2), cfg.maxMemory/max(int64(1), int64(chunkAlloc)+int64(outBufPoolCap))))
		if maxPool < poolSize {
			poolSize = maxPool
			workers = max(1, poolSize-1)
		}
	}

	freeBufs := make(chan []byte, poolSize)
	baseCap := chunkAlloc + (64 << 10)
	for range poolSize {
		freeBufs <- make([]byte, baseCap)
	}
	returnBuf := func(b []byte) {
		if cap(b) > baseCap*4 && cfg.maxMemory > 0 {
			b = make([]byte, baseCap)
		}
		freeBufs <- b[:cap(b)]
	}

	workCh := make(chan streamChunkTask, poolSize)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var totalBytesAtomic atomic.Int64
	totalBytesAtomic.Store(initBytes)
	var readerErr atomic.Pointer[errBox]
	var multiLineSwitchBuf []byte
	var multiLineSwitchEOF bool
	var multiLineSwitchSeq int64

	// Overlapped reader goroutine filling recycled buffers from freeBufs and cutting record-safe chunks:
	go func() {
		defer close(workCh)
		var quoteState simd.ScanState
		carry := make([]byte, len(initCarry))
		copy(carry, initCarry)
		eof := false
		seq := int64(0)

		acquireBuf := func(minCap int) ([]byte, bool) {
			select {
			case <-ctx.Done():
				return nil, false
			case b := <-freeBufs:
				if cap(b) < minCap {
					b = make([]byte, minCap)
				}
				return b, true
			}
		}

		// If initCarry already exceeds chunkAlloc, slice ~chunkAlloc prefix chunks so initial 2 MiB fans out across workers:
		for len(carry) > chunkAlloc {
			win := min(len(carry), chunkAlloc+(8<<10))
			var probeSt simd.ScanState
			cut := findSafeRecordCut(carry[:win], delim, rfcQuotes, &probeSt)
			if cut <= 0 && win < len(carry) {
				probeSt = simd.ScanState{}
				cut = findSafeRecordCut(carry, delim, rfcQuotes, &probeSt)
			}
			if cut <= 0 || cut >= len(carry) {
				break
			}
			if autoJSONL && !isCompleteJSONLBoundary(carry, cut) && chunkContainsMultiLineJSON(carry, false) {
				multiLineSwitchBuf = bytes.Clone(carry)
				multiLineSwitchEOF = false
				multiLineSwitchSeq = seq
				return
			}
			b, ok := acquireBuf(cut)
			if !ok {
				return
			}
			b = b[:cut]
			copy(b, carry[:cut])
			carry = append(carry[:0], carry[cut:]...)
			select {
			case <-ctx.Done():
				returnBuf(b)
				return
			case workCh <- streamChunkTask{seq: seq, data: b, rawBuf: b, atEOF: false}:
				seq++
			}
		}

		for !eof {
			if err := ctx.Err(); err != nil {
				return
			}
			if cfg.maxMemory > 0 && int64(len(carry)) > cfg.maxMemory {
				readerErr.CompareAndSwap(nil, &errBox{err: ErrLimitExceeded})
				cancel()
				return
			}
			need := len(carry) + chunkAlloc
			rawBuf, ok := acquireBuf(need)
			if !ok {
				return
			}
			buf := rawBuf[:need]
			copy(buf, carry)
			nr, hitEOF, err := readUntilFullOrEOF(r, buf[len(carry):])
			if nr > 0 {
				totalBytesAtomic.Add(int64(nr))
			}
			if err != nil {
				returnBuf(rawBuf)
				readerErr.CompareAndSwap(nil, &errBox{err: err})
				cancel()
				return
			}
			buf = buf[:len(carry)+nr]
			carry = carry[:0]
			if hitEOF {
				eof = true
			}
			if len(buf) == 0 {
				returnBuf(rawBuf)
				break
			}
			if eof {
				if cfg.maxMemory > 0 && bytes.IndexByte(buf, '\n') < 0 && int64(len(buf)) > cfg.maxMemory {
					returnBuf(rawBuf)
					readerErr.CompareAndSwap(nil, &errBox{err: ErrLimitExceeded})
					cancel()
					return
				}
				select {
				case <-ctx.Done():
					returnBuf(rawBuf)
					return
				case workCh <- streamChunkTask{seq: seq, data: buf, rawBuf: rawBuf, atEOF: true}:
					seq++
				}
				break
			}
			cut := findSafeRecordCut(buf, delim, rfcQuotes, &quoteState)
			if cut <= 0 {
				if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory {
					returnBuf(rawBuf)
					readerErr.CompareAndSwap(nil, &errBox{err: ErrLimitExceeded})
					cancel()
					return
				}
				carry = append(carry[:0], buf...)
				returnBuf(rawBuf)
				continue
			}
			if autoJSONL && !isCompleteJSONLBoundary(buf, cut) && chunkContainsMultiLineJSON(buf, false) {
				multiLineSwitchBuf = bytes.Clone(buf)
				multiLineSwitchEOF = false
				multiLineSwitchSeq = seq
				returnBuf(rawBuf)
				return
			}
			carry = append(carry[:0], buf[cut:]...)
			select {
			case <-ctx.Done():
				returnBuf(rawBuf)
				return
			case workCh <- streamChunkTask{seq: seq, data: buf[:cut], rawBuf: rawBuf, atEOF: false}:
				seq++
			}
		}

		if len(carry) > 0 {
			rawBuf, ok := acquireBuf(len(carry))
			if !ok {
				return
			}
			buf := rawBuf[:len(carry)]
			copy(buf, carry)
			select {
			case <-ctx.Done():
				returnBuf(rawBuf)
			case workCh <- streamChunkTask{seq: seq, data: buf, rawBuf: rawBuf, atEOF: true}:
			}
		}
	}()

	var totalRead, totalSkip atomic.Int64

	if orderSensitiveAgg {
		targetStage := &q.stages[redIdx]
		shardBase := int64(0)
		var localMem atomic.Int64
		memPtr := &localMem
		if cfg.sink != nil {
			targetStage = cfg.sink.redStage
			shardBase = cfg.sink.shardBase
			memPtr = &cfg.sink.memUsed
		}
		masterAgg := newWorkerAgg(targetStage, 0, cfg.maxMemory)
		masterAgg.sharedMem = memPtr

		aggWin := max(1, workers*2)
		freeAggs := make(chan *workerAgg, aggWin)
		for i := range aggWin {
			ca := newWorkerAgg(targetStage, i, cfg.maxMemory)
			ca.sharedMem = memPtr
			freeAggs <- ca
		}
		releaseFreeAggs := func() {
			for {
				select {
				case ca := <-freeAggs:
					ca.releaseAllMem()
				default:
					return
				}
			}
		}

		aggResCh := make(chan aggChunkResult, aggWin)
		var wg sync.WaitGroup
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				ec := getEvalCtx()
				defer putEvalCtx(ec)
				var colBuf []Value
				for {
					var ca *workerAgg
					select {
					case <-ctx.Done():
						return
					case ca = <-freeAggs:
					}
					var task streamChunkTask
					var ok bool
					select {
					case <-ctx.Done():
						freeAggs <- ca
						return
					case task, ok = <-workCh:
						if !ok {
							freeAggs <- ca
							return
						}
					}
					ca.resetForAggShard(shardBase + task.seq)
					var rd, sk int64
					var err error
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, _, err = q.processTabularShard(task.data, delim, rfcQuotes, headerMap, headerNames, slotPlan, redIdx, ec, &colBuf, cfg, nil, ca)
					} else {
						rd, sk, _, err = q.processJSONLShard(task.data, task.data, true, redIdx, ec, cfg, nil, ca)
						var mlErr *multiLineJSONError
						if errors.As(err, &mlErr) {
							var rd2, sk2 int64
							rd2, sk2, _, err = q.processSelfContainedMultiLineTail(task.data[mlErr.relOff:], redIdx, ec, cfg, nil, ca)
							rd += rd2
							sk += sk2
						}
					}
					returnBuf(task.rawBuf)
					select {
					case aggResCh <- aggChunkResult{idx: task.seq, agg: ca, read: rd, skipped: sk, err: err}:
					case <-ctx.Done():
						ca.releaseAllMem()
						return
					}
				}
			}()
		}
		go func() {
			wg.Wait()
			close(aggResCh)
		}()

		pendingAgg := make(map[int64]aggChunkResult, aggWin)
		expectSeq := int64(0)
		var retErr error
		for res := range aggResCh {
			if res.err != nil && retErr == nil {
				retErr = res.err
				cancel()
			}
			pendingAgg[res.idx] = res
			for {
				cur, ok := pendingAgg[expectSeq]
				if !ok {
					break
				}
				delete(pendingAgg, expectSeq)
				if retErr == nil {
					totalRead.Add(cur.read)
					if cur.skipped > 0 {
						totalSkip.Add(cur.skipped)
					}
					if merr := masterAgg.mergeChunkInOrder(cur.agg, shardBase+expectSeq); merr != nil {
						retErr = merr
						cancel()
					}
				}
				if retErr != nil {
					cur.agg.releaseAllMem()
				} else {
					freeAggs <- cur.agg
				}
				expectSeq++
			}
		}
		for _, rem := range pendingAgg {
			rem.agg.releaseAllMem()
		}
		releaseFreeAggs()
		if retErr == nil {
			if eb := readerErr.Load(); eb != nil {
				retErr = eb.err
			}
		}
		if retErr == nil {
			retErr = cfg.ctx.Err()
		}
		if retErr != nil {
			masterAgg.releaseAllMem()
			return retErr
		}
		numStreamShards := expectSeq
		if len(multiLineSwitchBuf) > 0 {
			tailAgg := newWorkerAgg(targetStage, 0, cfg.maxMemory)
			tailAgg.sharedMem = memPtr
			tailAgg.resetForAggShard(shardBase + multiLineSwitchSeq)
			numStreamShards = max(numStreamShards, multiLineSwitchSeq+1)
			tailCfg := *cfg
			var tailStats Stats
			tailCfg.stats = &tailStats
			var remR io.Reader = r
			if multiLineSwitchEOF {
				remR = bytes.NewReader(nil)
			}
			if err := q.execMultiLineJSONStreamInto(multiLineSwitchBuf, totalBytesAtomic.Load(), remR, w, &tailCfg, tailAgg); err != nil {
				tailAgg.releaseAllMem()
				masterAgg.releaseAllMem()
				return err
			}
			totalBytesAtomic.Store(tailStats.BytesRead)
			totalRead.Add(tailStats.RecordsRead)
			totalSkip.Add(tailStats.RecordsSkipped)
			merr := masterAgg.mergeChunkInOrder(tailAgg, shardBase+multiLineSwitchSeq)
			tailAgg.releaseAllMem()
			if merr != nil {
				masterAgg.releaseAllMem()
				return merr
			}
		}
		if cfg.stats != nil {
			cfg.stats.BytesRead = totalBytesAtomic.Load()
			cfg.stats.RecordsRead += totalRead.Load()
			cfg.stats.RecordsSkipped += totalSkip.Load()
		}
		return q.commitOrFinishReducer(redIdx, []*workerAgg{masterAgg}, numStreamShards, w, cfg)
	}

	// Reducer path: exactly O(workers) persistent workerAggs across the entire stream (zero allAggs leak!).
	if redIdx >= 0 {
		aggs, shardBase, memPtr, rollbackAggs := cfg.allocWorkerAggs(&q.stages[redIdx], workers)
		var maxSeqSeen atomic.Int64
		var errs indexedErrTracker
		errs.init()
		var wg sync.WaitGroup
		for wIdx := range workers {
			wg.Add(1)
			go func(workerID int) {
				defer wg.Done()
				wa := aggs[workerID]
				ec := getEvalCtx()
				defer putEvalCtx(ec)
				var colBuf []Value
				for task := range workCh {
					if task.seq >= errs.minIdx.Load() {
						returnBuf(task.rawBuf)
						continue
					}
					for {
						curMax := maxSeqSeen.Load()
						if task.seq+1 <= curMax || maxSeqSeen.CompareAndSwap(curMax, task.seq+1) {
							break
						}
					}
					wa.beginShard(shardBase + task.seq)
					var rd, sk int64
					var err error
					if fmtMode == FormatCSV || fmtMode == FormatTSV {
						rd, _, err = q.processTabularShard(task.data, delim, rfcQuotes, headerMap, headerNames, slotPlan, redIdx, ec, &colBuf, cfg, nil, wa)
					} else {
						rd, sk, _, err = q.processJSONLShard(task.data, task.data, true, redIdx, ec, cfg, nil, wa)
						var mlErr *multiLineJSONError
						if errors.As(err, &mlErr) {
							var rd2, sk2 int64
							rd2, sk2, _, err = q.processSelfContainedMultiLineTail(task.data[mlErr.relOff:], redIdx, ec, cfg, nil, wa)
							rd += rd2
							sk += sk2
						}
					}
					returnBuf(task.rawBuf)
					if err != nil {
						errs.record(task.seq, err)
						cancel()
						continue
					}
					totalRead.Add(rd)
					if sk > 0 {
						totalSkip.Add(sk)
					}
				}
			}(wIdx)
		}
		wg.Wait()
		if fErr := errs.err(); fErr != nil {
			rollbackAggs()
			return fErr
		}
		if eb := readerErr.Load(); eb != nil {
			rollbackAggs()
			return eb.err
		}
		if err := cfg.ctx.Err(); err != nil {
			rollbackAggs()
			return err
		}
		numStreamShards := maxSeqSeen.Load()
		if len(multiLineSwitchBuf) > 0 {
			tailTarget := &q.stages[redIdx]
			tailWorkerID := workers
			if cfg.sink != nil {
				tailTarget = cfg.sink.redStage
			}
			tailAgg := newWorkerAgg(tailTarget, tailWorkerID, cfg.maxMemory)
			tailAgg.sharedMem = memPtr
			tailAgg.beginShard(shardBase + multiLineSwitchSeq)
			numStreamShards = max(numStreamShards, multiLineSwitchSeq+1)
			tailCfg := *cfg
			var tailStats Stats
			tailCfg.stats = &tailStats
			var remR io.Reader = r
			if multiLineSwitchEOF {
				remR = bytes.NewReader(nil)
			}
			if err := q.execMultiLineJSONStreamInto(multiLineSwitchBuf, totalBytesAtomic.Load(), remR, w, &tailCfg, tailAgg); err != nil {
				tailAgg.releaseAllMem()
				rollbackAggs()
				return err
			}
			totalBytesAtomic.Store(tailStats.BytesRead)
			totalRead.Add(tailStats.RecordsRead)
			totalSkip.Add(tailStats.RecordsSkipped)
			aggs = append(aggs, tailAgg)
		}
		if cfg.stats != nil {
			cfg.stats.BytesRead = totalBytesAtomic.Load()
			cfg.stats.RecordsRead += totalRead.Load()
			cfg.stats.RecordsSkipped += totalSkip.Load()
		}
		return q.commitOrFinishReducer(redIdx, aggs, numStreamShards, w, cfg)
	}

	// Non-reducer ordered streaming path: persistent workers + sequential writer reorder window.
	window := workers * 2
	if cfg.maxMemory > 0 {
		window = int(max(int64(1), min(int64(window), cfg.maxMemory/int64(outBufPoolCap))))
	}
	sem := make(chan struct{}, window)
	resCh := make(chan chunkResult, window)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ec := getEvalCtx()
			defer putEvalCtx(ec)
			var colBuf []Value
			for {
				select {
				case <-ctx.Done():
					return
				case sem <- struct{}{}:
				}
				var task streamChunkTask
				var ok bool
				select {
				case <-ctx.Done():
					<-sem
					return
				case task, ok = <-workCh:
					if !ok {
						<-sem
						return
					}
				}
				bp, buf := getOutBuf(cfg.maxMemory)
				var rd, sk, em int64
				var err error
				if fmtMode == FormatCSV || fmtMode == FormatTSV {
					rd, em, err = q.processTabularShard(task.data, delim, rfcQuotes, headerMap, headerNames, slotPlan, len(q.stages), ec, &colBuf, cfg, &buf, nil)
				} else {
					rd, sk, em, err = q.processJSONLShard(task.data, task.data, true, len(q.stages), ec, cfg, &buf, nil)
					var mlErr *multiLineJSONError
					if errors.As(err, &mlErr) {
						var rd2, sk2, em2 int64
						rd2, sk2, em2, err = q.processSelfContainedMultiLineTail(task.data[mlErr.relOff:], len(q.stages), ec, cfg, &buf, nil)
						rd += rd2
						sk += sk2
						em += em2
					}
				}
				returnBuf(task.rawBuf)
				if cfg.maxMemory > 0 && int64(len(buf)) > cfg.maxMemory && err == nil {
					err = ErrLimitExceeded
				}
				*bp = buf
				select {
				case resCh <- chunkResult{idx: task.seq, bufPtr: bp, read: rd, skipped: sk, emitted: em, err: err}:
				case <-ctx.Done():
					putOutBuf(bp, buf)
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

	pending := make(map[int64]chunkResult, window)
	expect := int64(0)
	var totalEmitted int64
	var retErr error

	for res := range resCh {
		if res.err != nil && retErr == nil {
			retErr = res.err
			cancel()
		}
		pending[res.idx] = res
		for {
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			expect++
			out := *cur.bufPtr
			if retErr == nil {
				totalRead.Add(cur.read)
				if cur.skipped > 0 {
					totalSkip.Add(cur.skipped)
				}
				totalEmitted += cur.emitted
				if len(out) > 0 {
					if _, werr := w.Write(out); werr != nil {
						retErr = werr
						cancel()
					}
				}
			}
			putOutBuf(cur.bufPtr, out)
			<-sem
		}
	}
	for _, rem := range pending {
		putOutBuf(rem.bufPtr, *rem.bufPtr)
	}
	if retErr == nil {
		if eb := readerErr.Load(); eb != nil {
			retErr = eb.err
		}
	}
	if retErr == nil {
		retErr = cfg.ctx.Err()
	}
	if retErr != nil {
		return retErr
	}
	if len(multiLineSwitchBuf) > 0 {
		tailCfg := *cfg
		var tailStats Stats
		tailCfg.stats = &tailStats
		var remR io.Reader = r
		if multiLineSwitchEOF {
			remR = bytes.NewReader(nil)
		}
		if err := q.execMultiLineJSONStream(multiLineSwitchBuf, totalBytesAtomic.Load(), remR, w, &tailCfg); err != nil {
			return err
		}
		totalBytesAtomic.Store(tailStats.BytesRead)
		totalRead.Add(tailStats.RecordsRead)
		totalSkip.Add(tailStats.RecordsSkipped)
		totalEmitted += tailStats.RecordsEmitted
	}
	if cfg.stats != nil {
		cfg.stats.BytesRead = totalBytesAtomic.Load()
		cfg.stats.RecordsRead += totalRead.Load()
		cfg.stats.RecordsSkipped += totalSkip.Load()
		cfg.stats.RecordsEmitted += totalEmitted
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
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVMasks(blk, cm, delim, &st)
		if nls != 0 {
			return true
		}
		i += 64
	}
	if i < n {
		tail := data[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		_, _, nls := simd.ResolveCSVMasks(tail, cm, delim, &st)
		if nls != 0 {
			return true
		}
	}
	return false
}

func findSafeRecordCut(buf []byte, delim byte, rfcQuotes bool, st *simd.ScanState) int {
	if !rfcQuotes || (st.PrevInString == 0 && bytes.IndexByte(buf, '"') < 0) {
		idx := bytes.LastIndexByte(buf, '\n')
		if idx < 0 {
			return 0
		}
		*st = simd.ScanState{}
		return idx + 1
	}
	lastCut := 0
	curSt := *st
	i := 0
	n := len(buf)
	for i+64 <= n {
		blk := buf[i : i+64]
		cm := simd.ClassifyCSVBlock64((*[64]byte)(blk), delim)
		_, _, nls := simd.ResolveCSVMasks(blk, cm, delim, &curSt)
		if nls != 0 {
			highestBit := 63 - bits.LeadingZeros64(nls)
			lastCut = i + highestBit + 1
		}
		i += 64
	}
	if i < n {
		tail := buf[i:]
		cm := simd.ClassifyCSVTail(tail, delim)
		_, _, nls := simd.ResolveCSVMasks(tail, cm, delim, &curSt)
		if nls != 0 {
			highestBit := 63 - bits.LeadingZeros64(nls)
			lastCut = i + highestBit + 1
		}
	}
	if lastCut > 0 {
		*st = simd.ScanState{}
	}
	return lastCut
}

func appendPrettyJSONLine(dst []byte, v Value) []byte {
	var cBuf [512]byte
	compact := v.AppendJSON(cBuf[:0])
	var iBuf bytes.Buffer
	if err := json.Indent(&iBuf, compact, "", "  "); err == nil {
		dst = append(dst, iBuf.Bytes()...)
	} else {
		dst = append(dst, compact...)
	}
	return append(dst, '\n')
}

func appendValueLine(dst []byte, v Value, cfg *execConfig) []byte {
	if cfg.rawOut {
		dst = v.AppendRaw(dst)
		return append(dst, '\n')
	}
	if cfg.compact {
		dst = v.AppendJSON(dst)
		return append(dst, '\n')
	}
	return appendPrettyJSONLine(dst, v)
}

// --- Stage Pipeline Evaluation & Direct Terminal Emission ---

func (q *Query) evalStagesBounded(stageIdx, stopStage int, cur Value, ec *evalCtx, cfg *execConfig, out *[]byte, emitCnt *int64, wa *workerAgg) error {
	for stageIdx < stopStage {
		st := &q.stages[stageIdx]
		isTerminal := stageIdx == stopStage-1 && wa == nil && out != nil

		switch st.kind {
		case stageSelect:
			if !evalBool(st.expr, cur, ec) {
				return nil
			}
			stageIdx++

		case stageExpr:
			// Direct terminal emission into *out for object/array projections (eliminating temp buffers & rescan):
			if isTerminal && cfg.compact && st.expr != nil {
				if st.expr.kind == exprObject {
					*out = appendObjectExprJSON(*out, st.expr.obj, cur, ec)
					*out = append(*out, '\n')
					if emitCnt != nil {
						*emitCnt++
					}
					return nil
				}
				if st.expr.kind == exprArray {
					*out = appendArrayExprJSON(*out, st.expr.arr, cur, ec)
					*out = append(*out, '\n')
					if emitCnt != nil {
						*emitCnt++
					}
					return nil
				}
			}
			cur = evalNode(st.expr, cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvSlotCols = nil
			ec.csvHeaderIdx = nil
			stageIdx++

		case stageIter:
			savedSlots := ec.hasRootSlots
			savedCols := ec.csvCols
			savedSlotCols := ec.csvSlotCols
			savedHdr := ec.csvHeaderIdx
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvSlotCols = nil
			ec.csvHeaderIdx = nil
			var iterErr error
			isLimit := wa != nil && wa.st.kind == stageLimit
			if cur.kind == KindArray {
				ForEachArrayElem(cur.raw, func(elem Value) bool {
					if isLimit && wa.collectedCount() >= wa.st.limitN {
						return false
					}
					if err := q.evalStagesBounded(stageIdx+1, stopStage, elem, ec, cfg, out, emitCnt, wa); err != nil {
						iterErr = err
						return false
					}
					return true
				})
			} else if cur.kind == KindObject {
				forEachUniqueObjectValue(cur.raw, func(val Value) bool {
					if isLimit && wa.collectedCount() >= wa.st.limitN {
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
			ec.csvSlotCols = savedSlotCols
			ec.csvHeaderIdx = savedHdr
			return iterErr

		case stageFormatTSV:
			if isTerminal && cfg.rawOut {
				*out = appendFormattedTSV(*out, st.expr, cur, ec)
				*out = append(*out, '\n')
				if emitCnt != nil {
					*emitCnt++
				}
				return nil
			}
			cur = formatRowTSVStage(st.expr, cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvSlotCols = nil
			ec.csvHeaderIdx = nil
			stageIdx++

		case stageFormatCSV:
			if isTerminal && cfg.rawOut {
				*out = appendFormattedCSV(*out, st.expr, cur, ec)
				*out = append(*out, '\n')
				if emitCnt != nil {
					*emitCnt++
				}
				return nil
			}
			cur = formatRowCSVStage(st.expr, cur, ec)
			ec.hasRootSlots = false
			ec.csvCols = nil
			ec.csvSlotCols = nil
			ec.csvHeaderIdx = nil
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
			*out = append(*out, '\n')
		} else if cfg.compact {
			*out = cur.AppendJSON(*out)
			*out = append(*out, '\n')
		} else {
			*out = appendPrettyJSONLine(*out, cur)
		}
		if emitCnt != nil {
			*emitCnt++
		}
	}
	return nil
}

func appendTSVCell(dst []byte, v Value) []byte {
	switch v.kind {
	case KindMissing, KindNull:
		return dst
	case KindString:
		b := v.raw
		var sTmp [128]byte
		if v.hasEsc {
			var ok bool
			b, ok = v.StringBytes(sTmp[:0])
			if !ok {
				b = v.raw
			}
		}
		start := 0
		for i := 0; i < len(b); i++ {
			c := b[i]
			if c != '\t' && c != '\n' && c != '\r' && c != '\\' {
				continue
			}
			if i > start {
				dst = append(dst, b[start:i]...)
			}
			switch c {
			case '\t':
				dst = append(dst, '\\', 't')
			case '\n':
				dst = append(dst, '\\', 'n')
			case '\r':
				dst = append(dst, '\\', 'r')
			case '\\':
				dst = append(dst, '\\', '\\')
			}
			start = i + 1
		}
		if start < len(b) {
			dst = append(dst, b[start:]...)
		}
		return dst
	default:
		return v.AppendJSON(dst)
	}
}

func appendFormattedTSV(dst []byte, fusedArr *exprNode, cur Value, ec *evalCtx) []byte {
	if fusedArr != nil {
		for i, el := range fusedArr.arr {
			if i > 0 {
				dst = append(dst, '\t')
			}
			dst = appendTSVCell(dst, evalNode(el, cur, ec))
		}
		return dst
	}
	if cur.kind == KindArray {
		first := true
		ForEachArrayElem(cur.raw, func(v Value) bool {
			if !first {
				dst = append(dst, '\t')
			}
			first = false
			dst = appendTSVCell(dst, v)
			return true
		})
		return dst
	}
	return appendTSVCell(dst, cur)
}

func formatRowTSVStage(fusedArr *exprNode, cur Value, ec *evalCtx) Value {
	var tmp [256]byte
	buf := appendFormattedTSV(tmp[:0], fusedArr, cur, ec)
	return SyntheticStringValue(ec.allocScratch(buf))
}

func appendCSVCell(dst []byte, v Value) []byte {
	switch v.kind {
	case KindMissing, KindNull:
		return dst
	case KindString:
		b := v.raw
		var sTmp [128]byte
		if v.hasEsc {
			var ok bool
			b, ok = v.StringBytes(sTmp[:0])
			if !ok {
				b = v.raw
			}
		}
		dst = append(dst, '"')
		if bytes.IndexByte(b, '"') < 0 {
			dst = append(dst, b...)
			return append(dst, '"')
		}
		start := 0
		for i := 0; i < len(b); i++ {
			if b[i] == '"' {
				if i > start {
					dst = append(dst, b[start:i]...)
				}
				dst = append(dst, '"', '"')
				start = i + 1
			}
		}
		if start < len(b) {
			dst = append(dst, b[start:]...)
		}
		return append(dst, '"')
	default:
		return v.AppendJSON(dst)
	}
}

func appendFormattedCSV(dst []byte, fusedArr *exprNode, cur Value, ec *evalCtx) []byte {
	if fusedArr != nil {
		for i, el := range fusedArr.arr {
			if i > 0 {
				dst = append(dst, ',')
			}
			dst = appendCSVCell(dst, evalNode(el, cur, ec))
		}
		return dst
	}
	if cur.kind == KindArray {
		first := true
		ForEachArrayElem(cur.raw, func(v Value) bool {
			if !first {
				dst = append(dst, ',')
			}
			first = false
			dst = appendCSVCell(dst, v)
			return true
		})
		return dst
	}
	return appendCSVCell(dst, cur)
}

func formatRowCSVStage(fusedArr *exprNode, cur Value, ec *evalCtx) Value {
	var tmp [256]byte
	buf := appendFormattedCSV(tmp[:0], fusedArr, cur, ec)
	return SyntheticStringValue(ec.allocScratch(buf))
}

// --- O(workers) Aggregations, Zero-Copy Group Tables, Vitter Algorithm L & 32B sortEntry ---

type aggAcc struct {
	count     int64
	numCount  int64
	skipCount int64
	sum       float64
	minVal    float64
	maxVal    float64
	skipW     float64
	rngState  uint64
	samples   []float64
	minRaw    Value
	maxRaw    Value
	hasVal    bool
	hasRaw    bool
	sorted    bool
}

func nextSplitMix64Raw(state *uint64) uint64 {
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func nextSplitMix64(state *uint64, limit uint64) uint64 {
	return nextSplitMix64Raw(state) % limit
}

// uniformOpen01 returns a uniform random float64 strictly in (0, 1).
func uniformOpen01(state *uint64) float64 {
	z := nextSplitMix64Raw(state)
	return float64(((z>>12)<<1)|1) * (1.0 / (1 << 53))
}

func (a *aggAcc) initVitterL() {
	a.skipW = math.Exp(math.Log(uniformOpen01(&a.rngState)) / float64(maxExactQuantile))
	a.drawVitterSkip()
}

func (a *aggAcc) advanceVitterL() {
	a.skipW *= math.Exp(math.Log(uniformOpen01(&a.rngState)) / float64(maxExactQuantile))
	a.drawVitterSkip()
}

func (a *aggAcc) drawVitterSkip() {
	denom := math.Log1p(-a.skipW)
	if denom >= 0 {
		a.skipCount = math.MaxInt64 / 2
		return
	}
	s := math.Floor(math.Log(uniformOpen01(&a.rngState)) / denom)
	if s <= 0 {
		a.skipCount = 0
	} else if s >= 1e15 {
		a.skipCount = math.MaxInt64 / 2
	} else {
		a.skipCount = int64(s)
	}
}

func (a *aggAcc) addSample(v float64, initCap int, wa *workerAgg) error {
	a.numCount++
	if len(a.samples) < maxExactQuantile {
		if a.samples == nil {
			if n := len(wa.samplePool); n > 0 {
				a.samples = wa.samplePool[n-1][:0]
				wa.samplePool[n-1] = nil
				wa.samplePool = wa.samplePool[:n-1]
			} else if initCap > 0 && (wa.maxMemory <= 0 || wa.maxMemory >= 4<<20) {
				if err := wa.chargeMem(int64(initCap * 8)); err != nil {
					return err
				}
				a.samples = make([]float64, 0, initCap)
			}
		}
		oldCap := cap(a.samples)
		a.samples = append(a.samples, v)
		if newCap := cap(a.samples); newCap > oldCap {
			if err := wa.chargeMem(int64((newCap - oldCap) * 8)); err != nil {
				return err
			}
		}
		if len(a.samples) == maxExactQuantile {
			a.initVitterL()
		}
		return nil
	}
	if a.skipCount > 0 {
		a.skipCount--
		return nil
	}
	idx := nextSplitMix64Raw(&a.rngState) & (maxExactQuantile - 1)
	a.samples[idx] = v
	a.advanceVitterL()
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
			if a.hasRaw {
				if a.minRaw.kind > KindNumber {
					a.minVal = other.minVal
					a.hasVal = true
					a.hasRaw = false
					a.minRaw = Value{}
				}
			} else if !a.hasVal || other.minVal < a.minVal {
				a.minVal = other.minVal
				a.hasVal = true
			}
		}
		if other.hasRaw {
			if a.hasVal {
				if other.minRaw.kind < KindNumber {
					a.hasVal = false
					a.minRaw = cloneValue(other.minRaw)
					a.hasRaw = true
				}
			} else if !a.hasRaw || compareValues(other.minRaw, a.minRaw) < 0 {
				a.minRaw = cloneValue(other.minRaw)
				a.hasRaw = true
			}
		}
	case aggMax:
		if other.hasVal {
			if a.hasRaw {
				if a.maxRaw.kind < KindNumber {
					a.maxVal = other.maxVal
					a.hasVal = true
					a.hasRaw = false
					a.maxRaw = Value{}
				}
			} else if !a.hasVal || other.maxVal > a.maxVal {
				a.maxVal = other.maxVal
				a.hasVal = true
			}
		}
		if other.hasRaw {
			if a.hasVal {
				if other.maxRaw.kind > KindNumber {
					a.hasVal = false
					a.maxRaw = cloneValue(other.maxRaw)
					a.hasRaw = true
				}
			} else if !a.hasRaw || compareValues(other.maxRaw, a.maxRaw) > 0 {
				a.maxRaw = cloneValue(other.maxRaw)
				a.hasRaw = true
			}
		}
	}
}

// selectQuantilePair finds order statistics s[lo] and s[hi] (0 <= lo <= hi < len(s), hi <= lo+1)
// in O(N) time using 3-way median-of-3 quickselect instead of a full O(N log N) sort.
func selectQuantilePair(s []float64, lo, hi int) (float64, float64) {
	left, right := 0, len(s)-1
	steps := 0
	for left < right {
		if steps++; steps > 64 {
			slices.Sort(s)
			return s[lo], s[hi]
		}
		mid := left + (right-left)>>1
		if s[mid] < s[left] {
			s[left], s[mid] = s[mid], s[left]
		}
		if s[right] < s[left] {
			s[left], s[right] = s[right], s[left]
		}
		if s[right] < s[mid] {
			s[mid], s[right] = s[right], s[mid]
		}
		pivot := s[mid]

		// 3-way Dutch National Flag partition: [left..lt-1] < pivot, [lt..gt] == pivot, [gt+1..right] > pivot
		lt, i, gt := left, left, right
		for i <= gt {
			v := s[i]
			if v < pivot {
				s[lt], s[i] = v, s[lt]
				lt++
				i++
			} else if v > pivot {
				s[i], s[gt] = s[gt], v
				gt--
			} else {
				i++
			}
		}
		if lo < lt {
			right = lt - 1
		} else if lo > gt {
			left = gt + 1
		} else {
			vLo := s[lo]
			if hi <= gt {
				return vLo, vLo
			}
			// By loop invariant, if hi == right+1 then s[right+1] is already min(s[right+1:]);
			// otherwise hi <= right and s[hi] is min(s[hi : right+1]).
			if hi > right {
				return vLo, s[hi]
			}
			minHi := s[hi]
			for k := hi + 1; k <= right; k++ {
				if s[k] < minHi {
					minHi = s[k]
				}
			}
			return vLo, minHi
		}
	}
	vLo := s[lo]
	if hi == lo {
		return vLo, vLo
	}
	return vLo, s[hi]
}

func (a *aggAcc) quantileValue(q float64) Value {
	n := len(a.samples)
	if n == 0 {
		return NullValue()
	}
	if n == 1 {
		return FloatValue(a.samples[0])
	}
	pos := q * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if hi >= n {
		hi = lo
	}
	if a.sorted {
		if lo == hi {
			return FloatValue(a.samples[lo])
		}
		frac := pos - float64(lo)
		return FloatValue(a.samples[lo]*(1-frac) + a.samples[hi]*frac)
	}
	vLo, vHi := selectQuantilePair(a.samples, lo, hi)
	if lo == hi {
		return FloatValue(vLo)
	}
	frac := pos - float64(lo)
	return FloatValue(vLo*(1-frac) + vHi*frac)
}

func (a *aggAcc) result(spec aggFieldSpec, allAccs []aggAcc, groupKey Value) Value {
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
		if a.hasVal && a.hasRaw {
			fv := FloatValue(a.minVal)
			if compareValues(fv, a.minRaw) <= 0 {
				return fv
			}
			return a.minRaw
		}
		if a.hasVal {
			return FloatValue(a.minVal)
		}
		if a.hasRaw {
			return a.minRaw
		}
		return NullValue()
	case aggMax:
		if a.hasVal && a.hasRaw {
			fv := FloatValue(a.maxVal)
			if compareValues(fv, a.maxRaw) >= 0 {
				return fv
			}
			return a.maxRaw
		}
		if a.hasVal {
			return FloatValue(a.maxVal)
		}
		if a.hasRaw {
			return a.maxRaw
		}
		return NullValue()
	case aggQuantile:
		if spec.quantileLeader >= 0 {
			return allAccs[spec.quantileLeader].quantileValue(spec.quantile)
		}
		return a.quantileValue(spec.quantile)
	default:
		return NullValue()
	}
}

type groupKeyKind uint8

const (
	gkNull groupKeyKind = iota
	gkBool
	gkNum
	gkStr
	gkOther
)

type groupBucket struct {
	kind         groupKeyKind
	touched      bool
	masterBktIdx int32
	numBits      uint64
	keyHash      uint64
	strKey       []byte
	keyVal       Value
	accs         []aggAcc
}

type strGroupSlot struct {
	hash     uint64
	keyBytes []byte
	bktIdx   int32
}

type numGroupSlot struct {
	bits        uint64
	bktIdxPlus1 int32
}

func hashGroupBytes64(b []byte) uint64 {
	n := len(b)
	seed := uint64(n) ^ 0xa0761d6478bd642f
	var a, x uint64
	switch {
	case n >= 8:
		a = binary.LittleEndian.Uint64(b[:8])
		x = binary.LittleEndian.Uint64(b[n-8:])
		if n > 16 {
			for i := 8; i+8 <= n-8; i += 8 {
				seed ^= binary.LittleEndian.Uint64(b[i:])
				hi, lo := bits.Mul64(seed, 0xe7037ed1a0b428db)
				seed = hi ^ lo
			}
		}
	case n >= 4:
		a = uint64(binary.LittleEndian.Uint32(b[:4]))
		x = uint64(binary.LittleEndian.Uint32(b[n-4:]))
	case n > 0:
		a = (uint64(b[0]) << 16) | (uint64(b[n>>1]) << 8) | uint64(b[n-1])
	}
	hi, lo := bits.Mul64(a^seed, x^0xe7037ed1a0b428db)
	h := hi ^ lo
	if h == 0 {
		return 1
	}
	return h
}

func hashUint64Key(u uint64) uint64 {
	u ^= u >> 30
	u *= 0xbf58476d1ce4e5b9
	u ^= u >> 27
	u *= 0x94d049bb133111eb
	return u ^ (u >> 31)
}

// 32-byte pointer-free (noscan) pre-decoded sort / reverse / limit entry.
const (
	sortRankNull uint32 = iota
	sortRankBool
	sortRankNum
	sortRankStr
	sortRankArr
	sortRankObj
)

const (
	metaArenaMask    uint32 = 0xFFFF
	metaRankShift           = 16
	metaValKindShift        = 19
	metaValFlagBit   uint32 = 1 << 22
	metaValCompact   uint32 = 1 << 23
	metaKeyBigInt    uint32 = 1 << 24
	metaKeyHasTail   uint32 = 1 << 25
	metaKeyLenShift         = 26
)

type sortEntry struct {
	orderKey uint64 // 8B: order-preserving IEEE-754 key or 8-byte big-endian string/JSON prefix
	tieKey   uint64 // 8B: (uint64(shardIdx) << 32) | uint64(seqIdx)
	valOff   uint32 // 4B: byte offset in arenas[arenaID]
	valLen   uint32 // 4B: byte length of value
	keyOff   uint32 // 4B: byte offset of key tail or exact int64 in arenas[arenaID]
	meta     uint32 // 4B: packed arenaID, sortRank, valKind, flags, and short key length
}

type shardRun struct {
	shardIdx int64
	start    int
	end      int
}

type workerAgg struct {
	st             *stage
	workerID       int
	shardIdx       int64
	seqNext        int
	maxMemory      int64
	memCharged     int64
	bktMetaCharged int64
	sharedMem      *atomic.Int64

	// stageAgg
	single []aggAcc

	// stageGroupBy: typed zero-copy open-addressed tables + flat accArena
	buckets     []groupBucket
	accArena    []aggAcc
	accSlab     []aggAcc
	samplePool  [][]float64
	nullBktIdx  int32
	boolBktIdx  [2]int32
	strSlots    []strGroupSlot
	strCount    int
	numSlots    []numGroupSlot
	numCount    int
	otherGroups map[string]int32

	// stageSortBy / stageReverse / stageLimit: 32B noscan entries + pointer-free byte slabs
	entries     []sortEntry
	arenas      [][]byte
	runs        []shardRun
	arenaCapSum int64
}

type aggCheckpoint struct {
	entriesLen   int
	numArenas    int
	lastArenaLen int
	runsLen      int
	lastRunEnd   int
}

func mixAggSeed64(shardIdx int64, keyHash uint64, specIdx int) uint64 {
	z := uint64(shardIdx)*0x9e3779b97f4a7c15 + keyHash*0xbf58476d1ce4e5b9 + uint64(specIdx+1)*0x94d049bb133111eb + 0x517cc1b727220a95
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	z ^= z >> 31
	if z == 0 {
		return 0x2545f4914f6cdd1d
	}
	return z
}

func groupKeySeedHash(kind groupKeyKind, numBits uint64, strKey []byte) uint64 {
	switch kind {
	case gkNull:
		return 0x1000000000000001
	case gkBool:
		return 0x2000000000000000 | (numBits & 1)
	case gkNum:
		return hashUint64Key(numBits) ^ 0x3000000000000003
	case gkStr:
		return hashGroupBytes64(strKey) ^ 0x4000000000000004
	default:
		return hashGroupBytes64(strKey) ^ 0x5000000000000005
	}
}

func newWorkerAgg(st *stage, workerID int, maxMem int64) *workerAgg {
	wa := &workerAgg{
		st:         st,
		workerID:   workerID,
		shardIdx:   int64(workerID),
		maxMemory:  maxMem,
		nullBktIdx: -1,
		boolBktIdx: [2]int32{-1, -1},
	}
	switch st.kind {
	case stageAgg:
		wa.single = make([]aggAcc, len(st.aggSpecs))
		for i := range wa.single {
			wa.single[i].rngState = mixAggSeed64(int64(workerID), 0, i)
		}
	}
	return wa
}

func (wa *workerAgg) releaseAllMem() {
	if wa.sharedMem != nil && wa.memCharged > 0 {
		wa.sharedMem.Add(-wa.memCharged)
	}
	wa.memCharged = 0
	wa.bktMetaCharged = 0
}

func (wa *workerAgg) arenaAndEntriesCapBytes() int64 {
	return wa.arenaCapSum + int64(cap(wa.entries))*32 + int64(cap(wa.runs))*24
}

func (wa *workerAgg) checkpoint() aggCheckpoint {
	cp := aggCheckpoint{
		entriesLen: len(wa.entries),
		numArenas:  len(wa.arenas),
		runsLen:    len(wa.runs),
	}
	if cp.numArenas > 0 {
		cp.lastArenaLen = len(wa.arenas[cp.numArenas-1])
	}
	if cp.runsLen > 0 {
		cp.lastRunEnd = wa.runs[cp.runsLen-1].end
	}
	return cp
}

func (wa *workerAgg) rollbackTo(cp aggCheckpoint) {
	if cp.entriesLen == 0 && cp.numArenas == 0 && cp.runsLen == 0 {
		wa.entries = nil
		wa.arenas = nil
		wa.runs = nil
		wa.arenaCapSum = 0
		wa.releaseAllMem()
		return
	}
	if cp.entriesLen <= len(wa.entries) {
		wa.entries = wa.entries[:cp.entriesLen]
	}
	if cp.numArenas <= len(wa.arenas) {
		for i := cp.numArenas; i < len(wa.arenas); i++ {
			wa.arenaCapSum -= int64(cap(wa.arenas[i]))
			wa.arenas[i] = nil
		}
		wa.arenas = wa.arenas[:cp.numArenas]
		if cp.numArenas > 0 && cp.lastArenaLen <= len(wa.arenas[cp.numArenas-1]) {
			wa.arenas[cp.numArenas-1] = wa.arenas[cp.numArenas-1][:cp.lastArenaLen]
		}
	}
	if cp.runsLen <= len(wa.runs) {
		wa.runs = wa.runs[:cp.runsLen]
		if cp.runsLen > 0 {
			wa.runs[cp.runsLen-1].end = cp.lastRunEnd
		}
	}
	retained := wa.arenaAndEntriesCapBytes()
	if delta := wa.memCharged - retained; delta > 0 {
		if wa.sharedMem != nil {
			wa.sharedMem.Add(-delta)
		}
		wa.memCharged = retained
	}
}

func (wa *workerAgg) appendFromSortOrReverse(src *workerAgg) error {
	if src == nil || src == wa || len(src.entries) == 0 {
		return nil
	}
	if len(wa.entries) == 0 && len(wa.arenas) == 0 && len(wa.runs) == 0 {
		wa.entries = src.entries
		wa.arenas = src.arenas
		wa.runs = src.runs
		wa.arenaCapSum = src.arenaCapSum
		if wa.sharedMem == src.sharedMem {
			wa.memCharged += src.memCharged
			src.memCharged = 0
		} else {
			srcCharged := src.memCharged
			src.releaseAllMem()
			if srcCharged > 0 {
				if err := wa.chargeMem(srcCharged); err != nil {
					return err
				}
			}
		}
		src.entries = nil
		src.arenas = nil
		src.runs = nil
		src.arenaCapSum = 0
		return nil
	}

	prevCap := wa.arenaAndEntriesCapBytes()

	type slabReloc struct {
		dstSlab uint32
		baseOff uint32
	}
	var stackReloc [4]slabReloc
	var relocs []slabReloc
	if len(src.arenas) <= len(stackReloc) {
		relocs = stackReloc[:len(src.arenas)]
	} else {
		relocs = make([]slabReloc, len(src.arenas))
	}
	for i, sl := range src.arenas {
		if len(sl) == 0 {
			relocs[i] = slabReloc{dstSlab: wa.currentSlabID(), baseOff: 0}
			continue
		}
		dstSid, off, _ := wa.arenaAppend(sl)
		if dstSid > metaArenaMask {
			return ErrLimitExceeded
		}
		relocs[i] = slabReloc{dstSlab: dstSid, baseOff: off}
	}

	entryBase := len(wa.entries)
	wa.entries = append(wa.entries, src.entries...)
	if len(src.arenas) > 0 {
		defSlab := wa.currentSlabID() & metaArenaMask
		for i := entryBase; i < len(wa.entries); i++ {
			e := &wa.entries[i]
			localID := int(e.meta & metaArenaMask)
			if localID < len(relocs) {
				rl := relocs[localID]
				if e.valLen > 0 {
					e.valOff += rl.baseOff
				}
				if (e.meta & (metaKeyHasTail | metaKeyBigInt)) != 0 {
					e.keyOff += rl.baseOff
				}
				e.meta = (e.meta &^ metaArenaMask) | (rl.dstSlab & metaArenaMask)
			} else {
				e.meta = (e.meta &^ metaArenaMask) | defSlab
			}
		}
	} else {
		defSlab := wa.currentSlabID() & metaArenaMask
		for i := entryBase; i < len(wa.entries); i++ {
			wa.entries[i].meta = (wa.entries[i].meta &^ metaArenaMask) | defSlab
		}
	}

	if wa.st.kind == stageReverse {
		for _, rn := range src.runs {
			if rn.end > rn.start {
				wa.runs = append(wa.runs, shardRun{
					shardIdx: rn.shardIdx,
					start:    entryBase + rn.start,
					end:      entryBase + rn.end,
				})
			}
		}
	}

	src.entries = nil
	src.arenas = nil
	src.runs = nil
	src.arenaCapSum = 0
	src.releaseAllMem()

	if newCap := wa.arenaAndEntriesCapBytes(); newCap > prevCap {
		if err := wa.chargeMem(newCap - prevCap); err != nil {
			return err
		}
	}
	return nil
}

func (wa *workerAgg) resetForAggShard(shardIdx int64) {
	wa.shardIdx = shardIdx
	wa.seqNext = 0
	switch wa.st.kind {
	case stageAgg:
		var retained int64
		for i := range wa.single {
			var s []float64
			if wa.single[i].samples != nil {
				s = wa.single[i].samples[:0]
				retained += int64(cap(s) * 8)
			}
			wa.single[i] = aggAcc{
				rngState: mixAggSeed64(shardIdx, 0, i),
				samples:  s,
			}
		}
		if rel := wa.memCharged - retained; rel > 0 && wa.sharedMem != nil {
			wa.sharedMem.Add(-rel)
		}
		wa.memCharged = retained

	case stageGroupBy:
		if len(wa.buckets) > 0 && len(wa.buckets) <= 64 {
			retained := wa.bktMetaCharged
			for _, s := range wa.samplePool {
				retained += int64(cap(s) * 8)
			}
			for bi := range wa.buckets {
				bkt := &wa.buckets[bi]
				bkt.touched = false
				kh := bkt.keyHash
				accs := bkt.accs
				for i := range accs {
					var s []float64
					if accs[i].samples != nil {
						s = accs[i].samples[:0]
						retained += int64(cap(s) * 8)
					}
					accs[i] = aggAcc{
						rngState: mixAggSeed64(shardIdx, kh, i),
						samples:  s,
					}
				}
			}
			if rel := wa.memCharged - retained; rel > 0 && wa.sharedMem != nil {
				wa.sharedMem.Add(-rel)
			}
			wa.memCharged = retained
			return
		}
		var retained int64
		for _, s := range wa.samplePool {
			retained += int64(cap(s) * 8)
		}
		for bi := range wa.buckets {
			accs := wa.buckets[bi].accs
			for i := range accs {
				if s := accs[i].samples; s != nil && len(wa.samplePool) < 64 {
					wa.samplePool = append(wa.samplePool, s[:0])
					retained += int64(cap(s) * 8)
				}
			}
			wa.buckets[bi] = groupBucket{}
		}
		wa.buckets = wa.buckets[:0]
		wa.bktMetaCharged = 0
		if wa.accSlab != nil {
			wa.accArena = wa.accSlab[:0]
		} else {
			wa.accArena = nil
		}
		wa.nullBktIdx = -1
		wa.boolBktIdx = [2]int32{-1, -1}
		if wa.strCount > 0 {
			clear(wa.strSlots)
			wa.strCount = 0
		}
		if wa.numCount > 0 {
			clear(wa.numSlots)
			wa.numCount = 0
		}
		if len(wa.otherGroups) > 0 {
			clear(wa.otherGroups)
		}
		if rel := wa.memCharged - retained; rel > 0 && wa.sharedMem != nil {
			wa.sharedMem.Add(-rel)
		}
		wa.memCharged = retained
	}
}

func (wa *workerAgg) beginShard(shardIdx int64) {
	if wa.st.kind == stageAgg || wa.st.kind == stageGroupBy {
		wa.shardIdx = shardIdx
		wa.seqNext = 0
		if wa.st.kind == stageAgg {
			for i := range wa.single {
				if wa.single[i].count == 0 && wa.single[i].numCount == 0 && !wa.single[i].hasVal && !wa.single[i].hasRaw {
					wa.single[i].rngState = mixAggSeed64(shardIdx, 0, i)
				}
			}
		}
		return
	}
	if wa.st.kind == stageReverse && len(wa.runs) > 0 {
		wa.runs[len(wa.runs)-1].end = len(wa.entries)
	}
	wa.shardIdx = shardIdx
	wa.seqNext = 0
	if wa.st.kind == stageReverse {
		wa.runs = append(wa.runs, shardRun{shardIdx: shardIdx, start: len(wa.entries), end: len(wa.entries)})
	}
}

func (wa *workerAgg) collectedCount() int {
	return len(wa.entries)
}

func cloneValue(v Value) Value {
	if len(v.raw) > 0 {
		v.raw = bytes.Clone(v.raw)
	}
	return v
}

func normalizeCSVValueForClone(v Value) Value {
	if v.kind == KindString && v.isCSV {
		plain := v.raw
		var sTmp [128]byte
		if v.hasEsc {
			plain, _ = v.StringBytes(sTmp[:0])
		}
		return SyntheticStringValue(bytes.Clone(plain))
	}
	return cloneValue(v)
}

func (wa *workerAgg) chargeMem(delta int64) error {
	if delta <= 0 {
		return nil
	}
	if wa.sharedMem != nil {
		cur := wa.sharedMem.Add(delta)
		wa.memCharged += delta
		if wa.maxMemory > 0 && cur > wa.maxMemory {
			return ErrLimitExceeded
		}
		return nil
	}
	return nil
}

func (wa *workerAgg) allocAccSlice(keyHash uint64) []aggAcc {
	k := len(wa.st.aggSpecs)
	if k == 0 {
		return nil
	}
	if cap(wa.accArena)-len(wa.accArena) < k {
		chunk := max(64*k, k)
		slab := make([]aggAcc, 0, chunk)
		if wa.accSlab == nil {
			wa.accSlab = slab
		}
		wa.accArena = slab
	}
	off := len(wa.accArena)
	wa.accArena = wa.accArena[:off+k]
	accs := wa.accArena[off : off+k]
	for i := range accs {
		accs[i] = aggAcc{rngState: mixAggSeed64(wa.shardIdx, keyHash, i)}
	}
	return accs
}

func (wa *workerAgg) newGroupBucket(kind groupKeyKind, numBits uint64, strKey []byte, kv Value, keyBytesCharge int) (*groupBucket, int32, error) {
	metaBytes := int64(128 + keyBytesCharge + len(wa.st.aggSpecs)*64)
	if err := wa.chargeMem(metaBytes); err != nil {
		return nil, 0, err
	}
	wa.bktMetaCharged += metaBytes
	keyHash := groupKeySeedHash(kind, numBits, strKey)
	idx := int32(len(wa.buckets))
	wa.buckets = append(wa.buckets, groupBucket{
		kind:         kind,
		masterBktIdx: -1,
		numBits:      numBits,
		keyHash:      keyHash,
		strKey:       strKey,
		keyVal:       normalizeCSVValueForClone(kv),
		accs:         wa.allocAccSlice(keyHash),
	})
	return &wa.buckets[idx], idx, nil
}

func (wa *workerAgg) lookupOrCreateStrGroup(plain []byte, kv Value) (*groupBucket, int32, error) {
	if len(wa.strSlots) == 0 {
		wa.strSlots = make([]strGroupSlot, 128)
	} else if (wa.strCount+1)*2 > len(wa.strSlots) {
		newSlots := make([]strGroupSlot, len(wa.strSlots)*2)
		mask := uint64(len(newSlots) - 1)
		for i := range wa.strSlots {
			sl := wa.strSlots[i]
			if sl.hash == 0 {
				continue
			}
			pos := sl.hash & mask
			for newSlots[pos].hash != 0 {
				pos = (pos + 1) & mask
			}
			newSlots[pos] = sl
		}
		wa.strSlots = newSlots
	}

	h := hashGroupBytes64(plain)
	mask := uint64(len(wa.strSlots) - 1)
	pos := h & mask
	for {
		sl := &wa.strSlots[pos]
		if sl.hash == 0 {
			ownedKey := bytes.Clone(plain)
			bkt, idx, err := wa.newGroupBucket(gkStr, 0, ownedKey, kv, len(ownedKey))
			if err != nil {
				return nil, 0, err
			}
			sl.hash = h
			sl.keyBytes = ownedKey
			sl.bktIdx = idx
			wa.strCount++
			return bkt, idx, nil
		}
		if sl.hash == h && bytes.Equal(sl.keyBytes, plain) {
			return &wa.buckets[sl.bktIdx], sl.bktIdx, nil
		}
		pos = (pos + 1) & mask
	}
}

func (wa *workerAgg) lookupOrCreateNumGroup(fBits uint64, kv Value) (*groupBucket, int32, error) {
	if len(wa.numSlots) == 0 {
		wa.numSlots = make([]numGroupSlot, 128)
	} else if (wa.numCount+1)*2 > len(wa.numSlots) {
		newSlots := make([]numGroupSlot, len(wa.numSlots)*2)
		mask := uint64(len(newSlots) - 1)
		for i := range wa.numSlots {
			sl := wa.numSlots[i]
			if sl.bktIdxPlus1 == 0 {
				continue
			}
			pos := hashUint64Key(sl.bits) & mask
			for newSlots[pos].bktIdxPlus1 != 0 {
				pos = (pos + 1) & mask
			}
			newSlots[pos] = sl
		}
		wa.numSlots = newSlots
	}

	mask := uint64(len(wa.numSlots) - 1)
	pos := hashUint64Key(fBits) & mask
	for {
		sl := &wa.numSlots[pos]
		if sl.bktIdxPlus1 == 0 {
			bkt, idx, err := wa.newGroupBucket(gkNum, fBits, nil, kv, 8)
			if err != nil {
				return nil, 0, err
			}
			sl.bits = fBits
			sl.bktIdxPlus1 = idx + 1
			wa.numCount++
			return bkt, idx, nil
		}
		if sl.bits == fBits {
			idx := sl.bktIdxPlus1 - 1
			return &wa.buckets[idx], idx, nil
		}
		pos = (pos + 1) & mask
	}
}

func (wa *workerAgg) lookupOrCreateOtherGroup(key []byte, kv Value) (*groupBucket, int32, error) {
	if wa.otherGroups == nil {
		wa.otherGroups = make(map[string]int32, 16)
	}
	if idx, ok := wa.otherGroups[string(key)]; ok {
		return &wa.buckets[idx], idx, nil
	}
	owned := bytes.Clone(key)
	bkt, idx, err := wa.newGroupBucket(gkOther, 0, owned, kv, len(owned))
	if err != nil {
		return nil, 0, err
	}
	wa.otherGroups[string(owned)] = idx
	return bkt, idx, nil
}

func (wa *workerAgg) resolveGroupBucket(kv Value) (*groupBucket, error) {
	switch kv.kind {
	case KindString:
		if !kv.hasEsc {
			bkt, _, err := wa.lookupOrCreateStrGroup(kv.raw, kv)
			return bkt, err
		}
		var sBuf [128]byte
		b, ok := kv.StringBytes(sBuf[:0])
		if !ok {
			b = kv.raw
		}
		bkt, _, err := wa.lookupOrCreateStrGroup(b, kv)
		return bkt, err

	case KindNumber:
		if !kv.hasNum && len(kv.raw) >= 16 {
			if iv, okI := parsePureInt64(kv.raw); okI && (iv > 9007199254740992 || iv < -9007199254740992) {
				var iBuf [32]byte
				kb := append(iBuf[:0], '#')
				kb = strconv.AppendInt(kb, iv, 10)
				bkt, _, err := wa.lookupOrCreateOtherGroup(kb, kv)
				return bkt, err
			}
		}
		if f, okF := kv.Float64(); okF {
			bkt, _, err := wa.lookupOrCreateNumGroup(math.Float64bits(f+0.0), kv)
			return bkt, err
		}
		var nBuf [64]byte
		kb := append(nBuf[:0], 'N')
		kb = append(kb, kv.raw...)
		bkt, _, err := wa.lookupOrCreateOtherGroup(kb, kv)
		return bkt, err

	case KindMissing, KindNull:
		if wa.nullBktIdx >= 0 {
			return &wa.buckets[wa.nullBktIdx], nil
		}
		bkt, idx, err := wa.newGroupBucket(gkNull, 0, nil, NullValue(), 1)
		if err != nil {
			return nil, err
		}
		wa.nullBktIdx = idx
		return bkt, nil

	case KindBool:
		bi := 0
		if kv.boolVal {
			bi = 1
		}
		if wa.boolBktIdx[bi] >= 0 {
			return &wa.buckets[wa.boolBktIdx[bi]], nil
		}
		bkt, idx, err := wa.newGroupBucket(gkBool, uint64(bi), nil, kv, 1)
		if err != nil {
			return nil, err
		}
		wa.boolBktIdx[bi] = idx
		return bkt, nil

	default:
		var cBuf [128]byte
		kb := append(cBuf[:0], byte('0'+kv.kind))
		kb = appendCanonicalCompositeKey(kb, kv)
		bkt, _, err := wa.lookupOrCreateOtherGroup(kb, kv)
		return bkt, err
	}
}

func appendCanonicalCompositeKey(dst []byte, v Value) []byte {
	switch v.kind {
	case KindMissing, KindNull:
		return append(dst, "null"...)
	case KindBool:
		if v.boolVal {
			return append(dst, "true"...)
		}
		return append(dst, "false"...)
	case KindNumber:
		if !v.hasNum && len(v.raw) >= 16 {
			if iv, okI := parsePureInt64(v.raw); okI && (iv > 9007199254740992 || iv < -9007199254740992) {
				return strconv.AppendInt(dst, iv, 10)
			}
		}
		if f, okF := v.Float64(); okF {
			if f == 0 {
				return append(dst, '0')
			}
			return strconv.AppendFloat(dst, f, 'g', -1, 64)
		}
		return v.AppendJSON(dst)
	case KindString:
		var sTmp [128]byte
		plain, ok := v.StringBytes(sTmp[:0])
		if !ok {
			plain = v.raw
		}
		return appendQuotedJSONString(dst, plain)
	case KindArray:
		dst = append(dst, '[')
		first := true
		ForEachArrayElem(v.raw, func(el Value) bool {
			if !first {
				dst = append(dst, ',')
			}
			first = false
			dst = appendCanonicalCompositeKey(dst, el)
			return true
		})
		return append(dst, ']')
	case KindObject:
		var stackM [16]objMember
		var scratchK [256]byte
		members := collectUniqueObjectMembers(v.raw, stackM[:0], scratchK[:0])
		slices.SortFunc(members, func(x, y objMember) int { return bytes.Compare(x.key, y.key) })
		dst = append(dst, '{')
		for i, m := range members {
			if i > 0 {
				dst = append(dst, ',')
			}
			dst = appendQuotedJSONString(dst, m.key)
			dst = append(dst, ':')
			dst = appendCanonicalCompositeKey(dst, m.val)
		}
		return append(dst, '}')
	default:
		return v.AppendJSON(dst)
	}
}

func (wa *workerAgg) currentSlabID() uint32 {
	if len(wa.arenas) == 0 {
		return 0
	}
	return uint32(len(wa.arenas) - 1)
}

func (wa *workerAgg) ensureArenaRoom(need int) uint32 {
	if len(wa.arenas) == 0 {
		initCap := max(64<<10, need*2)
		if wa.maxMemory > 0 {
			initCap = int(min(int64(initCap), max(int64(max(16, need)), wa.maxMemory/16)))
		}
		s := make([]byte, 0, initCap)
		wa.arenas = [][]byte{s}
		wa.arenaCapSum += int64(cap(s))
		return 0
	}
	last := len(wa.arenas) - 1
	if need > 0 && uint64(len(wa.arenas[last]))+uint64(need) > math.MaxUint32 {
		shift := min(len(wa.arenas), 14)
		growCap := max((64<<10)<<shift, need)
		if wa.maxMemory > 0 {
			growCap = int(min(int64(growCap), max(int64(max(16, need)), wa.maxMemory/4)))
		}
		s := make([]byte, 0, growCap)
		wa.arenas = append(wa.arenas, s)
		wa.arenaCapSum += int64(cap(s))
		last = len(wa.arenas) - 1
	}
	return uint32(last)
}

func (wa *workerAgg) arenaAppend(b []byte) (slabID uint32, off, length uint32) {
	if len(b) == 0 {
		return wa.currentSlabID(), 0, 0
	}
	sid := wa.ensureArenaRoom(len(b))
	cur := wa.arenas[sid]
	oldC := cap(cur)
	start := uint32(len(cur))
	cur = append(cur, b...)
	if newC := cap(cur); newC != oldC {
		wa.arenaCapSum += int64(newC - oldC)
	}
	wa.arenas[sid] = cur
	return sid, start, uint32(len(b))
}

func (wa *workerAgg) packArenaValue(v Value) (slabID, valOff, valLen, valMeta uint32) {
	if v.kind == KindString && v.isCSV {
		plain := v.raw
		var sTmp [128]byte
		if v.hasEsc {
			plain, _ = v.StringBytes(sTmp[:0])
		}
		sid, off, ln := wa.arenaAppend(plain)
		return sid, off, ln, uint32(KindString) << metaValKindShift
	}

	switch v.kind {
	case KindMissing, KindNull:
		return wa.currentSlabID(), 0, 0, uint32(KindNull) << metaValKindShift
	case KindBool:
		m := uint32(KindBool) << metaValKindShift
		if v.boolVal {
			m |= metaValFlagBit
		}
		return wa.currentSlabID(), 0, 0, m
	case KindNumber:
		if len(v.raw) > 0 && (!v.hasNum || v.isCSV) {
			sid, off, ln := wa.arenaAppend(v.raw)
			return sid, off, ln, uint32(KindNumber) << metaValKindShift
		}
		var nTmp [32]byte
		nb := v.AppendJSON(nTmp[:0])
		if bytes.Equal(nb, []byte("null")) {
			return wa.currentSlabID(), 0, 0, uint32(KindNull) << metaValKindShift
		}
		sid, off, ln := wa.arenaAppend(nb)
		return sid, off, ln, uint32(KindNumber) << metaValKindShift
	case KindString:
		sid, off, ln := wa.arenaAppend(v.raw)
		m := uint32(KindString) << metaValKindShift
		if v.hasEsc {
			m |= metaValFlagBit
		}
		return sid, off, ln, m
	default:
		sid, off, ln := wa.arenaAppend(v.raw)
		m := uint32(v.kind) << metaValKindShift
		if v.isCompact {
			m |= metaValCompact
		}
		return sid, off, ln, m
	}
}

func unpackArenaValue(e sortEntry, arenas [][]byte) Value {
	vk := Kind((e.meta >> metaValKindShift) & 7)
	switch vk {
	case KindMissing, KindNull:
		return NullValue()
	case KindBool:
		return BoolValue((e.meta & metaValFlagBit) != 0)
	case KindNumber:
		slab := arenas[e.meta&metaArenaMask]
		return Value{kind: KindNumber, raw: slab[e.valOff : e.valOff+e.valLen]}
	case KindString:
		var raw []byte
		if e.valLen > 0 {
			slab := arenas[e.meta&metaArenaMask]
			raw = slab[e.valOff : e.valOff+e.valLen]
		}
		return Value{kind: KindString, raw: raw, hasEsc: (e.meta & metaValFlagBit) != 0}
	default:
		var raw []byte
		if e.valLen > 0 {
			slab := arenas[e.meta&metaArenaMask]
			raw = slab[e.valOff : e.valOff+e.valLen]
		}
		return Value{kind: vk, raw: raw, isCompact: (e.meta & metaValCompact) != 0}
	}
}

func float64OrderKey(f float64) uint64 {
	if f == 0 {
		f = 0
	}
	u := math.Float64bits(f)
	if (u & (1 << 63)) != 0 {
		return ^u
	}
	return u ^ (1 << 63)
}

func orderKeyToFloat64(k uint64) float64 {
	if (k & (1 << 63)) != 0 {
		return math.Float64frombits(k ^ (1 << 63))
	}
	return math.Float64frombits(^k)
}

func packBigEndianPrefix8(b []byte) uint64 {
	if len(b) >= 8 {
		return binary.BigEndian.Uint64(b[:8])
	}
	var buf [8]byte
	copy(buf[:], b)
	return binary.BigEndian.Uint64(buf[:])
}

func (wa *workerAgg) encodeBytesSortKey(b []byte, rank, valSlab uint32) (orderKey uint64, keyOff, keyMeta uint32) {
	keyMeta = rank << metaRankShift
	if rank == sortRankArr || rank == sortRankObj {
		var hdr [4]byte
		binary.LittleEndian.PutUint32(hdr[:], uint32(len(b)))
		cur := wa.arenas[valSlab]
		oldC := cap(cur)
		keyOff = uint32(len(cur))
		cur = append(cur, hdr[:]...)
		cur = append(cur, b...)
		if newC := cap(cur); newC != oldC {
			wa.arenaCapSum += int64(newC - oldC)
		}
		wa.arenas[valSlab] = cur
		return 0, keyOff, keyMeta | metaKeyHasTail | valSlab
	}
	orderKey = packBigEndianPrefix8(b)
	if len(b) <= 8 {
		keyMeta |= uint32(len(b)) << metaKeyLenShift
		return orderKey, 0, keyMeta
	}
	// Caller pre-reserved 4+len(tail) bytes in wa.arenas[valSlab] before packing val!
	tail := b[8:]
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(tail)))
	cur := wa.arenas[valSlab]
	oldC := cap(cur)
	keyOff = uint32(len(cur))
	cur = append(cur, hdr[:]...)
	cur = append(cur, tail...)
	if newC := cap(cur); newC != oldC {
		wa.arenaCapSum += int64(newC - oldC)
	}
	wa.arenas[valSlab] = cur
	return orderKey, keyOff, keyMeta | metaKeyHasTail | valSlab
}

func (wa *workerAgg) buildSortEntry(cur, kv Value) sortEntry {
	tie := (uint64(uint32(wa.shardIdx)) << 32) | uint64(uint32(wa.seqNext))
	wa.seqNext++

	// Pre-format key bytes before slab rollover check so val and key always share the exact same arena slab ID.
	var keyBytes []byte
	var keyRank uint32
	var numKey float64
	var hasNumKey bool
	var bigIntVal int64
	var hasBigInt bool
	var sTmp [128]byte
	var jTmp [128]byte

	prepareNumberKey := func(raw []byte, f float64) {
		hasNumKey = true
		numKey = f
		if len(raw) >= 16 {
			if iv, okI := parsePureInt64(raw); okI && (iv > 9007199254740992 || iv < -9007199254740992) {
				hasBigInt = true
				bigIntVal = iv
				numKey = float64(iv)
			}
		}
	}

	switch kv.kind {
	case KindMissing, KindNull:
		keyRank = sortRankNull
	case KindBool:
		keyRank = sortRankBool
	case KindNumber:
		if f, okF := kv.Float64(); okF {
			var raw []byte
			if !kv.hasNum {
				raw = kv.raw
			}
			prepareNumberKey(raw, f)
		} else {
			keyRank = sortRankNull
		}
	case KindString:
		keyBytes = kv.raw
		if kv.hasEsc {
			keyBytes, _ = kv.StringBytes(sTmp[:0])
		}
		keyRank = sortRankStr
	case KindArray:
		keyBytes = kv.AppendJSON(jTmp[:0])
		keyRank = sortRankArr
	default:
		keyBytes = kv.AppendJSON(jTmp[:0])
		keyRank = sortRankObj
	}

	keyArenaNeed := 0
	if hasBigInt {
		keyArenaNeed = 8
	} else if keyRank == sortRankArr || keyRank == sortRankObj {
		keyArenaNeed = 4 + len(keyBytes)
	} else if len(keyBytes) > 8 {
		keyArenaNeed = 4 + (len(keyBytes) - 8)
	}
	valArenaBound := len(cur.raw) + 32
	if keyArenaNeed > 0 || len(wa.arenas) > 0 {
		wa.ensureArenaRoom(valArenaBound + keyArenaNeed)
	}

	valSlab, valOff, valLen, valMeta := wa.packArenaValue(cur)

	var orderKey uint64
	var keyOff, keyMeta uint32
	if hasNumKey {
		orderKey = float64OrderKey(numKey)
		if hasBigInt {
			var ib [8]byte
			binary.LittleEndian.PutUint64(ib[:], uint64(bigIntVal))
			curS := wa.arenas[valSlab]
			oldC := cap(curS)
			keyOff = uint32(len(curS))
			curS = append(curS, ib[:]...)
			if newC := cap(curS); newC != oldC {
				wa.arenaCapSum += int64(newC - oldC)
			}
			wa.arenas[valSlab] = curS
			keyMeta = (sortRankNum << metaRankShift) | metaKeyBigInt
		} else {
			keyMeta = sortRankNum << metaRankShift
		}
	} else if keyRank == sortRankBool {
		if kv.boolVal {
			orderKey = 1
		}
		keyMeta = sortRankBool << metaRankShift
	} else if keyRank == sortRankNull {
		keyMeta = sortRankNull << metaRankShift
	} else {
		orderKey, keyOff, keyMeta = wa.encodeBytesSortKey(keyBytes, keyRank, valSlab)
	}

	return sortEntry{
		orderKey: orderKey,
		tieKey:   tie,
		valOff:   valOff,
		valLen:   valLen,
		keyOff:   keyOff,
		meta:     (valSlab & metaArenaMask) | valMeta | (keyMeta &^ metaArenaMask),
	}
}

func compareSortEntrySlow(a, b sortEntry, arenas [][]byte) int {
	rank := (a.meta >> metaRankShift) & 7
	if rank == sortRankArr || rank == sortRankObj {
		slabA := arenas[a.meta&metaArenaMask]
		lenA := binary.LittleEndian.Uint32(slabA[a.keyOff : a.keyOff+4])
		rawA := slabA[a.keyOff+4 : a.keyOff+4+lenA]
		slabB := arenas[b.meta&metaArenaMask]
		lenB := binary.LittleEndian.Uint32(slabB[b.keyOff : b.keyOff+4])
		rawB := slabB[b.keyOff+4 : b.keyOff+4+lenB]
		if rank == sortRankArr {
			return compareArrays(rawA, rawB)
		}
		return compareObjects(rawA, rawB)
	}
	if rank == sortRankNum {
		var ia, ib int64
		if (a.meta & metaKeyBigInt) != 0 {
			slabA := arenas[a.meta&metaArenaMask]
			ia = int64(binary.LittleEndian.Uint64(slabA[a.keyOff : a.keyOff+8]))
		} else {
			fa := orderKeyToFloat64(a.orderKey)
			if fa >= 9223372036854775808.0 {
				return 1
			}
			ia = int64(fa)
		}
		if (b.meta & metaKeyBigInt) != 0 {
			slabB := arenas[b.meta&metaArenaMask]
			ib = int64(binary.LittleEndian.Uint64(slabB[b.keyOff : b.keyOff+8]))
		} else {
			fb := orderKeyToFloat64(b.orderKey)
			if fb >= 9223372036854775808.0 {
				return -1
			}
			ib = int64(fb)
		}
		return cmp.Compare(ia, ib)
	}

	aHasTail := (a.meta & metaKeyHasTail) != 0
	bHasTail := (b.meta & metaKeyHasTail) != 0
	aLen8 := aHasTail || ((a.meta>>metaKeyLenShift)&15) == 8
	bLen8 := bHasTail || ((b.meta>>metaKeyLenShift)&15) == 8
	if !aLen8 || !bLen8 {
		la := (a.meta >> metaKeyLenShift) & 15
		lb := (b.meta >> metaKeyLenShift) & 15
		if aLen8 {
			la = 9
		}
		if bLen8 {
			lb = 9
		}
		return cmp.Compare(la, lb)
	}
	var tailA, tailB []byte
	if aHasTail {
		slabA := arenas[a.meta&metaArenaMask]
		tLen := binary.LittleEndian.Uint32(slabA[a.keyOff : a.keyOff+4])
		tailA = slabA[a.keyOff+4 : a.keyOff+4+tLen]
	}
	if bHasTail {
		slabB := arenas[b.meta&metaArenaMask]
		tLen := binary.LittleEndian.Uint32(slabB[b.keyOff : b.keyOff+4])
		tailB = slabB[b.keyOff+4 : b.keyOff+4+tLen]
	}
	return bytes.Compare(tailA, tailB)
}

func (wa *workerAgg) add(cur Value, ec *evalCtx) error {
	switch wa.st.kind {
	case stageAgg:
		return wa.updateAccs(wa.single, 8192, cur, ec)

	case stageGroupBy:
		kv := evalNode(wa.st.expr, cur, ec)
		bkt, err := wa.resolveGroupBucket(kv)
		if err != nil {
			return err
		}
		bkt.touched = true
		return wa.updateAccs(bkt.accs, 64, cur, ec)

	case stageSortBy:
		kv := evalNode(wa.st.expr, cur, ec)
		if wa.maxMemory > 0 && int64(32+len(cur.raw)+len(kv.raw)) > wa.maxMemory {
			return ErrLimitExceeded
		}
		prevCap := wa.arenaAndEntriesCapBytes()
		wa.entries = append(wa.entries, wa.buildSortEntry(cur, kv))
		if len(wa.arenas) > int(metaArenaMask)+1 {
			return ErrLimitExceeded
		}
		if newCap := wa.arenaAndEntriesCapBytes(); newCap > prevCap {
			if err := wa.chargeMem(newCap - prevCap); err != nil {
				return err
			}
		}

	case stageReverse:
		if wa.maxMemory > 0 && int64(32+len(cur.raw)) > wa.maxMemory {
			return ErrLimitExceeded
		}
		prevCap := wa.arenaAndEntriesCapBytes()
		if len(wa.runs) == 0 {
			wa.runs = append(wa.runs, shardRun{shardIdx: wa.shardIdx, start: 0})
		}
		tie := (uint64(uint32(wa.shardIdx)) << 32) | uint64(uint32(wa.seqNext))
		wa.seqNext++
		valSlab, valOff, valLen, valMeta := wa.packArenaValue(cur)
		if valSlab > metaArenaMask {
			return ErrLimitExceeded
		}
		wa.entries = append(wa.entries, sortEntry{
			tieKey: tie,
			valOff: valOff,
			valLen: valLen,
			meta:   (valSlab & metaArenaMask) | valMeta,
		})
		wa.runs[len(wa.runs)-1].end = len(wa.entries)
		if newCap := wa.arenaAndEntriesCapBytes(); newCap > prevCap {
			if err := wa.chargeMem(newCap - prevCap); err != nil {
				return err
			}
		}

	case stageLimit:
		if len(wa.entries) >= wa.st.limitN {
			return nil
		}
		if wa.maxMemory > 0 && int64(32+len(cur.raw)) > wa.maxMemory {
			return ErrLimitExceeded
		}
		prevCap := wa.arenaAndEntriesCapBytes()
		tie := (uint64(uint32(wa.shardIdx)) << 32) | uint64(uint32(wa.seqNext))
		wa.seqNext++
		valSlab, valOff, valLen, valMeta := wa.packArenaValue(cur)
		if valSlab > metaArenaMask {
			return ErrLimitExceeded
		}
		wa.entries = append(wa.entries, sortEntry{
			tieKey: tie,
			valOff: valOff,
			valLen: valLen,
			meta:   (valSlab & metaArenaMask) | valMeta,
		})
		if newCap := wa.arenaAndEntriesCapBytes(); newCap > prevCap {
			if err := wa.chargeMem(newCap - prevCap); err != nil {
				return err
			}
		}
	}
	return nil
}

// updateAccs updates all accumulators in accs, deduplicating shared expression evaluations & quantile reservoirs.
func (wa *workerAgg) updateAccs(accs []aggAcc, sampleInitCap int, cur Value, ec *evalCtx) error {
	var stackVals [16]Value
	var stackFloats [16]float64
	var stackFloatState [16]uint8 // 0 = unparsed, 1 = not float, 2 = valid float

	distinct := wa.st.distinctAggArgs
	var dynVals []Value
	var dynFloats []float64
	var dynFloatState []uint8
	argVals := stackVals[:0]
	argFloats := stackFloats[:0]
	argState := stackFloatState[:0]
	if len(distinct) <= 16 {
		argVals = stackVals[:len(distinct)]
		argFloats = stackFloats[:len(distinct)]
		argState = stackFloatState[:len(distinct)]
		for i, expr := range distinct {
			argVals[i] = evalNode(expr, cur, ec)
		}
	} else {
		dynVals = make([]Value, len(distinct))
		dynFloats = make([]float64, len(distinct))
		dynFloatState = make([]uint8, len(distinct))
		argVals = dynVals
		argFloats = dynFloats
		argState = dynFloatState
		for i, expr := range distinct {
			argVals[i] = evalNode(expr, cur, ec)
		}
	}

	getFloat := func(g int16) (float64, bool) {
		st := argState[g]
		if st != 0 {
			return argFloats[g], st == 2
		}
		f, ok := argVals[g].Float64()
		if ok {
			argFloats[g] = f
			argState[g] = 2
			return f, true
		}
		argState[g] = 1
		return 0, false
	}

	for i := range wa.st.aggSpecs {
		spec := &wa.st.aggSpecs[i]
		acc := &accs[i]
		switch spec.op {
		case aggGroupKey:
			continue
		case aggCount:
			if spec.argGroup < 0 {
				acc.count++
			} else if !argVals[spec.argGroup].IsNull() {
				acc.count++
			}
		case aggSum, aggAvg:
			if f, ok := getFloat(spec.argGroup); ok {
				acc.sum += f
				acc.numCount++
			}
		case aggMin:
			av := argVals[spec.argGroup]
			if av.IsNull() {
				continue
			}
			if f, ok := getFloat(spec.argGroup); ok && av.kind == KindNumber {
				if !acc.hasRaw {
					if !acc.hasVal || f < acc.minVal {
						acc.minVal = f
						acc.hasVal = true
					}
				} else if acc.minRaw.kind > KindNumber {
					acc.minVal = f
					acc.hasVal = true
					acc.hasRaw = false
					acc.minRaw = Value{}
				}
			} else if acc.hasVal {
				if av.kind < KindNumber {
					acc.hasVal = false
					acc.minRaw = normalizeCSVValueForClone(av)
					acc.hasRaw = true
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
			av := argVals[spec.argGroup]
			if av.IsNull() {
				continue
			}
			if f, ok := getFloat(spec.argGroup); ok && av.kind == KindNumber {
				if !acc.hasRaw {
					if !acc.hasVal || f > acc.maxVal {
						acc.maxVal = f
						acc.hasVal = true
					}
				} else if acc.maxRaw.kind < KindNumber {
					acc.maxVal = f
					acc.hasVal = true
					acc.hasRaw = false
					acc.maxRaw = Value{}
				}
			} else if acc.hasVal {
				if av.kind > KindNumber {
					delta := int64(len(av.raw) - len(acc.maxRaw.raw))
					if delta > 0 {
						if err := wa.chargeMem(delta); err != nil {
							return err
						}
					}
					acc.hasVal = false
					acc.maxRaw = normalizeCSVValueForClone(av)
					acc.hasRaw = true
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
			if spec.quantileLeader >= 0 {
				continue // shares leader's reservoir!
			}
			if f, ok := getFloat(spec.argGroup); ok {
				if err := acc.addSample(f, sampleInitCap, wa); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

type aggChunkResult struct {
	idx     int64
	agg     *workerAgg
	read    int64
	skipped int64
	err     error
}

const maxDirectOrderedAggShards = 64

// runOrderedChunkAggList accumulates each chunk into its own chunk-seeded accumulator (zero channels,
// zero extra copy/rehash when numChunks <= 64, and bounded O(workers) ring for larger files).
func runOrderedChunkAggList(st *stage, numChunks int64, workers int, cfg *execConfig, initWorker func() (func(int64, *workerAgg) (int64, int64, error), func())) ([]*workerAgg, int64, int64, error) {
	if numChunks > maxDirectOrderedAggShards {
		ma, rd, sk, err := runOrderedChunkAgg(st, numChunks, workers, cfg, initWorker)
		if err != nil {
			return nil, 0, 0, err
		}
		return []*workerAgg{ma}, rd, sk, nil
	}

	targetStage := st
	shardBase := int64(0)
	var localMem atomic.Int64
	memPtr := &localMem
	if cfg.sink != nil {
		targetStage = cfg.sink.redStage
		shardBase = cfg.sink.shardBase
		memPtr = &cfg.sink.memUsed
	}

	n := int(numChunks)
	aggs := make([]*workerAgg, n)
	for k := range n {
		ca := newWorkerAgg(targetStage, k, cfg.maxMemory)
		ca.sharedMem = memPtr
		ca.resetForAggShard(shardBase + int64(k))
		aggs[k] = ca
	}
	releaseAll := func() {
		for _, ca := range aggs {
			if ca != nil {
				ca.releaseAllMem()
			}
		}
	}

	if workers <= 1 || n <= 1 {
		execFn, cleanup := initWorker()
		defer cleanup()
		var totalRead, totalSkip int64
		for k := range n {
			if err := cfg.ctx.Err(); err != nil {
				releaseAll()
				return nil, 0, 0, err
			}
			rd, sk, err := execFn(int64(k), aggs[k])
			if err != nil {
				releaseAll()
				return nil, 0, 0, err
			}
			totalRead += rd
			totalSkip += sk
		}
		return aggs, totalRead, totalSkip, nil
	}

	var nextChunk atomic.Int64
	var errs indexedErrTracker
	errs.init()
	var totalRead, totalSkip atomic.Int64
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			execFn, cleanup := initWorker()
			defer cleanup()
			for {
				k := int(nextChunk.Add(1) - 1)
				if k >= n || int64(k) >= errs.minIdx.Load() {
					return
				}
				if err := cfg.ctx.Err(); err != nil {
					errs.record(int64(k), err)
					return
				}
				rd, sk, err := execFn(int64(k), aggs[k])
				if err != nil {
					errs.record(int64(k), err)
					return
				}
				totalRead.Add(rd)
				if sk > 0 {
					totalSkip.Add(sk)
				}
			}
		}()
	}
	wg.Wait()
	if fErr := errs.err(); fErr != nil {
		releaseAll()
		return nil, 0, 0, fErr
	}
	if err := cfg.ctx.Err(); err != nil {
		releaseAll()
		return nil, 0, 0, err
	}
	return aggs, totalRead.Load(), totalSkip.Load(), nil
}

func runOrderedChunkAgg(st *stage, numChunks int64, workers int, cfg *execConfig, initWorker func() (func(int64, *workerAgg) (int64, int64, error), func())) (*workerAgg, int64, int64, error) {
	targetStage := st
	shardBase := int64(0)
	var localMem atomic.Int64
	memPtr := &localMem
	if cfg.sink != nil {
		targetStage = cfg.sink.redStage
		shardBase = cfg.sink.shardBase
		memPtr = &cfg.sink.memUsed
	}

	masterAgg := newWorkerAgg(targetStage, 0, cfg.maxMemory)
	masterAgg.sharedMem = memPtr

	if workers <= 1 || numChunks <= 1 {
		chunkAgg := newWorkerAgg(targetStage, 0, cfg.maxMemory)
		chunkAgg.sharedMem = memPtr
		execFn, cleanup := initWorker()
		defer cleanup()
		var totalRead, totalSkip int64
		for k := int64(0); k < numChunks; k++ {
			if err := cfg.ctx.Err(); err != nil {
				chunkAgg.releaseAllMem()
				masterAgg.releaseAllMem()
				return nil, 0, 0, err
			}
			chunkAgg.resetForAggShard(shardBase + k)
			rd, sk, err := execFn(k, chunkAgg)
			if err != nil {
				chunkAgg.releaseAllMem()
				masterAgg.releaseAllMem()
				return nil, 0, 0, err
			}
			totalRead += rd
			totalSkip += sk
			if err := masterAgg.mergeChunkInOrder(chunkAgg, shardBase+k); err != nil {
				chunkAgg.releaseAllMem()
				masterAgg.releaseAllMem()
				return nil, 0, 0, err
			}
		}
		chunkAgg.releaseAllMem()
		return masterAgg, totalRead, totalSkip, nil
	}

	window := int(min(numChunks, int64(workers*2)))
	freeAggs := make(chan *workerAgg, window)
	for i := range window {
		ca := newWorkerAgg(targetStage, i, cfg.maxMemory)
		ca.sharedMem = memPtr
		freeAggs <- ca
	}
	releaseFreeAggs := func() {
		for {
			select {
			case ca := <-freeAggs:
				ca.releaseAllMem()
			default:
				return
			}
		}
	}

	resCh := make(chan aggChunkResult, window)
	ctx, cancel := context.WithCancel(cfg.ctx)
	defer cancel()

	var nextChunk atomic.Int64
	var stopAfterChunk atomic.Int64
	stopAfterChunk.Store(math.MaxInt64)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			execFn, cleanup := initWorker()
			defer cleanup()
			for {
				var ca *workerAgg
				select {
				case <-ctx.Done():
					return
				case ca = <-freeAggs:
				}
				k := nextChunk.Add(1) - 1
				if k >= numChunks || k > stopAfterChunk.Load() {
					freeAggs <- ca
					return
				}
				ca.resetForAggShard(shardBase + k)
				rd, sk, err := execFn(k, ca)
				select {
				case resCh <- aggChunkResult{idx: k, agg: ca, read: rd, skipped: sk, err: err}:
				case <-ctx.Done():
					ca.releaseAllMem()
					return
				}
				if err != nil {
					return
				}
			}
		}()
	}

	go func() {
		wg.Wait()
		close(resCh)
	}()

	pending := make(map[int64]aggChunkResult, window)
	expect := int64(0)
	var totalRead, totalSkip int64
	var retErr error
	errChunk := int64(math.MaxInt64)

	for r := range resCh {
		if r.err != nil && r.idx < errChunk {
			errChunk = r.idx
			retErr = r.err
			atomicMinInt64(&stopAfterChunk, r.idx)
		}
		pending[r.idx] = r
		for {
			if expect == errChunk {
				cancel()
				break
			}
			cur, ok := pending[expect]
			if !ok {
				break
			}
			delete(pending, expect)
			if expect < errChunk {
				totalRead += cur.read
				totalSkip += cur.skipped
				if merr := masterAgg.mergeChunkInOrder(cur.agg, shardBase+expect); merr != nil {
					errChunk = expect
					retErr = merr
					cancel()
				}
			}
			if expect >= errChunk {
				cur.agg.releaseAllMem()
				expect++
				cancel()
				break
			}
			freeAggs <- cur.agg
			expect++
		}
	}
	for _, rem := range pending {
		rem.agg.releaseAllMem()
	}
	releaseFreeAggs()
	if retErr == nil {
		retErr = cfg.ctx.Err()
	}
	if retErr != nil {
		masterAgg.releaseAllMem()
		return nil, 0, 0, retErr
	}
	return masterAgg, totalRead, totalSkip, nil
}

func (wa *workerAgg) mergeQuantileAcc(dst, src *aggAcc, mergeSeed uint64) error {
	nC := src.numCount
	lC := len(src.samples)
	if nC == 0 || lC == 0 {
		return nil
	}
	nM := dst.numCount
	lM := len(dst.samples)

	if nM+nC <= maxExactQuantile {
		if dst.samples == nil && (wa.maxMemory <= 0 || wa.maxMemory >= 8<<20) {
			initCap := min(maxExactQuantile, max(1024, lC*16))
			if err := wa.chargeMem(int64(initCap * 8)); err != nil {
				return err
			}
			dst.samples = make([]float64, 0, initCap)
		}
		oldCap := cap(dst.samples)
		dst.samples = append(dst.samples, src.samples...)
		if newCap := cap(dst.samples); newCap > oldCap {
			if err := wa.chargeMem(int64((newCap - oldCap) * 8)); err != nil {
				return err
			}
		}
		dst.numCount = nM + nC
		return nil
	}

	if nM == 0 {
		oldCap := cap(dst.samples)
		if cap(dst.samples) < lC {
			dst.samples = make([]float64, lC)
			if err := wa.chargeMem(int64((cap(dst.samples) - oldCap) * 8)); err != nil {
				return err
			}
		} else {
			dst.samples = dst.samples[:lC]
		}
		copy(dst.samples, src.samples)
		dst.numCount = nC
		return nil
	}

	rng := mergeSeed
	total := nM + nC
	exact := float64(maxExactQuantile) * float64(nC) / float64(total)
	takeC := int(math.Floor(exact))
	if frac := exact - float64(takeC); frac > 0 && uniformOpen01(&rng) < frac {
		takeC++
	}
	if minTake := maxExactQuantile - lM; takeC < minTake {
		takeC = minTake
	}
	if takeC > lC {
		takeC = lC
	}

	smp := src.samples
	for j := 0; j < takeC; j++ {
		pick := j + int(nextSplitMix64(&rng, uint64(lC-j)))
		smp[j], smp[pick] = smp[pick], smp[j]
	}

	if lM == maxExactQuantile {
		for j := 0; j < takeC; j++ {
			pick := j + int(nextSplitMix64(&rng, uint64(maxExactQuantile-j)))
			dst.samples[j], dst.samples[pick] = dst.samples[pick], dst.samples[j]
		}
		copy(dst.samples[:takeC], smp[:takeC])
	} else {
		takeM := maxExactQuantile - takeC
		dropM := lM - takeM
		for j := 0; j < dropM; j++ {
			pick := j + int(nextSplitMix64(&rng, uint64(lM-j)))
			dst.samples[j], dst.samples[pick] = dst.samples[pick], dst.samples[j]
		}
		copy(dst.samples[:dropM], smp[:dropM])
		oldCap := cap(dst.samples)
		dst.samples = append(dst.samples[:lM], smp[dropM:takeC]...)
		if newCap := cap(dst.samples); newCap > oldCap {
			if err := wa.chargeMem(int64((newCap - oldCap) * 8)); err != nil {
				return err
			}
		}
	}
	dst.numCount = total
	return nil
}

func (wa *workerAgg) lookupOrCreateBucketIdxFrom(cb *groupBucket) (*groupBucket, int32, error) {
	switch cb.kind {
	case gkNull:
		if wa.nullBktIdx >= 0 {
			return &wa.buckets[wa.nullBktIdx], wa.nullBktIdx, nil
		}
		bkt, idx, err := wa.newGroupBucket(gkNull, 0, nil, cb.keyVal, 1)
		if err != nil {
			return nil, 0, err
		}
		wa.nullBktIdx = idx
		return bkt, idx, nil

	case gkBool:
		bi := cb.numBits & 1
		if wa.boolBktIdx[bi] >= 0 {
			return &wa.buckets[wa.boolBktIdx[bi]], wa.boolBktIdx[bi], nil
		}
		bkt, idx, err := wa.newGroupBucket(gkBool, bi, nil, cb.keyVal, 1)
		if err != nil {
			return nil, 0, err
		}
		wa.boolBktIdx[bi] = idx
		return bkt, idx, nil

	case gkNum:
		return wa.lookupOrCreateNumGroup(cb.numBits, cb.keyVal)

	case gkStr:
		return wa.lookupOrCreateStrGroup(cb.strKey, cb.keyVal)

	default:
		return wa.lookupOrCreateOtherGroup(cb.strKey, cb.keyVal)
	}
}

func (wa *workerAgg) mergeAccSliceInOrder(dst, src []aggAcc, shardIdx int64, keyHash uint64) error {
	for i, spec := range wa.st.aggSpecs {
		if spec.op == aggQuantile {
			if spec.quantileLeader >= 0 {
				continue
			}
			mergeSeed := mixAggSeed64(shardIdx, keyHash, i) ^ 0x6a09e667f3bcc908
			if err := wa.mergeQuantileAcc(&dst[i], &src[i], mergeSeed); err != nil {
				return err
			}
		} else {
			prevMinLen := len(dst[i].minRaw.raw)
			prevMaxLen := len(dst[i].maxRaw.raw)
			dst[i].mergeScalarFrom(&src[i], spec.op)
			if delta := int64((len(dst[i].minRaw.raw) - prevMinLen) + (len(dst[i].maxRaw.raw) - prevMaxLen)); delta > 0 {
				if err := wa.chargeMem(delta); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (wa *workerAgg) mergeChunkInOrder(chunk *workerAgg, shardIdx int64) error {
	switch wa.st.kind {
	case stageAgg:
		return wa.mergeAccSliceInOrder(wa.single, chunk.single, shardIdx, 0)
	case stageGroupBy:
		for bi := range chunk.buckets {
			cb := &chunk.buckets[bi]
			if !cb.touched {
				continue
			}
			var mb *groupBucket
			if cb.masterBktIdx >= 0 && int(cb.masterBktIdx) < len(wa.buckets) {
				mb = &wa.buckets[cb.masterBktIdx]
			} else {
				var idx int32
				var err error
				mb, idx, err = wa.lookupOrCreateBucketIdxFrom(cb)
				if err != nil {
					return err
				}
				cb.masterBktIdx = idx
			}
			mb.touched = true
			if err := wa.mergeAccSliceInOrder(mb.accs, cb.accs, shardIdx, cb.keyHash); err != nil {
				return err
			}
		}
	}
	return nil
}

func compactAggSlabs(aggs []*workerAgg) ([]*workerAgg, error) {
	var first *workerAgg
	for _, wa := range aggs {
		if wa != nil && len(wa.entries) > 0 {
			first = wa
			break
		}
	}
	if first == nil {
		return nil, nil
	}
	compacted := newWorkerAgg(first.st, 0, first.maxMemory)
	compacted.sharedMem = first.sharedMem
	for _, wa := range aggs {
		if wa == nil || len(wa.entries) == 0 {
			continue
		}
		if err := compacted.appendFromSortOrReverse(wa); err != nil {
			compacted.releaseAllMem()
			return nil, err
		}
	}
	if len(compacted.arenas) > int(metaArenaMask)+1 {
		compacted.releaseAllMem()
		return nil, ErrLimitExceeded
	}
	return []*workerAgg{compacted}, nil
}

func collectArenasAndEntries(aggs []*workerAgg) ([]sortEntry, [][]byte, error) {
	totalEntries := 0
	totalSlabs := 0
	for _, wa := range aggs {
		if wa == nil || len(wa.entries) == 0 {
			continue
		}
		totalEntries += len(wa.entries)
		totalSlabs += len(wa.arenas)
	}
	if totalEntries == 0 {
		return nil, [][]byte{nil}, nil
	}
	if totalSlabs > int(metaArenaMask)+1 {
		var err error
		aggs, err = compactAggSlabs(aggs)
		if err != nil {
			return nil, nil, err
		}
		totalSlabs = 0
		for _, wa := range aggs {
			totalSlabs += len(wa.arenas)
		}
	}
	all := make([]sortEntry, 0, totalEntries)
	arenas := make([][]byte, 0, max(1, totalSlabs))
	for _, wa := range aggs {
		if wa == nil || len(wa.entries) == 0 {
			continue
		}
		if len(wa.arenas) == 0 {
			off := len(all)
			all = append(all, wa.entries...)
			for i := off; i < len(all); i++ {
				all[i].meta &^= metaArenaMask
			}
			continue
		}
		baseSlab := uint32(len(arenas))
		arenas = append(arenas, wa.arenas...)
		if baseSlab == 0 {
			all = append(all, wa.entries...)
		} else {
			off := len(all)
			all = append(all, wa.entries...)
			for i := off; i < len(all); i++ {
				localID := all[i].meta & metaArenaMask
				all[i].meta = (all[i].meta &^ metaArenaMask) | (baseSlab + localID)
			}
		}
	}
	if len(arenas) == 0 {
		arenas = [][]byte{nil}
	}
	return all, arenas, nil
}

func flushSortedEntriesDirect(entries []sortEntry, arenas [][]byte, w io.Writer, cfg *execConfig) error {
	if len(entries) == 0 {
		return nil
	}
	bufPtr, out := getOutBuf(cfg.maxMemory)
	defer func() { putOutBuf(bufPtr, out) }()
	flushLim := outFlushThreshold(cfg.maxMemory)
	for i := range entries {
		v := unpackArenaValue(entries[i], arenas)
		out = appendValueLine(out, v, cfg)
		if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if len(out) >= flushLim {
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
	if cfg.stats != nil {
		cfg.stats.RecordsEmitted += int64(len(entries))
	}
	return nil
}

func (q *Query) finishReducer(redIdx int, aggs []*workerAgg, w io.Writer, cfg *execConfig) error {
	st := &q.stages[redIdx]
	isTerminalReducer := redIdx == len(q.stages)-1
	var summaryVals []Value

	switch st.kind {
	case stageAgg, stageGroupBy:
		var ma *workerAgg
		if len(aggs) == 0 {
			ma = newWorkerAgg(st, 0, cfg.maxMemory)
		} else if len(aggs) == 1 {
			ma = aggs[0]
		} else {
			ma = newWorkerAgg(st, 0, cfg.maxMemory)
			if aggs[0] != nil {
				ma.sharedMem = aggs[0].sharedMem
			}
			for i, wa := range aggs {
				if wa == nil {
					continue
				}
				if err := ma.mergeChunkInOrder(wa, wa.shardIdx); err != nil {
					for _, rem := range aggs[i:] {
						if rem != nil {
							rem.releaseAllMem()
						}
					}
					ma.releaseAllMem()
					return err
				}
				wa.releaseAllMem()
			}
		}
		defer ma.releaseAllMem()
		if st.kind == stageAgg {
			if st.aggSingle != aggNone {
				summaryVals = []Value{ma.single[0].result(st.aggSpecs[0], ma.single, NullValue())}
			} else {
				summaryVals = []Value{materializeAggObject(st.aggSpecs, ma.single, NullValue())}
			}
		} else {
			summaryVals = mergeWorkerGroups(st.aggSpecs, ma)
		}

	case stageSortBy:
		all, arenas, err := collectArenasAndEntries(aggs)
		if err != nil {
			return err
		}
		desc := st.sortDesc
		slices.SortFunc(all, func(a, b sortEntry) int {
			ra := (a.meta >> metaRankShift) & 7
			rb := (b.meta >> metaRankShift) & 7
			if ra != rb {
				if desc {
					return cmp.Compare(rb, ra)
				}
				return cmp.Compare(ra, rb)
			}
			if a.orderKey != b.orderKey {
				if desc {
					return cmp.Compare(b.orderKey, a.orderKey)
				}
				return cmp.Compare(a.orderKey, b.orderKey)
			}
			if (a.meta|b.meta)&(metaKeyHasTail|metaKeyBigInt) != 0 {
				if c := compareSortEntrySlow(a, b, arenas); c != 0 {
					if desc {
						return -c
					}
					return c
				}
			} else {
				la := (a.meta >> metaKeyLenShift) & 15
				lb := (b.meta >> metaKeyLenShift) & 15
				if la != lb {
					if desc {
						return cmp.Compare(lb, la)
					}
					return cmp.Compare(la, lb)
				}
			}
			return cmp.Compare(a.tieKey, b.tieKey)
		})
		if isTerminalReducer {
			return flushSortedEntriesDirect(all, arenas, w, cfg)
		}
		summaryVals = make([]Value, len(all))
		for i := range all {
			summaryVals[i] = unpackArenaValue(all[i], arenas)
		}

	case stageReverse:
		// O(N) reverse via shard-run index table (zero O(N log N) item sort)!
		totalSlabs := 0
		for _, wa := range aggs {
			if wa != nil && len(wa.entries) > 0 {
				totalSlabs += len(wa.arenas)
			}
		}
		if totalSlabs > int(metaArenaMask)+1 {
			var err error
			aggs, err = compactAggSlabs(aggs)
			if err != nil {
				return err
			}
		}
		type globalRun struct {
			shardIdx int64
			waIdx    int
			baseSlab uint32
			hasSlab  bool
			start    int
			end      int
		}
		var gRuns []globalRun
		var arenas [][]byte
		totalItems := 0
		for wIdx, wa := range aggs {
			if wa == nil || len(wa.entries) == 0 {
				continue
			}
			baseSlab := uint32(0)
			hasSlab := len(wa.arenas) > 0
			if hasSlab {
				baseSlab = uint32(len(arenas))
				arenas = append(arenas, wa.arenas...)
			}
			for _, rn := range wa.runs {
				if rn.end > rn.start {
					gRuns = append(gRuns, globalRun{
						shardIdx: rn.shardIdx,
						waIdx:    wIdx,
						baseSlab: baseSlab,
						hasSlab:  hasSlab,
						start:    rn.start,
						end:      rn.end,
					})
					totalItems += rn.end - rn.start
				}
			}
		}
		if len(arenas) == 0 {
			arenas = [][]byte{nil}
		}
		slices.SortFunc(gRuns, func(a, b globalRun) int {
			return cmp.Compare(a.shardIdx, b.shardIdx)
		})
		if isTerminalReducer {
			bufPtr, out := getOutBuf(cfg.maxMemory)
			defer func() { putOutBuf(bufPtr, out) }()
			flushLim := outFlushThreshold(cfg.maxMemory)
			for r := len(gRuns) - 1; r >= 0; r-- {
				rn := gRuns[r]
				ents := aggs[rn.waIdx].entries
				for j := rn.end - 1; j >= rn.start; j-- {
					e := ents[j]
					if !rn.hasSlab {
						e.meta &^= metaArenaMask
					} else if rn.baseSlab > 0 {
						e.meta = (e.meta &^ metaArenaMask) | (rn.baseSlab + (e.meta & metaArenaMask))
					}
					v := unpackArenaValue(e, arenas)
					out = appendValueLine(out, v, cfg)
					if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
						return ErrLimitExceeded
					}
					if len(out) >= flushLim {
						if _, err := w.Write(out); err != nil {
							return err
						}
						out = out[:0]
					}
				}
			}
			if len(out) > 0 {
				if _, err := w.Write(out); err != nil {
					return err
				}
			}
			if cfg.stats != nil {
				cfg.stats.RecordsEmitted += int64(totalItems)
			}
			return nil
		}
		summaryVals = make([]Value, 0, totalItems)
		for r := len(gRuns) - 1; r >= 0; r-- {
			rn := gRuns[r]
			ents := aggs[rn.waIdx].entries
			for j := rn.end - 1; j >= rn.start; j-- {
				e := ents[j]
				if !rn.hasSlab {
					e.meta &^= metaArenaMask
				} else if rn.baseSlab > 0 {
					e.meta = (e.meta &^ metaArenaMask) | (rn.baseSlab + (e.meta & metaArenaMask))
				}
				summaryVals = append(summaryVals, unpackArenaValue(e, arenas))
			}
		}

	case stageLimit:
		all, arenas, err := collectArenasAndEntries(aggs)
		if err != nil {
			return err
		}
		if len(aggs) > 1 {
			slices.SortFunc(all, func(a, b sortEntry) int {
				return cmp.Compare(a.tieKey, b.tieKey)
			})
		}
		if st.limitN < len(all) {
			all = all[:st.limitN]
		}
		if isTerminalReducer {
			return flushSortedEntriesDirect(all, arenas, w, cfg)
		}
		summaryVals = make([]Value, len(all))
		for i := range all {
			summaryVals[i] = unpackArenaValue(all[i], arenas)
		}
	}

	curVals := summaryVals
	var ec evalCtx
	for idx := redIdx + 1; idx < len(q.stages); idx++ {
		if err := cfg.ctx.Err(); err != nil {
			return err
		}
		pst := &q.stages[idx]
		switch pst.kind {
		case stageSortBy:
			postAgg := newWorkerAgg(pst, 0, cfg.maxMemory)
			var postMem atomic.Int64
			postAgg.sharedMem = &postMem
			for _, v := range curVals {
				ec.scratch = ec.scratch[:0]
				if err := postAgg.add(v, &ec); err != nil {
					return err
				}
			}
			all, arenas, err := collectArenasAndEntries([]*workerAgg{postAgg})
			if err != nil {
				return err
			}
			desc := pst.sortDesc
			slices.SortFunc(all, func(a, b sortEntry) int {
				ra := (a.meta >> metaRankShift) & 7
				rb := (b.meta >> metaRankShift) & 7
				if ra != rb {
					if desc {
						return cmp.Compare(rb, ra)
					}
					return cmp.Compare(ra, rb)
				}
				if a.orderKey != b.orderKey {
					if desc {
						return cmp.Compare(b.orderKey, a.orderKey)
					}
					return cmp.Compare(a.orderKey, b.orderKey)
				}
				if (a.meta|b.meta)&(metaKeyHasTail|metaKeyBigInt) != 0 {
					if c := compareSortEntrySlow(a, b, arenas); c != 0 {
						if desc {
							return -c
						}
						return c
					}
				} else {
					la := (a.meta >> metaKeyLenShift) & 15
					lb := (b.meta >> metaKeyLenShift) & 15
					if la != lb {
						if desc {
							return cmp.Compare(lb, la)
						}
						return cmp.Compare(la, lb)
					}
				}
				return cmp.Compare(a.tieKey, b.tieKey)
			})
			for i := range all {
				curVals[i] = unpackArenaValue(all[i], arenas)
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
					forEachUniqueObjectValue(v.raw, func(val Value) bool {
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
				if evalBool(pst.expr, v, &ec) {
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
				curVals[i] = cloneValue(formatRowTSVStage(pst.expr, v, &ec))
			}

		case stageFormatCSV:
			for i, v := range curVals {
				ec.scratch = ec.scratch[:0]
				curVals[i] = cloneValue(formatRowCSVStage(pst.expr, v, &ec))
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

	bufPtr, out := getOutBuf(cfg.maxMemory)
	defer func() { putOutBuf(bufPtr, out) }()
	flushLim := outFlushThreshold(cfg.maxMemory)
	for _, v := range curVals {
		out = appendValueLine(out, v, cfg)
		if cfg.maxMemory > 0 && int64(len(out)) > cfg.maxMemory {
			return ErrLimitExceeded
		}
		if len(out) >= flushLim {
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
	if cfg.stats != nil {
		cfg.stats.RecordsEmitted += int64(len(curVals))
	}
	return nil
}

func mergeWorkerGroups(specs []aggFieldSpec, ma *workerAgg) []Value {
	if ma == nil || len(ma.buckets) == 0 {
		return nil
	}
	bkts := ma.buckets
	order := make([]int, len(bkts))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		return compareGroupOrder(bkts[i].kind, bkts[i].numBits, bkts[i].strKey, bkts[i].keyVal,
			bkts[j].kind, bkts[j].numBits, bkts[j].strKey, bkts[j].keyVal)
	})
	out := make([]Value, len(order))
	for idx, bIdx := range order {
		out[idx] = materializeAggObject(specs, bkts[bIdx].accs, bkts[bIdx].keyVal)
	}
	return out
}

func compareGroupOrder(ka groupKeyKind, na uint64, sa []byte, va Value, kb groupKeyKind, nb uint64, sb []byte, vb Value) int {
	if c := compareValues(va, vb); c != 0 {
		return c
	}
	if ka != kb {
		return cmp.Compare(ka, kb)
	}
	if na != nb {
		return cmp.Compare(na, nb)
	}
	return bytes.Compare(sa, sb)
}

func materializeAggObject(specs []aggFieldSpec, accs []aggAcc, groupKey Value) Value {
	if len(specs) == 0 {
		return compactObjectValue([]byte("{}"))
	}
	buf := make([]byte, 0, len(specs)*24+2)
	for i, sp := range specs {
		if len(sp.prefix) > 0 {
			buf = append(buf, sp.prefix...)
		} else {
			if i == 0 {
				buf = append(buf, '{')
			} else {
				buf = append(buf, ',')
			}
			buf = appendQuotedJSONString(buf, []byte(sp.outKey))
			buf = append(buf, ':')
		}
		rv := accs[i].result(sp, accs, groupKey)
		buf = rv.AppendJSON(buf)
	}
	buf = append(buf, '}')
	return compactObjectValue(buf)
}

var _ = json.Valid
