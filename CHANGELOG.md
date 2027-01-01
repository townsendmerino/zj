# Changelog

## [v0.2.2] - 2026-12-30

- Inspect subsequent lines during format auto-detection before choosing CSV or TSV so JSONL inputs starting mid-record or below a banner line are read as JSONL without misclassifying tab-delimited rows, and select JSONL for `.jsonl` and `.ndjson` file names.
- Type CSV and TSV cells whose text is a valid RFC 8259 JSON number as numbers and resolve positional columns (`$1`, `$2`, ...) consistently across all query stages; treat all other cells as strings.
- Evaluate multiple input files as a single combined record stream (with `zj.Session` in the library) while keeping each CSV or TSV file's own header row and enforcing `WithMaxMemory` across session arenas.
- Count skipped malformed records consistently across query shapes in `zj.Stats.RecordsSkipped`, include the skipped count in `--stats`, and report non-zero skips on standard error.
- Make parallel `sum`, `avg`, and quantile aggregations repeatable across runs and independent of `-j`, unify single-file and multi-file quantile merging, and document the 65,536-value quantile sample threshold.
- Accept leading-minus queries such as `-.a` without `--` while rejecting mistyped flags, print the `zj:` prefix once in error messages, and document differences from `jq` in the README.
- Skip unreferenced CSV and TSV columns, prune filtered rows before scanning trailing columns, recycle low-cardinality `group_by` bucket tables across deterministic aggregation shards, and read absorbed final `pread` tail slivers through end-of-file.

## [v0.2.1] - 2026-12-29

### Correctness, Conformance & Hardening
- **`jq 1.8+` grammar & semantic parity (`query.go`, `value.go`):** Added `.-1`, `.and-1` / `.or-1` keyword-field subtraction, unary `-` (`exprNeg`) with `jq 1.8+` unary-zero normalization (`-0` / `-(0)` / `0 | -.` -> `0`, preserving `-0` for `0 * -1` and `"-0" | tonumber`), postfix `{a:10}.a-1` / `[10,20][0]-1`, chained `.a[].b[]`, structural composite `==` / `<` (`compareArrays`, `compareObjects` matching `jq` `jv_cmp`), composite `sort_by` / `group_by`, and duplicate-key deduplication in `keys`, `length`, and object `.[]`.
- **RFC-8259 & RFC-4180 strictness (`parser.go`, `engine.go`, `csv.go`, `cmd/zj`):** Added zero-cost SWAR `hiBits |= w` strict UTF-8 validation, `< 128 B` & `>= 128 B` mismatched-bracket rejection (`[1, 2}`), `1e9999` exponent overflow clamping (`+-math.MaxFloat64`), bare `\r` horizontal whitespace, UTF-8 BOM stripping in `zj.Get` / `zj.Validate`, `maxMultiLineProbeDepth = 1024`, `--strict` CSV quote validation, `WithMaxMemory` enforcement on post-reducer `sort_by`, and silent exit `0` on downstream `EPIPE`.
- **Standard conformance & live differential-oracle suites:** Added 252 live `jq` differential queries + 4-way engine parity + `FuzzDifferentialEngines` (`jq_oracle_test.go`), 211 `JSONTestSuite` + SIMD/chunk-straddle torture tests (`jsontestsuite_torture_test.go`), all 11 `csv-spectrum` datasets + `FuzzCSVVsEncodingCSV` (`csv_spectrum_test.go`), CLI integration tests (`cmd/zj/main_test.go`), `godoc` testable examples (`example_test.go`), and 4-OS / `386` / `s390x` / fuzz CI checks.

## [v0.2.0] - 2026-12-29

### Performance & Memory
- **3.07–3.68 GiB/s end-to-end throughput (`65–115×` faster than `jq`, `70.8×` faster than `awk`) & 85% lower Peak RSS (`15.7–26.0 MiB`):** Added `Query.ExecuteReaderAt` parallel lock-free `pread` `1 MiB` recycled worker ring as the default `cmd/zj` file engine (with opt-in `--mmap`) plus `workers+2` recycled chunk buffers in `ExecuteStream`, keeping Peak RSS constant across `100 MiB` to `100 GiB` files and pipes.
- **2.89× faster CSV / TSV engine (`1.06 → 3.07 GiB/s`):** Added quote-free `IndexByte('"')` leap shard cutting, 12-instruction branchless `PrefixXOR64` quoted-CSV block resolution, 3-mask `ClassifyCSVBlock64` (`6.85 GB/s`/core), pre-bound `[64]int32` column slots, and single-pass cell extraction with early `maxNeededCol` cutoff.
- **Fused projections & SIMD / SWAR hot-path overhaul (`value.go`, `query.go`, `internal/simd`):** Replaced 28 ARM64 NEON `ADDV`+`UMOV` reductions with pairwise `UZP1`/`UZP2` bit-packing, added branchless odd/even carry `ResolveEscaped`, compile-time `[...] | @tsv`/`@csv` stage fusion, pre-baked `{"key":` prefixes with direct `*out` emission, inline 8-byte SWAR `scanString` & `rootLenMask`, lazy single-pass `zj.Get*` (`5.46 GB/s`/core, `0` allocs), Clinger-exact `10^22` zero-alloc float parsing, per-worker open-addressed `strGroups`/`numGroups` with Vitter Algorithm L geometric reservoir skip + 3-way introselect, and 32-byte `noscan` `sortEntry` keys.

## [v0.1.0] - 2026-12-29

### Features
- **Zero-dependency multi-core SIMD JSON / JSONL / CSV / TSV engine (`package zj` & `cmd/zj`):** 64-byte ARM64 NEON, pure-VEX AMD64 AVX2, and borrow-free 64-bit SWAR structural bitmask classifier (`GOEXPERIMENT=simd`, `CGO_ENABLED=0`), achieving **42–72×** speedups over C `jq-1.7.1` and **24.7×** over `awk`.
- **Zero-allocation Go library getters:** `zj.Get`, `zj.GetString`, `zj.GetInt`, and `zj.GetFloat` (`0.0 allocs/op`) with 64-byte SIMD `skipComposite` subtree skipping and UTF-16 surrogate pair unescaping.
- **Vectorized lock-free analytics:** Native `count`, `sum`, `avg`, `min`, `max`, `p50`, `p90`, `p95`, `p99`, `group_by`, `sort_by`, `rsort_by`, `reverse`, `limit`, `@tsv`, and `@csv` over raw JSONL, pretty JSON, top-level JSON arrays, CSV, and TSV (`14×` lower Peak RSS than `jq -s`).
- **Defense-in-depth hardening:** `WithMaxMemory` enforcement across records and high-cardinality `group_by` state, RFC-4180 cell-start CSV quote state machine, fault-safe `>= 8 MiB` read-only `mmap` in `cmd/zj`, and interruptible `stdin`.
