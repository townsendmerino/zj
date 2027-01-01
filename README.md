# `zj` — Multi-Core SIMD JSON, JSONL, CSV, & TSV Query and Analytics Engine in Pure Go

[![Go Reference](https://pkg.go.dev/badge/github.com/townsendmerino/zj.svg)](https://pkg.go.dev/github.com/townsendmerino/zj)
[![CI](https://github.com/townsendmerino/zj/actions/workflows/ci.yml/badge.svg)](https://github.com/townsendmerino/zj/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`zj` is a zero-dependency, pure-Go (`CGO_ENABLED=0`) multi-core SIMD query, filter, projection, and vectorized analytics engine for **JSON, JSONL, CSV, and TSV**—unifying the jobs of **`jq`**, **`awk` / `cut`**, and lightweight columnar telemetry aggregations (`group_by`, `count`, `sum`, `avg`, `min`, `max`, `p50`–`p99`) in one static binary and importable Go package.

## Table of Contents

- [Introduction](#zj--multi-core-simd-json-jsonl-csv--tsv-query-and-analytics-engine-in-pure-go)
- [Highlights](#highlights)
- [Installation](#installation)
  - [Go Library](#go-library)
  - [CLI (`zj`)](#cli-zj)
- [Algorithms & Architecture](#algorithms--architecture)
- [Go Library Usage](#go-library-usage)
  - [1. Zero-Allocation Path Getters (`Get`, `GetString`, `GetInt`, `GetFloat`)](#1-zero-allocation-path-getters-get-getstring-getint-getfloat)
  - [2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteReaderAt`, `ExecuteStream`, `ExecuteBytes`, `Session`)](#2-compiled-multi-core-query--analytics-pipelines-compile-executereaderat-executestream-executebytes-session)
- [CLI Reference (`cmd/zj`)](#cli-reference-cmdzj)
- [Differences from `jq`](#differences-from-jq)
- [Benchmarks (Apple M1 Pro, 8 Cores)](#benchmarks-apple-m1-pro-8-cores)
- [Security & Memory Governance](#security--memory-governance)
- [License](#license)

## Highlights

- **Zero external dependencies:** Pure Go standard library only (`CGO_ENABLED=0`), compiling cleanly across macOS, Linux, Windows, BSD, and 32-bit or big-endian architectures.
- **65–107× faster than C `jq` and 97× faster than `awk`:** Processes `100 MiB` JSONL telemetry at **2.80–3.65 GiB/s** (`27.4–35.8 ms`) and `100 MiB` CSVs (`1.49M` rows) at **4.14 GiB/s** (`24.2 ms`) across 8 cores, while beating C `jq` by **14.5–27.0×**, `awk` by **23.7×**, and Go's `encoding/csv` by **2.37×** even on a single core (`-j 1`).
- **71× lower Peak RSS (`11–23 MiB` constant even on `100 GiB` files):** Parallel lock-free `pread` (`ExecuteReaderAt`) worker rings and deterministic chunk-ordered open-addressed `group_by` + Vitter Algorithm L geometric-skip `p50`–`p99` quantiles compute over `100 MiB` JSONL in **35.8 ms** and **23.0 MiB Peak RSS** (`16.0 MiB` on `-j 1`) versus **`3,829 ms` and `1,635 MiB` RSS** for `jq -s`.
- **Zero-allocation Go library (`0.0 allocs/op`, `> 5.4 GB/s` single-core subtree skipping):** `zj.Get`, `zj.GetString`, `zj.GetInt`, and `zj.GetFloat` skip non-matching nested subtrees in 64-byte SIMD vectors with lazy terminal validation and zero heap allocations.
- **Go 1.27+ hardware SIMD with exact portable SWAR fallback:** Building with `GOEXPERIMENT=simd` activates ARM64 NEON (`Uint8x16`) or runtime-detected pure-VEX AMD64 AVX2 (`Uint8x32`) 64-byte structural bitmask classifiers, backed by a bit-identical borrow-free 64-bit SWAR fallback.

---

## Installation

### Go Library

```bash
go get github.com/townsendmerino/zj@latest
```

### CLI (`zj`)

**Homebrew (macOS / Linux):**
```bash
brew install --cask townsendmerino/tap/zj
```

**Scoop (Windows):**
```powershell
scoop bucket add townsendmerino https://github.com/townsendmerino/scoop-bucket
scoop install zj
```

**From source (`go install`):**
```bash
# With Go 1.27+ hardware SIMD acceleration (ARM64 NEON / AMD64 AVX2):
GOEXPERIMENT=simd go install github.com/townsendmerino/zj/cmd/zj@latest

# Standard portable build:
go install github.com/townsendmerino/zj/cmd/zj@latest
```

---

## Algorithms & Architecture

1. **64-Byte Vectorized Structural & CSV Bitmask Classifiers (`internal/simd`):** Classifies quotes, backslashes, newlines, `(v | 0x20)`-folded braces/brackets, colons, and field delimiters across 64 bytes per iteration using ARM64 NEON pairwise `UZP1`/`UZP2` bit-packers (0 `ADDV` horizontal stalls, `6.85 GB/s` CSV / `3.87 GB/s` JSON per core) or pure-VEX AMD64 AVX2 `VPMOVMSKB`, resolving cross-block odd-backslash escape carry and cumulative `PrefixXOR64` quote parity in O(1) branchless bitwise arithmetic.
2. **O(1) `rootLenMask` Slot Binding, Inline 8-Byte SWAR Key Scan, & SIMD Subtree Skipping:** `zj.Compile` pre-bakes output field prefixes (`{"ts":`), fuses `[...] | @tsv` / `@csv` stages, and binds root keys with a length-bitset pre-filter. Non-matching nested objects and arrays (`>= 128 B`) are leaped over via 64-byte SIMD `ClassifySkipBlock64` brace-depth popcounts (`skipComposite`) without parsing inner tokens.
3. **Branchless `PrefixXOR64` RFC-4180 CSV / TSV Vector Engine:** Splits multi-megabyte CSV and TSV ranges via quote-free `IndexByte('"')` leaps, resolves clean quoted 64-byte blocks via branchless `PrefixXOR64` cell-start verification (falling back seamlessly on stray mid-field quotes like `5" nail`), materializes only referenced columns via a 64-bit `usedColMask`, and prunes non-matching rows at `filterMaxCol` before scanning trailing columns.
4. **Constant-RSS `pread` Worker Ring, Deterministic Chunk-Ordered `group_by`, & Vitter Algorithm L Quantiles:** `ExecuteReaderAt` streams disjoint newline-snapped `1 MiB` virtual chunks (`264 KiB` `-j`-independent shards for aggregations) into recycled worker buffers (`~11–23 MiB` Peak RSS across `100 MiB` or `100 GiB` files), aggregating into zero-copy `strGroups` / IEEE-754 `numGroups` tables with chunk-seeded Vitter Algorithm L geometric-skip reservoirs (`p50`–`p99`), deterministic chunk-order merging, and 32-byte `noscan` pre-decoded `sort_by` keys.

---

## Go Library Usage

### 1. Zero-Allocation Path Getters (`Get`, `GetString`, `GetInt`, `GetFloat`)

```go
package main

import (
	"fmt"

	"github.com/townsendmerino/zj"
)

func main() {
	event := []byte(`{"ts":1735000123,"env":"prod","metrics":{"ms":42.75,"tags":["edge","us-west"]}}`)

	env, _ := zj.GetString(event, "env")                  // "prod" (0 allocs)
	ms, _ := zj.GetFloat(event, "metrics", "ms")          // 42.75  (0 allocs)
	lastTag, _ := zj.GetString(event, "metrics", "tags", "-1") // "us-west"
	fmt.Println(env, ms, lastTag)
}
```

### 2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteReaderAt`, `ExecuteStream`, `ExecuteBytes`, `Session`)

```go
q, err := zj.Compile(`select(.status >= 500 and .env == "prod") | group_by(.route) | {route: .key, n: count, p99_ms: p99(.ms)} | rsort_by(.p99_ms)`)
if err != nil {
	panic(err)
}

// Constant-RSS parallel pread over an *os.File (or ExecuteStream over io.Reader / ExecuteBytes over []byte):
f, err := os.Open("events.jsonl")
if err != nil {
	panic(err)
}
defer f.Close()
fi, _ := f.Stat()
err = q.ExecuteReaderAt(f, fi.Size(), os.Stdout,
	zj.WithWorkers(8),
	zj.WithMaxMemory(256<<20),
)

// Evaluate one pipeline across multiple files or streams as a single combined record stream:
sess := q.NewSession(os.Stdout, zj.WithWorkers(8))
_ = sess.ExecuteReaderAt(f, fi.Size())
_ = sess.ExecuteStream(os.Stdin)
err = sess.Finish()
```

---

## CLI Reference (`cmd/zj`)

```text
Usage: zj [flags] [query] [files...]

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
```

```bash
# Filter & project production 5xx events from a 10 GB JSONL log across all cores:
zj 'select(.status >= 500 and .env == "prod") | {ts, trace_id, ms}' events.jsonl

# Extract TSV columns directly (74x faster than jq -r):
zj -r '[.ts, .route, .status, .ms] | @tsv' events.jsonl

# Compute per-route request count, mean latency, and p99 latency across one or more JSONL or CSV files:
zj 'group_by(.route) | {route: .key, n: count, avg_ms: avg(.ms), p99_ms: p99(.ms)} | rsort_by(.p99_ms)' shard1.jsonl shard2.jsonl
zj --csv 'select(.status >= 500) | group_by(.route) | {route: .key, n: count, sum_ms: sum(.ms)}' access.csv
```

When multiple input files are passed, `zj` evaluates the pipeline once across the combined record stream (each CSV or TSV file keeps its own header row), inferring `.jsonl` / `.ndjson`, `.csv`, and `.tsv` formats from file extensions when no explicit format flag is set.

In CSV and TSV inputs, a cell whose text is a valid RFC 8259 JSON number (for example `42`, `-0.5`, or `1e3`, but not `08123`, `+1`, or `NaN`) is read as a number across all query stages; every other cell is a string. Unclosed or stray CSV quotes are read permissively by default and rejected under `--strict` (or `zj.WithStrict(true)`).

In JSON and JSONL inputs, `zj` enforces strict RFC 8259 syntax: non-standard number spellings such as `NaN`, `Infinity`, `-Infinity`, leading zeros (`01`), leading plus signs (`+1`), and bare leading or trailing decimal points (`.5`, `1.`) count as malformed. By default, malformed JSON records are skipped (blank lines are ignored) and `zj` reports the skipped count on standard error and in `--stats`; pass `--strict` (or `zj.WithStrict(true)`) to stop with an error on the first malformed record.

Quantile aggregations (`p50`–`p99`) are exact up to 65,536 numeric values per group (or overall for ungrouped queries); above 65,536 values per group, quantiles are estimates from a deterministic 65,536-value reservoir sample.

---

## Differences from `jq`

- **Stream reducers operate directly without `-s`:** `count`, `sum`, `avg`, `min`, `max`, `p50`–`p99`, `group_by(f)`, `sort_by(f)`, `rsort_by(f)`, `reverse`, and 1-arg `limit(N)` operate directly as stream reducers across input records without slurping the stream (`jq -s`).
- **Incompatible types do not abort execution:** `has`, `contains`, `startswith`, and `endswith` return `false` on incompatible types and `.[]` emits no outputs on non-iterables, while other incompatible field/index lookups, arithmetic operators, or built-ins return `null` rather than aborting with an error.
- **Numbers keep their source spelling:** Unmodified numbers retain their input token representation (`1e3` stays `1e3`, and `1e-2 | tostring` yields `"1e-2"`), so output matches `jq` byte for byte only when number spellings match.
- **Identity `.` compacts unquoted whitespace while preserving token layout:** On JSON and JSONL inputs, `.` emits valid records with unquoted whitespace compacted (or indented when `WithCompact(false)` is set) while preserving object key order, duplicate keys, number spellings, and string escapes.
- **Strict RFC 8259 input syntax:** Non-standard number literals that `jq` accepts (`NaN`, `Infinity`, `-Infinity`, `01`, `+1`, `.5`, `1.`) are treated as malformed records (skipped with a count on standard error by default, or rejected under `--strict`).

---

## Benchmarks (Apple M1 Pro, 8 Cores)

![zj 4-Panel Pareto Benchmarks vs. C jq, awk, and Go Stdlib](docs/pareto.svg)

Outputs verified against `jq 1.7.1` (byte-for-byte on `1A` and `1B`; exact per-route counts, means, and quantiles on `1C`) and `awk` (`2A`) across `100.0 MiB` JSONL (`387,806` records with nested subtrees) and `100.0 MiB` CSV (`1,494,976` rows), using `zj`'s default constant-RSS `pread` file engine (`ExecuteReaderAt`).

| Workload (`100.0 MiB` Input) | Tool | Median Time | Throughput | vs. C Incumbent | Peak RSS |
|---|---:|---:|---:|---:|---:|
| **1A. JSONL Filter + Projection**<br>`select(.status >= 500 and .env == "prod") \| {ts, trace_id, ms}` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -c` (`1.7.1`) | **27.4 ms**<br>**123.3 ms**<br>548.4 ms<br>1,791.7 ms | **3,645.5 MiB/s**<br>**811.2 MiB/s**<br>182.3 MiB/s<br>55.8 MiB/s | **65.3×**<br>**14.5×**<br>3.3×<br>1.0× | **16.2 MiB**<br>**6.2 MiB**<br>10.6 MiB<br>2.5 MiB |
| **1B. JSONL `@tsv` Extraction**<br>`[.ts, .route, .status, .ms] \| @tsv` (`-r`) | **`zj -r -j 8`**<br>**`zj -r -j 1`**<br>Go `encoding/json`<br>`jq -r` (`1.7.1`) | **32.3 ms**<br>**146.0 ms**<br>624.0 ms<br>2,380.2 ms | **3,096.3 MiB/s**<br>**685.1 MiB/s**<br>160.3 MiB/s<br>42.0 MiB/s | **73.7×**<br>**16.3×**<br>3.8×<br>1.0× | **18.2 MiB**<br>**6.6 MiB**<br>11.1 MiB<br>2.5 MiB |
| **1C. JSONL Vectorized Analytics**<br>`group_by(.route)` + `count, avg, p99` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -s -c` (`1.7.1`) | **35.8 ms**<br>**141.7 ms**<br>565.8 ms<br>3,828.5 ms | **2,796.0 MiB/s**<br>**705.8 MiB/s**<br>176.7 MiB/s<br>26.1 MiB/s | **107.1×**<br>**27.0×**<br>6.8×<br>1.0× | **23.0 MiB**<br>**16.0 MiB**<br>17.4 MiB<br>**1,635.1 MiB** |
| **2A. CSV Filter + Group-By Sum**<br>`1.49M` rows, `status >= 500` | **`zj --csv -j 8`**<br>**`zj --csv -j 1`**<br>Go `encoding/csv`<br>`awk -F','` | **24.2 ms**<br>**98.8 ms**<br>234.2 ms<br>2,343.3 ms | **4,139.4 MiB/s**<br>**1,012.6 MiB/s**<br>427.0 MiB/s<br>42.7 MiB/s | **97.0×**<br>**23.7×**<br>10.0×<br>1.0× | **11.0 MiB**<br>**6.7 MiB**<br>10.5 MiB<br>1.5 MiB |

---

## Security & Memory Governance

See [SECURITY.md](SECURITY.md) for `WithMaxMemory` / `--max-memory` cardinality bounds, stack-bounded zero-allocation composite validation, and `SIGBUS` isolation between `package zj` and `cmd/zj`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
