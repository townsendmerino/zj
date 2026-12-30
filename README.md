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
  - [2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteBytes`, `ExecuteStream`)](#2-compiled-multi-core-query--analytics-pipelines-compile-executebytes-executestream)
- [CLI Reference (`cmd/zj`)](#cli-reference-cmdzj)
- [Differences from `jq`](#differences-from-jq)
- [Benchmarks (Apple M1 Pro, 8 Cores)](#benchmarks-apple-m1-pro-8-cores)
- [Security & Memory Governance](#security--memory-governance)
- [License](#license)

## Highlights

- **Zero external dependencies:** Pure Go standard library only (`CGO_ENABLED=0`), compiling cleanly across macOS, Linux, Windows, BSD, and 32-bit or big-endian architectures.
- **65–115× faster than C `jq` and 70.8× faster than `awk`:** Processes `100 MiB` JSONL telemetry at **3.17–3.68 GiB/s** (`27–31.5 ms`) and `100 MiB` CSVs (`1.49M` rows) at **3.07 GiB/s** (`32.6 ms`) across 8 cores, while beating C `jq` by **14.9–26.3×**, `awk` by **14.7×**, and Go's `encoding/csv` by **1.46×** even on a single core (`-j 1`).
- **63× lower Peak RSS (`15–26 MiB` constant even on `100 GiB` files):** Parallel lock-free `pread` (`ExecuteReaderAt`) `1 MiB` worker rings and per-worker open-addressed `group_by` + Vitter Algorithm L geometric-skip `p50`–`p99` quantiles compute over `100 MiB` JSONL in **31.5 ms** and **26.0 MiB Peak RSS** (`14.8 MiB` on `-j 1`) versus **`3,615 ms` and `1,631 MiB` RSS** for `jq -s`.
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
3. **Branchless `PrefixXOR64` RFC-4180 CSV / TSV Vector Engine:** Splits multi-megabyte CSV and TSV ranges via quote-free `IndexByte('"')` leaps, resolves clean quoted 64-byte blocks via branchless `PrefixXOR64` cell-start verification (falling back seamlessly on stray mid-field quotes like `5" nail`), and extracts pre-bound `[64]int32` column slots in a single pass with early `maxNeededCol` cutoff.
4. **Constant-RSS `pread` Worker Ring, Open-Addressed `group_by`, & Vitter Algorithm L Quantiles:** `ExecuteReaderAt` streams disjoint newline-snapped `1 MiB` virtual chunks into `workers` recycled buffers (`~16–26 MiB` Peak RSS across `100 MiB` or `100 GiB` files), aggregating into per-worker zero-copy `strGroups` / IEEE-754 `numGroups` tables with Vitter Algorithm L geometric-skip reservoirs (`p50`–`p99`) and 32-byte `noscan` pre-decoded `sort_by` keys.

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

### 2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteBytes`, `ExecuteStream`)

```go
q, err := zj.Compile(`select(.status >= 500 and .env == "prod") | group_by(.route) | {route: .key, n: count, p99_ms: p99(.ms)} | rsort_by(.p99_ms)`)
if err != nil {
	panic(err)
}

// Stream from any io.Reader (or ExecuteBytes over in-memory slices) with bounded RAM:
err = q.ExecuteStream(os.Stdin, os.Stdout,
	zj.WithWorkers(8),
	zj.WithMaxMemory(256<<20),
)
```

---

## CLI Reference (`cmd/zj`)

```text
Usage: zj [flags] [query] [files...]

Flags:
  -r, --raw-output       Output raw unquoted strings (jq -r)
  -c, --compact-output   Compact single-line JSON output (default true)
  -n, --null-input       Evaluate query once with null input (jq -n)
      --csv              Parse input as RFC-4180 CSV (header row enabled by default)
      --tsv              Parse input as TSV (header row enabled by default)
      --no-header        Treat row 1 of CSV/TSV as data ($1, $2, ...)
      --strict           Fail on malformed JSON records instead of skipping
  -j, --jobs N           Worker goroutines (default GOMAXPROCS)
      --max-memory SIZE  Memory ceiling (e.g. 128M, 1G)
      --mmap             Use read-only full-file mmap instead of constant-RSS pread ring
      --stats            Print throughput summary to stderr
  -V, --version          Print version and hardware SIMD status
  -h, --help             Show this help
```

```bash
# Filter & project production 5xx events from a 10 GB JSONL log across all cores:
zj 'select(.status >= 500 and .env == "prod") | {ts, trace_id, ms}' events.jsonl

# Extract TSV columns directly (46x faster than jq -r):
zj -r '[.ts, .route, .status, .ms] | @tsv' events.jsonl

# Compute per-route request count, mean latency, and p99 latency directly over JSONL or CSV:
zj 'group_by(.route) | {route: .key, n: count, avg_ms: avg(.ms), p99_ms: p99(.ms)} | rsort_by(.p99_ms)' events.jsonl
zj --csv 'select(.status >= 500) | group_by(.route) | {route: .key, n: count, sum_ms: sum(.ms)}' access.csv
```

In CSV and TSV inputs, a cell whose text is a valid RFC 8259 JSON number (for example `42`, `-0.5`, or `1e3`, but not `08123`, `+1`, or `NaN`) is read as a number across all query stages; every other cell is a string.

In JSON and JSONL inputs, `zj` enforces strict RFC 8259 syntax: non-standard number spellings such as `NaN`, `Infinity`, `-Infinity`, leading zeros (`01`), leading plus signs (`+1`), and bare leading or trailing decimal points (`.5`, `1.`) count as malformed. By default, malformed records are skipped (blank lines are ignored) and `zj` reports the skipped count on standard error and in `--stats`; pass `--strict` (or `zj.WithStrict(true)`) to stop with an error on the first malformed record.

Quantile aggregations (`p50`–`p99`) are exact up to 65,536 numeric values per group (or overall for ungrouped queries); above 65,536 values per group, quantiles are estimates from a deterministic 65,536-value reservoir sample.

---

## Differences from `jq`

- **Type errors yield `null`:** Applying a field lookup, arithmetic operator, or built-in to an incompatible type returns `null` rather than aborting execution with an error.
- **Numbers keep their source spelling:** Unmodified numbers retain their input token representation (`1e3` stays `1e3`, and `1e-2 | tostring` yields `"1e-2"`), so output matches `jq` byte for byte only when number spellings match.
- **Identity `.` passes records through as written:** On JSON and JSONL inputs, `.` emits each valid record verbatim without reformatting or deduplicating duplicate object keys.
- **Strict RFC 8259 input syntax:** Non-standard number literals that `jq` accepts (`NaN`, `Infinity`, `-Infinity`, `01`, `+1`, `.5`, `1.`) are treated as malformed records (skipped with a count on standard error by default, or rejected under `--strict`).

---

## Benchmarks (Apple M1 Pro, 8 Cores)

![zj 4-Panel Pareto Benchmarks vs. C jq, awk, and Go Stdlib](docs/pareto.svg)

All outputs verified byte-for-byte against `jq 1.7.1` and `awk` across `100.0 MiB` JSONL (`387,806` records with nested subtrees) and `100.0 MiB` CSV (`1,494,976` rows).

| Workload (`100.0 MiB` Input) | Tool | Median Time | Throughput | vs. C Incumbent | Peak RSS |
|---|---:|---:|---:|---:|---:|
| **1A. JSONL Filter + Projection**<br>`select(.status >= 500 and .env == "prod") \| {ts, trace_id, ms}` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -c` (`1.7.1`) | **27.2 ms**<br>**118.7 ms**<br>532.5 ms<br>1,764.7 ms | **3,681.2 MiB/s**<br>**842.5 MiB/s**<br>187.8 MiB/s<br>56.7 MiB/s | **64.9×**<br>**14.9×**<br>3.3×<br>1.0× | **15.9 MiB**<br>**6.2 MiB**<br>10.8 MiB<br>2.4 MiB |
| **1B. JSONL `@tsv` Extraction**<br>`[.ts, .route, .status, .ms] \| @tsv` (`-r`) | **`zj -r -j 8`**<br>**`zj -r -j 1`**<br>Go `encoding/json`<br>`jq -r` (`1.7.1`) | **30.6 ms**<br>**140.5 ms**<br>606.5 ms<br>2,335.8 ms | **3,272.1 MiB/s**<br>**711.9 MiB/s**<br>164.9 MiB/s<br>42.8 MiB/s | **76.4×**<br>**16.6×**<br>3.9×<br>1.0× | **18.0 MiB**<br>**6.4 MiB**<br>10.9 MiB<br>2.5 MiB |
| **1C. JSONL Vectorized Analytics**<br>`group_by(.route)` + `count, avg, p99` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -s -c` (`1.7.1`) | **31.5 ms**<br>**137.2 ms**<br>548.1 ms<br>3,615.4 ms | **3,172.0 MiB/s**<br>**728.9 MiB/s**<br>182.5 MiB/s<br>27.7 MiB/s | **114.8×**<br>**26.3×**<br>6.6×<br>1.0× | **26.0 MiB**<br>**14.8 MiB**<br>16.8 MiB<br>**1,631.0 MiB** |
| **2A. CSV Filter + Group-By Sum**<br>`1.49M` rows, `status >= 500` | **`zj --csv -j 8`**<br>**`zj --csv -j 1`**<br>Go `encoding/csv`<br>`awk -F','` | **32.6 ms**<br>**156.8 ms**<br>228.4 ms<br>2,309.9 ms | **3,067.7 MiB/s**<br>**637.8 MiB/s**<br>437.9 MiB/s<br>43.3 MiB/s | **70.8×**<br>**14.7×**<br>10.1×<br>1.0× | **15.7 MiB**<br>**6.2 MiB**<br>10.4 MiB<br>1.5 MiB |

---

## Security & Memory Governance

See [SECURITY.md](SECURITY.md) for `WithMaxMemory` / `--max-memory` cardinality bounds, stack-bounded zero-allocation composite validation, and `SIGBUS` isolation between `package zj` and `cmd/zj`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
